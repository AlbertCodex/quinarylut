"""OpenAI-Compatible Streaming API Server for QuinaryLUT v16 Stable (57B Qwen4-35B-A3B) on NVIDIA L4.

Deploy on Modal (auto-scales to 0 after 5 min idle -> zero idle billing!):
    modal secret create quinarylut-serve-secret QUINARYLUT_API_KEY="sk-your-key"
    modal deploy quinarylut/serve/modal_l4_openai.py

Features:
  - 57B `Qwen/Qwen4-35B-A3B` in `10.55 GiB` (`QuinaryLUT v16 Stable`, 12 GB class, 0-TRAIN)
  - `Split-K Zero-Dep V4-Trellis` CUDA + `v16`-Native `5.43 MiB` `EAGLE-3` + `Suffix-PLD`
    (`150.3 tok/s` `0-ULP` exact on L4 | `155.8-167.6 tok/s` Top-6 Turbo)
  - Full 128K context (`131,072` tokens) with automatic `XNOR-ASDC` above `8K` tokens
  - All 4 native Qwen4 thinking modes (`off`, `low`, `high`, `xhigh`) + aliases (`none`, `minimal`, `medium`, `max`)
    + optional `thinking_budget` cap + clean SSE separation of `reasoning_content` & `content`
  - Native Qwen4 XML `<tool_call>` parsing into OpenAI `tool_calls` (OpenCode / agentic IDEs ready!)
  - Multi-byte UTF-8 incremental streaming (zero mojibake on Cyrillic / Unicode)
  - Automatic exact-prefix KV/DeltaNet cache reuse across multi-turn chats
"""

import asyncio
import codecs
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

from quinarylut.modal_runner import VOL_PATH, VOLUME, qwen4_serve_image

APP_NAME = "quinarylut-v16-stable-l4"
CKPT_DIR = f"{VOL_PATH}/qwen4_35b_v24_omega"
MODEL_DIR = f"{VOL_PATH}/models/Qwen4-35B-A3B"

# Qwen4 special token IDs (from tokenizer_config.json)
EOT_ID = 248044          # <|endoftext|>
IM_END_ID = 248046       # <|im_end|>
TOOL_OPEN_ID = 248058    # <tool_call>
TOOL_CLOSE_ID = 248059   # </tool_call>
THINK_OPEN_ID = 248068   # <think>
THINK_CLOSE_ID = 248069  # </think>

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen4-35b-a3b-v16-stable": {
        "top_k": 8,
        "draft_k": 3,
        "description": "QuinaryLUT v16 Stable (57B MoE, 10.55 GiB, 0-ULP Exact Top-8 + EAGLE-3)",
    },
    "qwen4-35b-a3b-v16-stable-turbo": {
        "top_k": 6,
        "draft_k": 3,
        "description": "QuinaryLUT v16 Stable Turbo (57B MoE, 10.55 GiB, Adaptive Top-6 + EAGLE-3)",
    },
}

_FUNC_RE = re.compile(
    r"<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>",
    re.DOTALL,
)
_ARG_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)


def _schema_type(schema: Any) -> str | None:
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            types = [_schema_type(c) for c in choices]
            return next((t for t in types if t and t != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    return None


def _decode_param_value(raw: str, schema: Any = None) -> Any:
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        val = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, float) and val.is_integer():
            return int(val)
        return raw
    if kind == "number":
        return val if isinstance(val, (int, float)) and not isinstance(val, bool) else raw
    if kind == "boolean":
        return val if isinstance(val, bool) else raw
    if kind == "object":
        return val if isinstance(val, dict) else raw
    if kind == "array":
        return val if isinstance(val, list) else raw
    if kind == "null":
        return None if val is None else raw
    return val


def _tool_param_schemas(fn_name: str, tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        fn = tool.get("function") or {}
        if fn.get("name") == fn_name:
            params = fn.get("parameters") or {}
            props = params.get("properties") or {}
            return props if isinstance(props, dict) else {}
    return {}


def parse_qwen4_tool_xml(xml_body: str, tools: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """Parse inner body of `<tool_call>...</tool_call>` using Qwen4's native XML schema rules."""
    m = _FUNC_RE.search(xml_body)
    if not m:
        return None
    name = m.group("name").strip()
    if not name:
        return None
    body = m.group("body").replace("\r\n", "\n")
    schemas = _tool_param_schemas(name, tools)
    args: dict[str, Any] = {}
    for am in _ARG_RE.finditer(body):
        k = am.group("key")
        args[k] = _decode_param_value(am.group("value"), schemas.get(k))
    return {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}


def resolve_thinking_mode(payload: dict[str, Any]) -> tuple[str, int | None]:
    """Map OpenAI / OpenCode thinking parameters cleanly to Qwen4 native (`off`, `low`, `high`, `xhigh`)."""
    extra = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}
    thinking_obj = payload.get("thinking") if isinstance(payload.get("thinking"), dict) else {}

    enable_thinking = payload.get("enable_thinking", extra.get("enable_thinking", None))
    if isinstance(thinking_obj, dict) and "type" in thinking_obj:
        t_type = str(thinking_obj["type"]).lower()
        if t_type in ("disabled", "off", "none"):
            enable_thinking = False
        elif t_type in ("enabled", "adaptive", "on"):
            enable_thinking = True

    raw_effort = (
        payload.get("reasoning_effort")
        or extra.get("reasoning_effort")
        or (payload.get("reasoning", {}).get("effort") if isinstance(payload.get("reasoning"), dict) else None)
    )
    budget = (
        payload.get("thinking_budget")
        or extra.get("thinking_budget")
        or (thinking_obj.get("budget_tokens") if isinstance(thinking_obj, dict) else None)
    )
    thinking_budget: int | None = None
    if budget is not None:
        try:
            b_int = int(budget)
            if b_int > 0:
                thinking_budget = b_int
        except (TypeError, ValueError):
            pass

    if enable_thinking is False:
        return "off", None

    if raw_effort is not None:
        eff_s = str(raw_effort).strip().lower()
        alias_map = {
            "off": "off",
            "none": "off",
            "disabled": "off",
            "false": "off",
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "xhigh",
            "max": "xhigh",
            "ultra": "xhigh",
        }
        mapped = alias_map.get(eff_s, "high")
        if mapped == "off":
            return "off", None
        return mapped, thinking_budget

    if enable_thinking is True:
        return "high", thinking_budget

    # Default when caller doesn't specify: native Qwen4 "high" thinking
    return "high", thinking_budget


def normalize_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sanitize OpenCode/OpenAI messages cleanly for `Qwen4Tokenizer.apply_chat_template`."""
    clean: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user"))
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        nm: dict[str, Any] = {"role": role}
        content = m.get("content")
        if content is None:
            nm["content"] = ""
        elif isinstance(content, list):
            parts: list[str] = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict):
                    if p.get("type") in ("text", "input_text", "output_text", None):
                        parts.append(str(p.get("text", "")))
                    elif "content" in p:
                        parts.append(str(p["content"]))
            nm["content"] = "".join(parts)
        else:
            nm["content"] = str(content)

        if role == "assistant":
            rc = m.get("reasoning_content")
            if rc is None:
                rc = m.get("reasoning")
            if rc is not None:
                nm["reasoning_content"] = rc
            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                norm_tcs = []
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    args = fn.get("arguments", tc.get("arguments", "{}"))
                    if isinstance(args, str):
                        s = args.strip()
                        if s:
                            try:
                                json.loads(s)
                            except json.JSONDecodeError:
                                args = json.dumps({"raw": s}, ensure_ascii=False)
                        else:
                            args = "{}"
                    norm_tcs.append({
                        "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                        "type": "function",
                        "function": {"name": fn.get("name", tc.get("name", "")), "arguments": args},
                    })
                if norm_tcs:
                    nm["tool_calls"] = norm_tcs
        elif role == "tool":
            if "tool_call_id" in m:
                nm["tool_call_id"] = str(m["tool_call_id"])
            if "name" in m:
                nm["name"] = str(m["name"])
        clean.append(nm)
    return clean


app = modal.App(APP_NAME)


@app.cls(
    image=qwen4_serve_image,
    gpu="L4",
    cpu=4.0,
    memory=65536,
    scaledown_window=300,
    max_containers=1,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
    secrets=[modal.Secret.from_name("quinarylut-serve-secret")],
)
@modal.concurrent(max_inputs=8)
class QuinaryLUTV16Server:
    @modal.enter()
    def load_engine(self) -> None:
        import torch
        from quinarylut.runtime.engine_qwen4_35b_v145 import V145EngineQwen4

        t0 = time.perf_counter()
        self.gpu_name = torch.cuda.get_device_name(0)
        self.api_key = os.environ.get("QUINARYLUT_API_KEY", "").strip()
        self._lock = asyncio.Lock()

        print(f"[v16-SERVE] Loading QuinaryLUT v16 Stable on {self.gpu_name} ...", flush=True)
        self.eng = V145EngineQwen4(
            model_dir=Path(MODEL_DIR),
            ckpt_dir=Path(CKPT_DIR),
            max_seq_len=131072,
            use_q4_kv=True,
            use_gc_fwht_kv=True,
            use_xnor_kv=True,
            xnor_chunks=64,
            load_native_mtp=True,
            eagle3_adapter_path="auto",
            dflash_path=None,
            mtp_shortlist_k=16384,
            max_spec_b=16,
            splitkv_splits=32,
            ple_mode="bf16",
            device="cuda",
        )
        # Pre-capture CUDA graphs for instant first-request TTFT!
        self.eng.capture_mtp_graphs(draft_k=3)
        self.eng.capture_xnor_verify_graph(B=4)
        self.eng.capture_xnor_prefill_graph(chunk_size=16)
        self.eng.reset_cache()

        alloc_gib = torch.cuda.memory_allocated(0) / (1024.0 ** 3)
        print(
            f"[v16-SERVE READY in {time.perf_counter() - t0:.1f}s] "
            f"GPU={self.gpu_name} | VRAM={alloc_gib:.3f} GiB @ 131K | EAGLE-3={self.eng.eagle3_enabled}",
            flush=True,
        )

    def _decode_single_bytes(self, tid: int) -> bytes:
        tok = self.eng.tokenizer
        if hasattr(tok, "model") and hasattr(tok.model, "decode_single_token_bytes"):
            return tok.model.decode_single_token_bytes(int(tid))
        return tok.decode([int(tid)], skip_special_tokens=False).encode("utf-8", errors="replace")

    def _encode_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        effort: str,
        preserve_thinking: bool = True,
    ) -> list[int]:
        tok = self.eng.tokenizer
        norm_msgs = normalize_openai_messages(messages)
        ids = tok.apply_chat_template(
            norm_msgs,
            tools=tools or None,
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=(effort != "off"),
            reasoning_effort=effort,
            preserve_thinking=preserve_thinking,
        )
        return ids if isinstance(ids, list) else list(ids["input_ids"])

    def _check_auth(self, auth_header: str | None) -> bool:
        if not self.api_key:
            return True
        if not auth_header:
            return False
        token = auth_header.strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        return token == self.api_key

    @modal.asgi_app()
    def web_app(self):
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse, StreamingResponse

        api = FastAPI(title="QuinaryLUT v16 Stable OpenAI API", version="16.0.0")
        api.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @api.get("/health")
        async def health() -> dict[str, Any]:
            import torch
            return {
                "status": "ok",
                "gpu": self.gpu_name,
                "vram_gib": round(torch.cuda.memory_allocated(0) / (1024.0 ** 3), 3),
                "models": list(MODEL_SPECS.keys()),
                "thinking_modes": ["off", "low", "high", "xhigh"],
            }

        @api.get("/v1/models")
        async def list_models(request: Request) -> dict[str, Any]:
            if not self._check_auth(request.headers.get("authorization")):
                raise HTTPException(status_code=401, detail="Invalid API key")
            now = int(time.time())
            return {
                "object": "list",
                "data": [
                    {
                        "id": mid,
                        "object": "model",
                        "created": now,
                        "owned_by": "quinarylut",
                        "description": spec["description"],
                    }
                    for mid, spec in MODEL_SPECS.items()
                ],
            }

        @api.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            if not self._check_auth(request.headers.get("authorization")):
                raise HTTPException(status_code=401, detail="Invalid API key")

            body = await request.json()
            model_id = str(body.get("model") or "qwen4-35b-a3b-v16-stable")
            spec = MODEL_SPECS.get(model_id, MODEL_SPECS["qwen4-35b-a3b-v16-stable"])
            messages = body.get("messages") or []
            tools = body.get("tools") if isinstance(body.get("tools"), list) and body.get("tools") else None
            stream = bool(body.get("stream", False))
            max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 8192)
            max_tokens = max(1, min(max_tokens, 65536))
            preserve_thinking = bool(body.get("preserve_thinking", True))
            effort, thinking_budget = resolve_thinking_mode(body)

            stop_raw = body.get("stop")
            stop_seqs: list[str] = []
            if isinstance(stop_raw, str) and stop_raw:
                stop_seqs = [stop_raw]
            elif isinstance(stop_raw, list):
                stop_seqs = [str(s) for s in stop_raw if isinstance(s, str) and s]

            try:
                prompt_ids = self._encode_prompt(
                    messages, tools=tools, effort=effort, preserve_thinking=preserve_thinking
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Chat template error: {exc}") from exc

            if len(prompt_ids) >= self.eng.max_seq_len - 16:
                raise HTTPException(
                    status_code=400,
                    detail=f"Prompt length {len(prompt_ids)} exceeds context limit {self.eng.max_seq_len}",
                )

            req_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
            created = int(time.time())
            in_think_init = (effort != "off")

            def _make_stream_chunk(
                delta: dict[str, Any],
                finish_reason: str | None = None,
                usage: dict[str, int] | None = None,
            ) -> str:
                obj: dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
                if usage is not None:
                    obj["usage"] = usage
                return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

            if stream:
                async def sse_generator():
                    async with self._lock:
                        self.eng.set_active_top_k(spec["top_k"])
                        # Role header chunk
                        yield _make_stream_chunk({"role": "assistant"})

                        state = "THINK" if in_think_init else "CONTENT"
                        utf8_dec = codecs.getincrementaldecoder("utf-8")("replace")
                        strip_leading_nl = False
                        tool_buf: list[int] = []
                        tool_idx = 0
                        emitted_tool_calls = False
                        content_acc = ""
                        stop_triggered = False
                        last_meta: dict[str, Any] = {"prompt_tokens": len(prompt_ids), "generated_tokens": 0}

                        gen_iter = self.eng.stream_mtp_graphed(
                            prompt_ids,
                            max_new_tokens=max_tokens,
                            draft_k=spec["draft_k"],
                            use_pld=True,
                            xnor_threshold=8192,
                            reuse_prefix=True,
                            thinking_budget=thinking_budget,
                            in_think_init=in_think_init,
                            think_end_id=THINK_CLOSE_ID,
                            stop_token_ids={IM_END_ID, EOT_ID},
                        )

                        for new_toks, meta in gen_iter:
                            last_meta = meta
                            reason_piece = ""
                            content_piece = ""
                            tc_deltas: list[dict[str, Any]] = []

                            for tid in new_toks:
                                if tid in (IM_END_ID, EOT_ID):
                                    break
                                if state == "THINK":
                                    if tid == THINK_CLOSE_ID:
                                        tail = utf8_dec.decode(b"", final=True)
                                        if tail:
                                            reason_piece += tail
                                        utf8_dec.reset()
                                        state = "CONTENT"
                                        strip_leading_nl = True
                                    elif tid == THINK_OPEN_ID:
                                        continue
                                    else:
                                        reason_piece += utf8_dec.decode(self._decode_single_bytes(tid), final=False)
                                elif state == "CONTENT":
                                    if tid == TOOL_OPEN_ID:
                                        tail = utf8_dec.decode(b"", final=True)
                                        if tail:
                                            content_piece += tail
                                        utf8_dec.reset()
                                        state = "TOOL"
                                        tool_buf = []
                                    elif tid == THINK_OPEN_ID:
                                        tail = utf8_dec.decode(b"", final=True)
                                        if tail:
                                            content_piece += tail
                                        utf8_dec.reset()
                                        state = "THINK"
                                    else:
                                        piece = utf8_dec.decode(self._decode_single_bytes(tid), final=False)
                                        if strip_leading_nl and piece:
                                            piece = piece.lstrip("\n")
                                            if piece:
                                                strip_leading_nl = False
                                        content_piece += piece
                                elif state == "TOOL":
                                    if tid == TOOL_CLOSE_ID:
                                        raw_xml = b"".join(self._decode_single_bytes(t) for t in tool_buf).decode(
                                            "utf-8", errors="replace"
                                        )
                                        parsed = parse_qwen4_tool_xml(raw_xml, tools)
                                        if parsed is not None:
                                            tc_deltas.append({
                                                "index": tool_idx,
                                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                                "type": "function",
                                                "function": parsed,
                                            })
                                            tool_idx += 1
                                            emitted_tool_calls = True
                                        tool_buf = []
                                        state = "CONTENT"
                                    else:
                                        tool_buf.append(tid)

                            if stop_seqs and content_piece:
                                content_acc += content_piece
                                for ss in stop_seqs:
                                    if ss in content_acc:
                                        cut = content_acc.find(ss)
                                        prev_len = len(content_acc) - len(content_piece)
                                        content_piece = content_acc[prev_len:cut] if cut > prev_len else ""
                                        stop_triggered = True
                                        break

                            if reason_piece:
                                yield _make_stream_chunk({"reasoning_content": reason_piece})
                            if content_piece:
                                yield _make_stream_chunk({"content": content_piece})
                            for tcd in tc_deltas:
                                yield _make_stream_chunk({"tool_calls": [tcd]})

                            # Yield control to event loop so SSE bytes flush immediately over TCP!
                            await asyncio.sleep(0)
                            if stop_triggered:
                                break

                        # Flush remaining UTF-8 decoder tail
                        tail = utf8_dec.decode(b"", final=True)
                        if tail:
                            if state == "THINK":
                                yield _make_stream_chunk({"reasoning_content": tail})
                            elif state == "CONTENT":
                                yield _make_stream_chunk({"content": tail})

                        fin_reason = "tool_calls" if emitted_tool_calls else (last_meta.get("finish_reason") or "stop")
                        prompt_toks = int(last_meta.get("prompt_tokens", len(prompt_ids)))
                        comp_toks = int(last_meta.get("generated_tokens", 0))
                        usage = {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": comp_toks,
                            "total_tokens": prompt_toks + comp_toks,
                        }
                        yield _make_stream_chunk({}, finish_reason=fin_reason, usage=usage)
                        yield "data: [DONE]\n\n"
                        print(
                            f"[v16-SERVE STREAM] model={model_id} effort={effort} "
                            f"prompt={prompt_toks} (cached={last_meta.get('cached_prefix', 0)}) "
                            f"gen={comp_toks} tok_s={last_meta.get('tok_s', 0)} "
                            f"acc={last_meta.get('avg_tok_per_step', 1.0)} xnor={last_meta.get('xnor_active', False)} "
                            f"fin={fin_reason}",
                            flush=True,
                        )

                return StreamingResponse(
                    sse_generator(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )

            # Non-streaming response
            async with self._lock:
                self.eng.set_active_top_k(spec["top_k"])
                state = "THINK" if in_think_init else "CONTENT"
                think_toks_out: list[int] = []
                content_toks_out: list[int] = []
                tool_buf: list[int] = []
                tool_calls: list[dict[str, Any]] = []
                last_meta: dict[str, Any] = {"prompt_tokens": len(prompt_ids), "generated_tokens": 0}

                for new_toks, meta in self.eng.stream_mtp_graphed(
                    prompt_ids,
                    max_new_tokens=max_tokens,
                    draft_k=spec["draft_k"],
                    use_pld=True,
                    xnor_threshold=8192,
                    reuse_prefix=True,
                    thinking_budget=thinking_budget,
                    in_think_init=in_think_init,
                    think_end_id=THINK_CLOSE_ID,
                    stop_token_ids={IM_END_ID, EOT_ID},
                ):
                    last_meta = meta
                    for tid in new_toks:
                        if tid in (IM_END_ID, EOT_ID):
                            break
                        if state == "THINK":
                            if tid == THINK_CLOSE_ID:
                                state = "CONTENT"
                            elif tid != THINK_OPEN_ID:
                                think_toks_out.append(tid)
                        elif state == "CONTENT":
                            if tid == TOOL_OPEN_ID:
                                state = "TOOL"
                                tool_buf = []
                            elif tid == THINK_OPEN_ID:
                                state = "THINK"
                            else:
                                content_toks_out.append(tid)
                        elif state == "TOOL":
                            if tid == TOOL_CLOSE_ID:
                                raw_xml = b"".join(self._decode_single_bytes(t) for t in tool_buf).decode(
                                    "utf-8", errors="replace"
                                )
                                parsed = parse_qwen4_tool_xml(raw_xml, tools)
                                if parsed is not None:
                                    tool_calls.append({
                                        "id": f"call_{uuid.uuid4().hex[:12]}",
                                        "type": "function",
                                        "function": parsed,
                                    })
                                tool_buf = []
                                state = "CONTENT"
                            else:
                                tool_buf.append(tid)

            reasoning_str = b"".join(self._decode_single_bytes(t) for t in think_toks_out).decode("utf-8", errors="replace")
            content_str = b"".join(self._decode_single_bytes(t) for t in content_toks_out).decode("utf-8", errors="replace").lstrip("\n")
            for ss in stop_seqs:
                if ss in content_str:
                    content_str = content_str[: content_str.find(ss)]

            msg_out: dict[str, Any] = {"role": "assistant", "content": content_str or (None if tool_calls else "")}
            if reasoning_str:
                msg_out["reasoning_content"] = reasoning_str
            if tool_calls:
                msg_out["tool_calls"] = tool_calls

            fin_reason = "tool_calls" if tool_calls else (last_meta.get("finish_reason") or "stop")
            prompt_toks = int(last_meta.get("prompt_tokens", len(prompt_ids)))
            comp_toks = int(last_meta.get("generated_tokens", 0))
            print(
                f"[v16-SERVE SYNC] model={model_id} effort={effort} "
                f"prompt={prompt_toks} (cached={last_meta.get('cached_prefix', 0)}) "
                f"gen={comp_toks} tok_s={last_meta.get('tok_s', 0)} fin={fin_reason}",
                flush=True,
            )
            return JSONResponse({
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "message": msg_out, "finish_reason": fin_reason}],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
                "quinarylut_stats": {
                    "tok_s": last_meta.get("tok_s", 0.0),
                    "avg_tok_per_step": last_meta.get("avg_tok_per_step", 1.0),
                    "prefill_ms": last_meta.get("prefill_ms", 0.0),
                    "cached_prefix": last_meta.get("cached_prefix", 0),
                    "xnor_active": last_meta.get("xnor_active", False),
                    "effort": effort,
                },
            })

        return api
