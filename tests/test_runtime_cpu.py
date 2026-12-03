"""CPU unit tests for QuinaryLUT RTX 4060 8 GB Runtime:
  1. 256K Hybrid ShadowKV / Quest Paged KV Cache (memory budget, H_256 Q4/Q2 accuracy, needle retrieval!)
  2. 100% Lossless Hybrid MTP + Coding Suffix-Automaton Speculative Tree Verification (exact B=1 equivalence!)
"""

from __future__ import annotations

import unittest

import numpy as np

from quinarylut.runtime.shadow_kv import (
    ShadowKVConfig,
    ShadowKVManager,
    dequantize_kv_page_hadamard,
    quantize_kv_page_hadamard,
)
from quinarylut.runtime.spec_tree import (
    PromptLookupDrafter,
    build_hybrid_spec_tree,
    verify_spec_tree_greedy,
)


class TestShadowKV256K(unittest.TestCase):
    def test_memory_budget_fits_rtx4060_256k(self) -> None:
        cfg = ShadowKVConfig(max_seq_len=262144, kv_bits=4, vram_cache_pages_per_layer=768)
        b = cfg.memory_budget_bytes()
        # Must fit comfortably in <= 0.85 GiB VRAM + <= 4.5 GiB system RAM for full 256K!
        self.assertLessEqual(b["vram_total_kv_gib"], 0.85)
        self.assertLessEqual(b["ram_256k_archive_gib"], 4.50)
        self.assertEqual(b["max_context_tokens"], 262144)

    def test_hadamard_kv_q4_and_q2_fidelity(self) -> None:
        rng = np.random.default_rng(42)
        # Include realistic attention channel outliers (20x spikes!) to test Hadamard smoothing
        x = rng.standard_normal((4, 64, 256)).astype(np.float32)
        x[:, :, 0] *= 20.0
        x[:, :, 17] *= 15.0

        for bits, min_cos in [(4, 0.995), (2, 0.92)]:
            p, sc = quantize_kv_page_hadamard(x, bits=bits)
            x_hat = dequantize_kv_page_hadamard(p, sc, bits=bits, invert_hadamard=True)
            cos = float(np.dot(x.ravel(), x_hat.ravel()) / (np.linalg.norm(x) * np.linalg.norm(x_hat)))
            self.assertGreater(cos, min_cos, f"KV bits={bits} cos={cos:.5f} < {min_cos}")

    def test_quest_needle_retrieval_and_lru_cache(self) -> None:
        rng = np.random.default_rng(7)
        cfg = ShadowKVConfig(
            num_full_attn_layers=1,
            vram_cache_pages_per_layer=24,
            n_sink_pages=4,
            n_local_pages=8,
            topk_cold_pages=8,
            max_seq_len=64 * 128,
        )
        mgr = ShadowKVManager(cfg)
        needle_page = 37
        needle_vec = rng.standard_normal((4, 256)).astype(np.float32)
        needle_vec /= np.linalg.norm(needle_vec, axis=-1, keepdims=True)

        for pid in range(100):
            k_p = rng.standard_normal((4, 64, 256)).astype(np.float32) * 0.2
            v_p = rng.standard_normal((4, 64, 256)).astype(np.float32) * 0.2
            if pid == needle_page:
                k_p[:, 19, :] = needle_vec * 6.0  # Strong needle key hidden deep in cold RAM archive!
            mgr.append_full_page(0, k_p, v_p)

        # Query matching the needle MUST retrieve page 37 from cold archive!
        sel = mgr.select_active_pages(0, needle_vec * 3.0)
        self.assertIn(needle_page, sel.tolist())
        k_act, v_act = mgr.fetch_pages(0, sel)
        self.assertEqual(k_act.shape, (4, len(sel) * 64, 256))
        self.assertEqual(v_act.shape, (4, len(sel) * 64, 256))

        # Second identical fetch MUST be 100% VRAM LRU cache hit!
        misses_before = mgr.cache_misses
        _ = mgr.fetch_pages(0, sel)
        self.assertEqual(mgr.cache_misses, misses_before)


class TestLosslessSpecTree(unittest.TestCase):
    def test_100pct_exact_equivalence_vs_b1_coding_trace(self) -> None:
        # Simulate a Python coding context + target sequence that repeats & edits an earlier function
        vocab = 256
        prompt = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140]
        # Ground-truth continuation repeats [40..100] with one edit (75 instead of 70) then new tokens
        target_seq = [30, 40, 50, 60, 75, 80, 90, 100, 110, 120, 130, 140, 200, 201]

        drafter = PromptLookupDrafter(min_ngram=2, max_ngram=5)
        drafter.extend(prompt)
        stream = list(prompt)

        generated: list[int] = []
        steps = 0
        pos = 0
        while pos < len(target_seq):
            root = stream[-1]
            # Simulate MTP getting first 2 tokens right, PLD finding the exact long copy span!
            mtp_draft = target_seq[pos : pos + 2] + [250, 251]
            pld_draft = drafter.draft(k=10)
            tree = build_hybrid_spec_tree(root, mtp_draft, pld_draft, max_nodes=12)
            self.assertLessEqual(len(tree.tokens), 12)

            # Build exact oracle target logits for every tree node
            B = len(tree.tokens)
            logits = np.full((B, vocab), -10.0, dtype=np.float32)
            for i in range(B):
                # Reconstruct path from root to node i
                path: list[int] = []
                c = i
                while c != 0:
                    path.append(tree.tokens[c])
                    c = tree.parent[c]
                path.reverse()
                # If path matches target_seq[pos : pos + len(path)], next oracle token is target_seq[pos + len(path)]
                if path == target_seq[pos : pos + len(path)] and pos + len(path) < len(target_seq):
                    oracle_tok = target_seq[pos + len(path)]
                else:
                    oracle_tok = 255
                logits[i, oracle_tok] = 10.0

            accepted, _ = verify_spec_tree_greedy(tree, logits)
            # Truncate if oracle stepped past end of target_seq
            rem = len(target_seq) - pos
            accepted = accepted[:rem]
            generated.extend(accepted)
            stream.extend(accepted)
            drafter.extend(accepted)
            pos += len(accepted)
            steps += 1

        # 100% bit-exact token equivalence AND multi-token speedup (>2x fewer forward passes!)
        self.assertEqual(generated, target_seq)
        self.assertLess(steps, len(target_seq) // 2)


if __name__ == "__main__":
    unittest.main()
