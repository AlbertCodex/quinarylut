"""CPU unit tests for QuinaryLUT v14 0.25-BPW Alternating-Pair Bitshift Trellis packing & Shannon RWF."""

from __future__ import annotations

import math
import unittest

import numpy as np

try:
    import torch
    from quinarylut.kernels.ops import pack_qtip_cb_int8, pack_v14_alt_matrix
except ImportError:
    torch = None  # type: ignore[assignment]


def _shannon_rwf_rates_np(h_diag_sorted: np.ndarray, target_w_bpw: float, min_rq: int = 6, max_rq: int = 12) -> list[int]:
    n_blk = h_diag_sorted.size // 256
    lam = np.maximum(h_diag_sorted[: n_blk * 256].reshape(n_blk, 256).mean(axis=1), 1e-12)
    log_lam = np.log2(lam)
    rq_cont = 4.0 * target_w_bpw + 2.0 * (log_lam - log_lam.mean())
    rq_int = np.clip(np.rint(rq_cont), min_rq, max_rq).astype(np.int64).tolist()
    target_sum = int(round(4.0 * target_w_bpw * n_blk))
    cur_sum = sum(rq_int)
    rq_l = rq_cont.tolist()
    while cur_sum < target_sum:
        bi = max((i for i in range(n_blk) if rq_int[i] < max_rq), key=lambda i: rq_l[i] - rq_int[i], default=-1)
        if bi < 0:
            break
        rq_int[bi] += 1
        cur_sum += 1
    while cur_sum > target_sum:
        bi = min((i for i in range(n_blk) if rq_int[i] > min_rq), key=lambda i: rq_l[i] - rq_int[i], default=-1)
        if bi < 0:
            break
        rq_int[bi] -= 1
        cur_sum -= 1
    return rq_int


def _pack_unpack_alt_np(syms_u8: np.ndarray, rate_q: int) -> np.ndarray:
    M, n_pairs = syms_u8.shape
    assert n_pairs == 128
    s0 = rate_q // 2
    s1 = rate_q - s0
    m0 = (1 << s0) - 1
    m1 = (1 << s1) - 1
    quads = (syms_u8[:, 0::2].astype(np.int64) & m0) | ((syms_u8[:, 1::2].astype(np.int64) & m1) << s0)
    words = np.zeros((M, 2 * rate_q), dtype=np.int64)
    for q in range(64):
        bp = q * rate_q
        wi = bp >> 5
        bo = bp & 31
        qv = quads[:, q]
        words[:, wi] |= (qv << bo) & 0xFFFFFFFF
        if bo + rate_q > 32:
            words[:, wi + 1] |= (qv >> (32 - bo)) & 0xFFFFFFFF

    out = np.empty_like(syms_u8)
    for q in range(64):
        bp = q * rate_q
        wi = bp >> 5
        bo = bp & 31
        val = (words[:, wi] >> bo) & 0xFFFFFFFF
        if bo + rate_q > 32:
            val |= (words[:, wi + 1] << (32 - bo)) & 0xFFFFFFFF
        out[:, 2 * q] = (val & m0).astype(np.uint8)
        out[:, 2 * q + 1] = ((val >> s0) & m1).astype(np.uint8)
    return out


class TestV14AltPacking(unittest.TestCase):
    def test_numpy_pack_unpack_all_7_rates(self) -> None:
        rng = np.random.default_rng(14)
        for rq in range(6, 13):
            s0 = rq // 2
            s1 = rq - s0
            s = np.empty((65, 128), dtype=np.uint8)
            s[:, 0::2] = rng.integers(0, 1 << s0, size=(65, 64), dtype=np.uint8)
            s[:, 1::2] = rng.integers(0, 1 << s1, size=(65, 64), dtype=np.uint8)
            got = _pack_unpack_alt_np(s, rq)
            np.testing.assert_array_equal(got, s)

    def test_shannon_rwf_exact_budget_and_monotonic(self) -> None:
        # Heavy-tailed spectrum like real Qwen3.8-27B MLP layers
        h_diag = np.sort(np.exp(np.random.default_rng(7).normal(0.0, 1.5, size=5120)))[::-1]
        rates = _shannon_rwf_rates_np(h_diag, target_w_bpw=1.80, min_rq=6, max_rq=12)
        self.assertEqual(len(rates), 20)
        self.assertEqual(sum(rates), int(round(4.0 * 1.80 * 20)))
        self.assertGreaterEqual(rates[0], rates[-1])
        self.assertTrue(all(6 <= r <= 12 for r in rates))

    @unittest.skipIf(torch is None, "PyTorch not installed in local CPU env")
    def test_torch_pack_v14_matrix_precision(self) -> None:
        assert torch is not None
        torch.manual_seed(14)
        M = 97
        rates = [6, 7, 8, 9, 10, 11, 12]
        blk_syms = []
        for rq in rates:
            s0, s1 = rq // 2, rq - rq // 2
            s = torch.empty((M, 128), dtype=torch.uint8)
            s[:, 0::2] = torch.randint(0, 1 << s0, (M, 64), dtype=torch.uint8)
            s[:, 1::2] = torch.randint(0, 1 << s1, (M, 64), dtype=torch.uint8)
            blk_syms.append(s)
        _, cb_scale = pack_qtip_cb_int8(torch.randn((1024, 2)))
        scales = torch.randn((M, len(rates))) * 0.005
        packed = pack_v14_alt_matrix(blk_syms, rates, scales, cb_scale, i8_scales=True)
        eff_sc = packed["blk_scales"][:, :M].t().float() * (packed["row_scale"].float().unsqueeze(1) / 127.0)
        sqnr = 10.0 * math.log10(float(scales.pow(2).mean()) / max(float((scales - eff_sc).pow(2).mean()), 1e-16))
        self.assertGreater(sqnr, 42.0)


if __name__ == "__main__":
    unittest.main()
