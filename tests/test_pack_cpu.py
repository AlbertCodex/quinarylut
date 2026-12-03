"""Local $0 CPU unit tests for QuinaryLUT slab packing, 2-way ILP, auto-padding, and BPW audit."""

import unittest
import numpy as np

from quinarylut.quant.pack import audit_qlut_bpw, decode_qlut_slabs, pack_qlut_slabs


class TestQLUTPacker(unittest.TestCase):
    def test_quinary_2way_ilp_non_aligned_shape(self) -> None:
        rng = np.random.default_rng(123)
        # Non-multiple of 32 in M (e.g. 50) and non-multiple of 1024 in K (e.g. 2560)
        M, K = 50, 2560
        Q = rng.choice(
            np.array([0, 1, -1, 2, -2], dtype=np.int8),
            size=(M, K),
            p=[0.76, 0.10, 0.10, 0.02, 0.02],
        )
        packed = pack_qlut_slabs(Q, mode="quinary3", slab_k=1024, ilp_streams=2)
        self.assertEqual(packed.bitstream_data.size % 16, 0)
        self.assertTrue(np.all(packed.slab_offsets % 16 == 0))

        rec = decode_qlut_slabs(packed)
        self.assertEqual(rec.shape, (M, K))
        np.testing.assert_array_equal(Q, rec)

        audit = audit_qlut_bpw(packed, group_k=1024, rank=32, uv_int8=True)
        print(
            f"\n  [quinary3 2-way ILP 50x2560] eff_bpw={audit.effective_bpw:.4f} "
            f"(stream={audit.bitstream_bpw:.4f}, meta={audit.metadata_bpw:.4f}, "
            f"scales={audit.scales_bpw:.4f}, svd={audit.svd_bpw:.4f})"
        )

    def test_realistic_mlp_shape_bpw(self) -> None:
        rng = np.random.default_rng(999)
        # Realistic 27B-like tile slice: 256 x 5120
        M, K = 256, 5120
        Q = rng.choice(
            np.array([0, 1, -1, 2, -2], dtype=np.int8),
            size=(M, K),
            p=[0.78, 0.09, 0.09, 0.02, 0.02],
        )
        p1 = pack_qlut_slabs(Q, mode="quinary3", slab_k=1024, ilp_streams=1)
        p2 = pack_qlut_slabs(Q, mode="quinary3", slab_k=1024, ilp_streams=2)
        np.testing.assert_array_equal(Q, decode_qlut_slabs(p1))
        np.testing.assert_array_equal(Q, decode_qlut_slabs(p2))

        a1 = audit_qlut_bpw(p1, group_k=1024, rank=32, uv_int8=True)
        a2 = audit_qlut_bpw(p2, group_k=1024, rank=32, uv_int8=True)
        print(
            f"\n  [256x5120 quinary3] 1-way={a1.effective_bpw:.4f} BPW (meta={a1.metadata_bpw:.4f}) "
            f"| 2-way={a2.effective_bpw:.4f} BPW (meta={a2.metadata_bpw:.4f})"
        )
        # Overhead of 2-way ILP should be tiny (< 0.05 BPW)
        self.assertLess(a2.effective_bpw - a1.effective_bpw, 0.05)


if __name__ == "__main__":
    unittest.main()
