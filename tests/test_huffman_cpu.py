"""Local $0 CPU unit tests for QuinaryLUT 5-level & 3-level Huffman coding."""

import unittest
import numpy as np

from quinarylut.quant.huffman import (
    build_codebook,
    decode_streams,
    pack_streams,
    symbols_to_weights,
    weights_to_symbols,
)


class TestQuinaryHuffman(unittest.TestCase):
    def test_quinary_roundtrip_non_multiple_of_3(self) -> None:
        rng = np.random.default_rng(42)
        # Standard LLM width 2560 is NOT divisible by 3 -> tests zero-padding cleanly
        M, K = 64, 2560
        probs = np.array([0.55, 0.16, 0.16, 0.065, 0.065])
        vals = np.array([0, 1, -1, 2, -2], dtype=np.int8)
        Q = rng.choice(vals, size=(M, K), p=probs)

        syms, orig_k = weights_to_symbols(Q, mode="quinary3")
        self.assertEqual(orig_k, K)
        rec_direct = symbols_to_weights(syms, mode="quinary3", orig_k=K)
        np.testing.assert_array_equal(Q, rec_direct)

        counts = np.bincount(syms.ravel(), minlength=125)
        cb = build_codebook(counts, mode="quinary3")
        stream, offsets = pack_streams(syms, cb)
        rec_stream = decode_streams(stream, offsets, cb.dec_lut, syms.shape[1], "quinary3", K)
        np.testing.assert_array_equal(Q, rec_stream)
        self.assertLess(cb.effective_weight_bpw, 1.85)

    def test_ternary_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        Q = rng.choice(np.array([0, 1, -1], dtype=np.int8), size=(32, 1024), p=[0.86, 0.07, 0.07])
        syms, orig_k = weights_to_symbols(Q, mode="ternary4")
        counts = np.bincount(syms.ravel(), minlength=81)
        cb = build_codebook(counts, mode="ternary4")
        stream, offsets = pack_streams(syms, cb)
        rec = decode_streams(stream, offsets, cb.dec_lut, syms.shape[1], "ternary4", orig_k)
        np.testing.assert_array_equal(Q, rec)
        self.assertLess(cb.effective_weight_bpw, 0.85)


if __name__ == "__main__":
    unittest.main()
