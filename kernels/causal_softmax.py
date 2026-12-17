"""Causal row softmax on [N, N]: positions j > i are excluded and written as 0.

The mask is an affine predicate (row - col >= 0) evaluated by the GpSimd engine.
Masked scores become -inf, not a finite sentinel such as -1e30 or -3e38, so a
row of valid scores below any sentinel still normalises over the right set, and
a large future score can never win the row max.
"""
import nki
import nki.isa as nisa
import nki.language as nl

P = 128


@nki.jit
def kernel(a, out):
    n = a.shape[0]
    for r in range(0, n, P):
        rows = min(P, n - r)
        x = nl.load(a[r:r + rows])
        masked = nl.ndarray((rows, n), dtype=nl.float32, buffer=nl.sbuf)
        # keep where (r + p) - j >= 0
        nisa.affine_select(dst=masked, pattern=[[-1, n]], channel_multiplier=1, on_true_tile=x,
                           on_false_value=float("-inf"), cmp_op=nl.greater_equal, offset=r)
        z = nl.exp(nl.subtract(masked, nl.max(masked, axis=1, keepdims=True)))
        nl.store(out[r:r + rows], value=nl.multiply(z, nl.reciprocal(nl.sum(z, axis=1, keepdims=True))))
    return out
