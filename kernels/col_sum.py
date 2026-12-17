"""out[0, j] = sum_i a[i, j], M <= 128.

Columns live on the free axis, so the sum over rows is a contraction over the
partition axis: ones[rows, 1].T @ a_tile, accumulated in float32 across row tiles.
"""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, out):
    n, m = a.shape
    acc = nl.zeros((1, m), dtype=nl.float32)
    for r in range(0, n, P):
        rows = min(P, n - r)
        ones = nl.full((rows, 1), 1.0, dtype=nl.float32)
        acc[:, :] = nl.add(acc, nl.matmul(ones, nl.load(a[r:r + rows]), transpose_x=True))
    nl.store(out, value=acc)
    return out
