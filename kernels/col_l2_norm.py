"""out[i, j] = a[i, j] / sqrt(sum_i a[i, j]^2 + 1e-6), M <= 128.

Pass 1 contracts squares over the partition axis into a [1, M] sum. Pass 2
broadcasts the [1, M] inverse norm to each row tile with a rank-1 matmul.
"""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, out):
    n, m = a.shape
    ss = nl.zeros((1, m), dtype=nl.float32)
    for r in range(0, n, P):
        rows = min(P, n - r)
        x = nl.load(a[r:r + rows])
        ones = nl.full((rows, 1), 1.0, dtype=nl.float32)
        ss[:, :] = nl.add(ss, nl.matmul(ones, nl.multiply(x, x), transpose_x=True))
    inv = nl.rsqrt(nl.add(ss, 1e-6))
    for r in range(0, n, P):
        rows = min(P, n - r)
        scale = nl.matmul(nl.full((1, rows), 1.0, dtype=nl.float32), inv, transpose_x=True)
        nl.store(out[r:r + rows], value=nl.multiply(nl.load(a[r:r + rows]), scale))
    return out
