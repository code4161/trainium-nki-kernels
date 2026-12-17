"""out[0, j] = max_i a[i, j], M <= 128.

Each row tile is loaded transposed ([M, rows]) so the max runs along the free
axis. The running max starts from the first tile, not from a sentinel, so finite
values below any chosen sentinel (-3.25e38) still come out right.
"""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, out):
    n, m = a.shape
    acc = nl.max(nl.load_transpose2d(a[0:min(P, n)]), axis=1, keepdims=True)
    for r in range(P, n, P):
        rows = min(P, n - r)
        acc = nl.maximum(acc, nl.max(nl.load_transpose2d(a[r:r + rows]), axis=1, keepdims=True))
    nl.store(out, value=nl.transpose(acc))
    return out
