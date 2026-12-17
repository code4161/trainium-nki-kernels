"""out = a @ b, a [M, K], b [K, N], N <= 512.

The tensor engine contracts over the partition axis, so each a block is loaded
already transposed ([K, M]) and accumulated in float32 across K tiles.
"""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, b, out):
    m, k = a.shape
    n = b.shape[1]
    for i in range(0, m, P):
        mi = min(P, m - i)
        acc = nl.zeros((mi, n), dtype=nl.float32)
        for j in range(0, k, P):
            kj = min(P, k - j)
            at = nl.copy(nl.load_transpose2d(a[i:i + mi, j:j + kj]), dtype=nl.bfloat16)
            acc[:, :] = nl.add(acc, nl.matmul(at, nl.copy(nl.load(b[j:j + kj]), dtype=nl.bfloat16), transpose_x=True))
        nl.store(out[i:i + mi], value=acc)
    return out
