"""out = relu(a @ b + c), c [1, N] added to every row.

The bias joins the accumulator as one more rank-1 matmul (ones[1, M].T @ c), so it
is broadcast across partitions by the tensor engine rather than by a copy loop.
"""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, b, c, out):
    m, k = a.shape
    n = b.shape[1]
    bias = nl.load(c)
    for i in range(0, m, P):
        mi = min(P, m - i)
        acc = nl.zeros((mi, n), dtype=nl.float32)
        acc[:, :] = nl.matmul(nl.full((1, mi), 1.0, dtype=nl.float32), bias, transpose_x=True)
        for j in range(0, k, P):
            kj = min(P, k - j)
            at = nl.load_transpose2d(a[i:i + mi, j:j + kj])
            acc[:, :] = nl.add(acc, nl.matmul(at, nl.load(b[j:j + kj]), transpose_x=True))
        nl.store(out[i:i + mi], value=nl.relu(acc))
    return out
