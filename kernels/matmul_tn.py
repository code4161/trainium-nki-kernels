"""out = a.T @ b, a [K, M], b [K, N]. a is already laid out with K on partitions, so no transpose."""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, b, out):
    k, m = a.shape
    n = b.shape[1]
    for i in range(0, m, P):
        mi = min(P, m - i)
        acc = nl.zeros((mi, n), dtype=nl.float32)
        for j in range(0, k, P):
            kj = min(P, k - j)
            acc[:, :] = nl.add(acc, nl.matmul(nl.load(a[j:j + kj, i:i + mi]), nl.load(b[j:j + kj]),
                                              transpose_x=True))
        nl.store(out[i:i + mi], value=acc)
    return out
