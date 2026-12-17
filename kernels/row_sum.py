"""out[i, 0] = sum_j a[i, j]. Rows sit on partitions, so the reduction runs along the free axis."""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, out):
    n = a.shape[0]
    for r in range(0, n, P):
        e = min(r + P, n)
        nl.store(out[r:e], value=nl.sum(nl.load(a[r:e]), axis=1, keepdims=True))
    return out
