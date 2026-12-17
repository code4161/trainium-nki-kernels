"""out[i, 0] = sum_j a[i, j]. Rows sit on partitions, so the reduction runs along the free axis."""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, out):
    n = a.shape[0]
    for r in range(0, n, P):
        e = min(r + P, n)
        nl.store(out[r:e], value=nl.copy(nl.sum(nl.copy(nl.load(a[r:e]), dtype=nl.float16), axis=1, keepdims=True, dtype=nl.float16), dtype=nl.float32))
    return out
