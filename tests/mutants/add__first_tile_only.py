"""out = a + b, element-wise, tiled over 128-row partitions."""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, b, out):
    n = a.shape[0]
    for r in range(0, min(n, P), P):
        e = min(r + P, n)
        nl.store(out[r:e], value=nl.add(nl.load(a[r:e]), nl.load(b[r:e])))
    return out
