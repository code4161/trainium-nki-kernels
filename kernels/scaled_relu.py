"""out = relu(2a + b), element-wise."""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, b, out):
    n = a.shape[0]
    for r in range(0, n, P):
        e = min(r + P, n)
        x = nl.add(nl.multiply(nl.load(a[r:e]), 2.0), nl.load(b[r:e]))
        nl.store(out[r:e], value=nl.relu(x))
    return out
