"""out = a / sqrt(mean_j(a^2) + 1e-6), per row."""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, out):
    n, m = a.shape
    for r in range(0, n, P):
        e = min(r + P, n)
        x = nl.load(a[r:e])
        ms = nl.multiply(nl.sum(nl.multiply(x, x), axis=1, keepdims=True), 1.0 / m)
        nl.store(out[r:e], value=nl.multiply(x, nl.reciprocal(nl.add(nl.sqrt(ms), 1e-6))))
    return out
