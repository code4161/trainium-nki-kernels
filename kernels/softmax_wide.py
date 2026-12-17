"""Row softmax for rows up to 2048 wide: one tile holds a full row, max-subtracted."""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, out):
    n = a.shape[0]
    for r in range(0, n, P):
        e = min(r + P, n)
        x = nl.load(a[r:e])
        z = nl.exp(nl.subtract(x, nl.max(x, axis=1, keepdims=True)))
        nl.store(out[r:e], value=nl.multiply(z, nl.reciprocal(nl.sum(z, axis=1, keepdims=True))))
    return out
