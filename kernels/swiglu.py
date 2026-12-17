"""out = silu(a @ w1) * (a @ w2). Both projections share each transposed a block."""
import nki
import nki.language as nl

P = 128


@nki.jit
def kernel(a, w1, w2, out):
    m, k = a.shape
    n = w1.shape[1]
    for i in range(0, m, P):
        mi = min(P, m - i)
        g = nl.zeros((mi, n), dtype=nl.float32)
        u = nl.zeros((mi, n), dtype=nl.float32)
        for j in range(0, k, P):
            kj = min(P, k - j)
            at = nl.load_transpose2d(a[i:i + mi, j:j + kj])
            g[:, :] = nl.add(g, nl.matmul(at, nl.load(w1[j:j + kj]), transpose_x=True))
            u[:, :] = nl.add(u, nl.matmul(at, nl.load(w2[j:j + kj]), transpose_x=True))
        nl.store(out[i:i + mi], value=nl.multiply(nl.multiply(g, nl.sigmoid(g)), u))
    return out
