"""out[i, j] = sum_{k <= j} a[i, k], M <= 512.

One vector-engine scan per row tile: result[j] = (1 * result[j-1]) + a[j].
"""
import nki
import nki.isa as nisa
import nki.language as nl

P = 128


@nki.jit
def kernel(a, out):
    n, m = a.shape
    for r in range(0, n, P):
        rows = min(P, n - r)
        x = nl.load(a[r:r + rows])
        res = nl.ndarray((rows, m), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor_scan(dst=res, data0=nl.full((rows, m), 1.0, dtype=nl.float32), data1=x,
                                initial=1.0, op0=nl.multiply, op1=nl.add)
        nl.store(out[r:r + rows], value=res)
    return out
