"""out[i, 0] = lowest column index of the row maximum, as float32. M <= 512.

max8 gives the row maximum; nc_find_index8 returns the FIRST position holding
that value, which is the lowest-index tie-break the spec asks for.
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
        top = nl.ndarray((rows, 8), dtype=nl.float32, buffer=nl.sbuf)
        nisa.max8(dst=top, src=x)
        idx = nl.ndarray((rows, 8), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.nc_find_index8(dst=idx, data=x, vals=top)
        nl.store(out[r:r + rows], value=nl.copy(idx[:, 1:2], dtype=nl.float32))
    return out
