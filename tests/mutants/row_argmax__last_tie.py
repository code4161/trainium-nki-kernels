"""Planted bug: on a tie this returns the HIGHEST index (max of matching indices)."""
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
        idx = nl.ndarray((rows, m), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=idx, pattern=[[1, m]], offset=0, channel_multiplier=0)
        hit = nl.equal(x, nl.max(x, axis=1, keepdims=True), dtype=nl.float32)
        nl.store(out[r:r + rows], value=nl.max(nl.multiply(hit, idx), axis=1, keepdims=True))
    return out
