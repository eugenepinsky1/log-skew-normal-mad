"""High-precision MAD/SD of the LSN for large w (double precision fails beyond w ~ 7)."""
import mpmath as mp
mp.mp.dps = 40

def ratio_mp(w, a):
    w = mp.mpf(w)
    if a == -mp.inf:
        dens = lambda z: 2 * mp.npdf(z) if z < 0 else mp.mpf(0); hi = 0; d = -1
    else:
        a = mp.mpf(a); d = a / mp.sqrt(1 + a * a)
        dens = lambda z: 2 * mp.npdf(z) * mp.ncdf(a * z); hi = mp.inf
    m1 = 2 * mp.exp(w * w / 2) * mp.ncdf(d * w)
    m2 = 2 * mp.exp(2 * w * w) * mp.ncdf(2 * d * w)
    c = mp.log(m1) / w
    if c >= hi:
        return mp.mpf(0)
    pts = [c, hi] if hi == 0 else [c, c + 1, w, w + 10, mp.inf]
    pts = sorted(set(p for p in pts if p >= c))
    up = mp.quad(lambda z: mp.exp(w * z) * dens(z), pts)
    q = mp.quad(dens, pts)
    return 2 * (up - m1 * q) / mp.sqrt(m2 - m1 * m1)

if __name__ == '__main__':
    import numpy as np
    for w in [1, 1.2, 2, 5, 7, 8, 10, 15, 20, 30]:
        rinf = ratio_mp(w, -mp.inf)
        best = max((float(ratio_mp(w, -10 ** e)), -10 ** e) for e in np.linspace(-1, 4, 26))
        print(f'w={w}: r(-inf)={float(rinf):.6f}  max over finite a<0 grid={best[0]:.6f} at a={best[1]:.3g}'
              f'  r(LN)={float(ratio_mp(w,0)):.3e}', flush=True)
