"""Sinais de ψ', ψ'' em [12, 120] por segmentos (enclausura sobre cada segmento) e w = |ψ'| na grade.
Grade: passo 0,02 em [12, 40], passo 0,25 em [40, 120]; LM = 14,4 é ponto da grade."""
import sys, pickle
from flint import arb
import psi_rig as P

def grade():
    xs = [arb(1200 + 2*k)/100 for k in range(1401)]           # 12,00 ... 40,00
    xs += [arb(40) + arb(k)/4 for k in range(1, 321)]          # 40,25 ... 120,00
    return xs

def sinais_e_w(theta, obs, b):
    xs = grade(); ok = True
    for xa, xb in zip(xs[:-1], xs[1:]):
        ball = arb.union(xa, xb)
        _, p1, p2, _ = P.psi_series(ball, theta, obs, b=b)
        if obs == 'F': ok &= bool(p1 > 0) and bool(p2 < 0)
        else: ok &= bool(p1 < 0) and bool(p2 > 0)
        if not ok: return False, None, None
    wpts = [abs(P.psi_series(x, theta, obs, b=b)[1]) for x in xs]
    return ok, [x.str(40, radius=True) for x in xs], [w.str(40, radius=True) for w in wpts]

if __name__ == '__main__':
    bs = [float(x) for x in sys.argv[1].split(',')]; out = {}
    for bb in bs:
        for th in [0.5, 0.75, 1.0]:
            for obs in 'FS':
                ok, xs, w = sinais_e_w(th, obs, bb); out[(bb, th, obs)] = (ok, xs, w)
                print(bb, th, obs, ok, flush=True)
    pickle.dump(out, open(sys.argv[2], 'wb'))
