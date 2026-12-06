"""Cotas unilaterais para ℓ > L1 e fechamento do certificado (entrega 102).

Para cada elemento g (eixo cortando F), termo = corda·(ψ''ℓ'² + ψ'ℓ'')/ℓ.
F: ψ' > 0, ψ'' < 0 em [L1, ∞)  =>  termo <= corda·c·ψ'          (ℓ'' <= cℓ, ℓ'² >= 0)
S: ψ' < 0, ψ'' > 0 em [L1, ∞)  =>  termo >= -corda·c·|ψ'|
Faixa média L1 < ℓ <= LM: soma direta sobre os representantes enumerados (D=18, float validado).
Cauda ℓ > LM: Σ corda·w(ℓ) <= -w(LM)T(LM) + Σ_i T̄(x_i)(w(x_{i-1}) - w(x_i)), w = |ψ'| decrescente,
  T(x) = Σ_{ℓ<=x} corda  <=  T̄(x) = A_w P(ρ_w(x))/(2 sinh w)  (tubos de largura w em volta dos eixos),
  A_w = área(F)cosh w + perímetro·sinh w + 2π(cosh w - 1)   (Steiner hiperbólico),
  cosh ρ_w = 1 + (cosh x - 1)cosh²w,  P(r) = (cosh(r + r0) - 1)/(cosh r0 - 1), r0 = sístole/2.
"""
import json, sys
import numpy as np
import arb_comum as A
from flint import arb

L1 = 12.02; LM = 14.4; X = 120.0
CC = {'F_A': 8.08427163175921, 'F_B': 15.92833467422933}
PERIM = 8*A.SIS          # lado do octógono = sístole
AREA = 4*A.PI
r0 = A.SIS/2

def Tbar(x, w):
    x = arb(x); w = arb(w)
    Aw = AREA*w.cosh() + PERIM*w.sinh() + 2*A.PI*(w.cosh() - 1)
    rho = (1 + (x.cosh() - 1)*w.cosh()**2).acosh()
    P = ((rho + r0).cosh() - 1)/(r0.cosh() - 1)
    return Aw*P/(2*w.sinh())

def grade():
    xs = list(np.round(np.arange(L1 - 0.02, 40.0, 0.02), 10)) + list(np.arange(40.0, X + 1e-9, 0.25))
    return [float(x) for x in xs]

def sinais_e_w(theta, obs, b):
    """Enclausura ψ', ψ'' em cada segmento [x_i, x_{i+1}] e w nos pontos da grade."""
    xs = grade(); ok = True; wpts = []
    for xa, xb in zip(xs[:-1], xs[1:]):
        ball = arb((xa+xb)/2, (xb-xa)/2)
        _, p1, p2, _ = A.psi_series(ball, theta, obs, b=b)
        if obs == 'F': ok &= bool(p1 > 0) and bool(p2 < 0)
        else: ok &= bool(p1 < 0) and bool(p2 > 0)
    for x in xs:
        _, p1, _, _ = A.psi_series(arb(x), theta, obs, b=b); wpts.append(abs(p1))
    return ok, xs, wpts

def faixa_media(theta, obs, dados, b):
    ell, chord = dados
    sel = (ell > L1) & (ell <= LM)
    u, inv = np.unique(np.round(ell[sel], 7), return_inverse=True)
    csum = np.bincount(inv, weights=chord[sel])
    tot = arb(0)
    for lv, cs in zip(u, csum):
        _, p1, _, _ = A.psi_series(arb(lv, lv*1e-8 + 1e-7), theta, obs, b=b)
        tot += abs(p1)*arb(cs*(1 + 1e-6) + 1e-9*len(u))
    T_LM = float(chord[ell <= LM].sum())*(1 - 1e-6)
    return tot, T_LM, len(u)

def cauda(xs, wpts, T_LM, w):
    i0 = next(i for i, x in enumerate(xs) if x >= LM)
    tot = -wpts[i0]*arb(T_LM)
    for i in range(i0 + 1, len(xs)):
        dif = wpts[i-1] - wpts[i]
        dif = arb(float(dif.upper())) if dif.upper() > 0 else arb(0)
        tot += Tbar(xs[i], w)*dif
    # além de X: w(X)·T̄ cresce como e^x e w decai como e^{-(m+1/2)x}; cota analítica (ver relatório)
    resto_X = Tbar(X + 1, w)*wpts[-1]
    return tot + resto_X, resto_X

def certificar(bb, th, obs, dados, ex):
    ok, xs, wpts = sinais_e_w(th, obs, bb)
    mid, T_LM, nu = faixa_media(th, obs, dados, bb)
    best = None
    for w in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        tl, rX = cauda(xs, wpts, T_LM, w)
        if best is None or tl.upper() < best[0].upper(): best = (tl, w, rX)
    tl, w, rX = best
    rec = {}
    for fam in ['F_A', 'F_B']:
        lo, hi = ex['resultados'][f'b={bb}_theta={th}_{obs}'][fam]['H_parcial']
        corr = float(((mid + tl)*CC[fam]/(4*A.PI)).upper())
        if obs == 'F':
            lim = hi + corr; certo = ok and lim < 0
            rec[fam] = dict(H_exato_ate_L1=[lo, hi], correcao_max=corr, H_cota_superior=lim, sinal_certificado='H_F < 0' if certo else 'não fecha')
        else:
            lim = lo - corr; certo = ok and lim > 0
            rec[fam] = dict(H_exato_ate_L1=[lo, hi], correcao_max=corr, H_cota_inferior=lim, sinal_certificado='H_S > 0' if certo else 'não fecha')
    rec['sinais_psi_ok'] = ok; rec['faixa_media'] = float(mid.upper()); rec['comprimentos_faixa_media'] = nu
    rec['cauda'] = float(tl.upper()); rec['largura_tubo'] = w; rec['resto_alem_X'] = float(rX.upper())
    return rec

if __name__ == '__main__':
    d = np.load(sys.argv[1]); dados = (d['ell'], d['chord'])
    ex = json.load(open(sys.argv[2]))
    out = dict(L1=L1, LM=LM, X=X, c=CC, certificados={})
    for bb in ex['bs']:
        for th in [0.5, 0.75, 1.0]:
            for obs in 'FS':
                rec = certificar(bb, th, obs, dados, ex)
                out['certificados'][f'b={bb}_theta={th}_{obs}'] = rec
                print(bb, th, obs, json.dumps(rec), flush=True)
                json.dump(out, open(sys.argv[3], 'w'), indent=1)
