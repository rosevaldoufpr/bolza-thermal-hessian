"""Cota rigorosa ℓ''(0) <= c·ℓ(0) para toda geodésica fechada (entrega 102).

Argumento (ver relatório):
1. X_t = família de octógonos (2-jato da 93; um termo O(t³) fecha os ângulos exatamente sem mudar
   o 2-jato). A aplicação triângulo a triângulo X_0 -> X_t é contínua e lipschitziana; logo
   ℓ_t(γ) <= L_t(γ0) com igualdade e mesma derivada em t=0, e
   ℓ''(0) <= ∫_γ0 [B(T,T) - A(T,T)²/4] ds <= ∫_γ0 q ds,  q = λ_max(g0⁻¹G2).
2. q = (τ + sqrt(τ²-4δ))/2, τ e δ razões de polinômios exatos (polinomios_metrica.py).
   Faixa de cada polinômio numa célula quadrada de meia-largura h: valor e gradiente no centro em
   float64 com cota de arredondamento + resto de 2ª ordem pela soma dos |coeficientes|.
3. Perto do vértice P (8 vértices = um ponto; inj(P) = sístole/2): uma geodésica fechada passa no
   máximo a fração 2s/sístole do seu comprimento em B(P,s), s <= sístole/2. Camadas:
   c = q_max(s_K) + Σ_i (q_max(s_i) - q_max(s_{i+1}))·min(1, 2 s_{i+1}/sístole).
"""
import json, sys
import numpy as np
from mpmath import mp, mpf
mp.dps = 40
EPS = 2.0**-52
P = json.load(open('results/certificate_102/Polinomios_metrica.json'))

def prep(terms):
    I = np.array([t[0] for t in terms]); J = np.array([t[1] for t in terms])
    c = np.array([float(mpf(t[2])) for t in terms]); A = np.abs(c)
    deg = int((I+J).max())
    coef_err = A.sum()*EPS            # arredondamento dos coeficientes
    return dict(I=I, J=J, c=c, A=A, deg=deg, coef_err=coef_err,
                d2=0.5*np.sum(A*(I*(I-1) + 2*I*J + J*(J-1))))

def rng(p, u0, v0, h):
    """Faixa rigorosa: Taylor de 2ª ordem no centro + resto de 3ª ordem global; erros de float."""
    I, J, c, A = p['I'], p['J'], p['c'], p['A']
    def mono(di, dj):
        fi = np.ones_like(I, float); fj = np.ones_like(J, float)
        for k in range(di): fi = fi*(I-k)
        for k in range(dj): fj = fj*(J-k)
        ok = (I >= di) & (J >= dj)
        M = np.where(ok, u0[:, None]**np.maximum(I-di, 0) * v0[:, None]**np.maximum(J-dj, 0), 0.)
        return M @ (c*fi*fj), M @ (A*np.abs(fi*fj))
    val, e0 = mono(0, 0); pu, e1 = mono(1, 0); pv, e2 = mono(0, 1)
    puu, e3 = mono(2, 0); puv, e4 = mono(1, 1); pvv, e5 = mono(0, 2)
    N = I+J; d3 = np.sum(A*N*(N-1)*(N-2))/6*h**3
    g = 8*(p['deg']+3+len(c))*EPS
    err = g*(e0 + h*(e1+e2) + h*h*(e3+2*e4+e5)) + p['coef_err']*(1+3*h)
    rad = h*(np.abs(pu)+np.abs(pv)) + 0.5*h*h*(np.abs(puu)+2*np.abs(puv)+np.abs(pvv)) + d3 + err
    return val - rad, val + rad

def div(nlo, nhi, dlo, dhi):
    dlo = np.where(dlo > 0, dlo, np.nan)
    cands = np.stack([nlo/dlo, nlo/dhi, nhi/dlo, nhi/dhi])
    return cands.min(0), cands.max(0)

r2 = np.sqrt(2); C = 3+2*r2; H = 2*C-1
SIS = 2*np.arccosh(1+r2)*(1-1e-14)

def cells(fam, n, tol=0.02, maxdepth=8):
    """Refinamento adaptativo: célula com denominador não positivo ou faixa larga é dividida em 4."""
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); m = (I+J) <= n-1
    U = (2*I[m]+1)/(2*n); V = (2*J[m]+1)/(2*n); h = 1/(2*n)
    D, Qs = [], []; depth = 0; nfinal = 0
    while len(U):
        d = np.empty(len(U)); q = np.empty(len(U)); w = np.empty(len(U))
        for k in range(0, len(U), 100000):
            d[k:k+100000], q[k:k+100000], w[k:k+100000] = cells_chunk(fam, U[k:k+100000], V[k:k+100000], h)
        bad = ~np.isfinite(q) | (w > tol*np.maximum(1, np.abs(q)))
        if depth == maxdepth:
            assert np.all(np.isfinite(q)), "denominador não positivo"; bad[:] = False
        D.append(d[~bad]); Qs.append(q[~bad]); nfinal += int((~bad).sum())
        U, V = U[bad], V[bad]; h = h/2
        U = np.concatenate([U-h, U+h, U-h, U+h]); V = np.concatenate([V-h, V-h, V+h, V+h])
        keep = (U - h) + (V - h) <= 1 + 1e-15   # células que tocam o triângulo
        U, V = U[keep], V[keep]; depth += 1
    print('  células finais', nfinal, 'profundidade', depth-1)
    return np.concatenate(D), np.concatenate(Qs)

def cells_chunk(fam, u0, v0, h):
    pp = {k: prep(P[fam][k]) for k in ['tau_n', 'tau_d', 'del_n', 'del_d', 'Q0']}
    tl, th = div(*rng(pp['tau_n'], u0, v0, h), *rng(pp['tau_d'], u0, v0, h))
    dlo, dhi = div(*rng(pp['del_n'], u0, v0, h), *rng(pp['del_d'], u0, v0, h))
    disc_hi = np.maximum(tl**2, th**2) - 4*dlo
    q = (th + np.sqrt(np.maximum(disc_hi, 0)))/2*(1+1e-12) + 1e-12
    disc_lo = np.minimum(np.where(tl*th > 0, np.minimum(tl**2, th**2), 0.), np.inf) - 4*dhi
    qlo = (tl + np.sqrt(np.maximum(disc_lo, 0)))/2
    width = q - qlo
    # distância aos vértices p1, p2 (t=0): cosh d = (aC + u + vH)/sqrt(Q0), linear/raiz
    Qlo, Qhi = rng(pp['Q0'], u0, v0, h); assert np.all(Qlo > 0)
    a0 = 1-u0-v0
    # cota superior da distância a P (distância a um levantamento particular de P >= distância real)
    n1hi = a0*C + u0 + v0*H + h*(abs(1-C) + abs(H-C)) + 1e-12
    n2hi = a0*C + u0*H + v0 + h*(abs(H-C) + abs(1-C)) + 1e-12
    ch = np.minimum(n1hi, n2hi)/np.sqrt(Qlo)
    d = np.arccosh(np.maximum(ch, 1))*(1+1e-12) + 1e-12
    return d, q, width

def layer_cake(d, q, K=400):
    """q(x) <= Q(d(x,P)), Q(s) = max{q_célula : d_sup(célula) >= s} (decrescente)."""
    s = SIS/2*np.arange(K+1)/K
    order = np.argsort(-d); ds = d[order]; qs = np.maximum.accumulate(q[order])
    qm = np.array([qs[max(np.searchsorted(-ds, -x, side='right')-1, 0)] if (ds >= x).any() else 0. for x in s])
    c = qm[-1] + np.sum((qm[:-1]-qm[1:])*np.minimum(1, 2*s[1:]/SIS))
    return float(c), float(qm[0]), float(qm[-1])

if __name__ == '__main__':
    out = {}
    for fam in ['F_A', 'F_B']:
        out[fam] = {}
        for n in [256]:
            d, q = cells(fam, n)
            c, q0, qf = layer_cake(d, q)
            out[fam][n] = dict(c=c, q_max=q0, q_longe_do_vertice=qf)
            print(fam, n, out[fam][n], flush=True)
    json.dump(out, open('results/certificate_102/Cota_lpp.json', 'w'), indent=1)
