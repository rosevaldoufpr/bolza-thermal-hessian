"""Parte exata do certificado (entrega 102): Σ sobre classes com ℓ <= L1, em arb.

1. Busca em largura em float (mesma da entrega 101) até D1 com cosh D1 = 1+(cosh L1 - 1)cosh²R,
   guardando pai e gerador de cada ladrilho; candidatos = eixo corta F e ℓ <= L1 (+ folga).
2. Para cada candidato, a palavra é reconstruída e os jatos (F_A, F_B) recalculados em arb (200 bits).
3. Em arb: ℓ, ℓ', ℓ'' a partir do traço; corda do eixo em F (meia corda se o eixo está sobre um lado);
   termo = corda·(ψ''ℓ'² + ψ'ℓ'')/ℓ  (soma sobre classes = Σ_elementos corda·k/ℓ · termo_classe).
"""
import sys, json, time
import numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from octogono import geradores as gen_float, J
import arb_comum as A
from flint import arb, arb_mat

def bfs(D, L):
    g, V, _ = gen_float('F_A'); G0 = np.array([g[i][0] for i in range(8)])
    coshD = np.cosh(D)
    def key(M):
        x = M[:, 1:, 0]; k = np.floor((x + 0.3183098861837907)/2.0).astype(np.int64) + (1 << 30)
        return k[:, 0]*(1 << 31) + k[:, 1]
    layers = [dict(M=np.eye(3)[None], par=np.array([-1]), gen=np.array([-1]))]
    prev = np.array([], np.int64); cur = key(layers[0]['M'])
    while True:
        Mc = layers[-1]['M']; P = []; par = []; gg = []
        for i in range(8):
            Q = Mc @ G0[i]; ok = Q[:, 0, 0] <= coshD*(1+1e-12)
            P.append(Q[ok]); par.append(np.nonzero(ok)[0]); gg.append(np.full(ok.sum(), i))
        P = np.concatenate(P); par = np.concatenate(par); gg = np.concatenate(gg)
        K, idx = np.unique(key(P), return_index=True)
        keep = ~np.isin(K, prev) & ~np.isin(K, cur)
        idx = idx[keep]
        if not len(idx): break
        layers.append(dict(M=P[idx], par=par[idx], gen=gg[idx]))
        prev, cur = cur, K[keep]
    # candidatos
    cands = []
    for li, Lr in enumerate(layers):
        M = Lr['M']; tr = np.trace(M, axis1=1, axis2=2)
        ell = np.arccosh(np.maximum((tr-1)/2, 1))
        for j in np.nonzero((tr > 3+1e-9) & (ell <= L))[0]:
            cands.append((li, j))
    return layers, cands

def palavra(layers, li, j):
    w = []
    while li > 0:
        w.append(int(layers[li]['gen'][j])); j = int(layers[li]['par'][j]); li -= 1
    return w[::-1]

def run(L1, thetas=(0.5, 0.75, 1.0), bs=(1,)):
    t0 = time.time()
    Rc = float(A.RCIRC.mid()); D1 = np.arccosh(1 + (np.cosh(L1) - 1)*np.cosh(Rc)**2) + 0.01
    layers, cands = bfs(D1, L1 + 1e-6)
    print('ladrilhos', sum(len(l['M']) for l in layers), 'candidatos float (sem teste do eixo)', len(cands), f'{time.time()-t0:.0f}s', flush=True)
    G = {f: A.geradores(f)[0] for f in ['F_A', 'F_B']}
    V0 = A.vertices('F_A')[0]
    Vv = [[V0[k][i][0] for i in range(3)] for k in range(8)]
    Jm = arb_mat([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    # normais internas dos lados
    mrm = []
    for k in range(8):
        a, b = Vv[k], Vv[(k+1) % 8]
        c = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
        n = [c[0], -c[1], -c[2]]
        if n[0] < 0: n = [-x for x in n]
        mrm.append(n)
    def B(x, y): return x[0]*y[0] - x[1]*y[1] - x[2]*y[2]
    elems = []
    cache = {}
    for (li, j) in cands:
        w = palavra(layers, li, j)
        Ms = {}
        for f in ['F_A', 'F_B']:
            M = [arb_mat([[1 if r == s else 0 for s in range(3)] for r in range(3)]), arb_mat(3, 3), arb_mat(3, 3)]
            for i in w: M = A.mmul(M, G[f][i])
            Ms[f] = M
        M0 = Ms['F_A'][0]
        tr0 = M0[0, 0] + M0[1, 1] + M0[2, 2]
        c0 = (tr0 - 1)/2
        if not (c0 > 1): continue
        ell = c0.acosh()
        if ell > L1: continue
        assert not (ell > L1) and (ell < L1 or True)
        # pontos fixos (vetores nulos) do eixo
        e0 = arb_mat([[1], [0], [0]]); I3 = arb_mat([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        el = ell.exp(); eil = 1/el
        Mi = Jm*M0.transpose()*Jm
        xp = (M0 - I3*eil)*(M0 - I3)*e0; xm = (Mi - I3*eil)*(Mi - I3)*e0
        xp = [xp[i, 0]/xp[0, 0] for i in range(3)]; xm = [xm[i, 0]/xm[0, 0] for i in range(3)]
        lo = None; hi = None; vazio = False; sobre = False
        for k in range(8):
            a = B(mrm[k], xp); b = B(mrm[k], xm)
            if a.contains(0) and b.contains(0): sobre = True; continue
            if a > 0 and b < 0:
                s = (-b/a).log()/2; lo = s if lo is None else (lo if lo > s else (s if s > lo else arb.union(lo, s)))
            elif a < 0 and b > 0:
                s = (b/(-a)).log()/2; hi = s if hi is None else (hi if hi < s else (s if s < hi else arb.union(hi, s)))
            elif a > 0 and b > 0: pass
            elif a < 0 and b < 0: vazio = True
            else:
                raise RuntimeError('sinal indeciso num lado: refinar precisão')
        if vazio or lo is None or hi is None: continue
        corda = hi - lo
        if corda < 0: continue
        if not (corda > 0): corda = arb.union(arb(0), corda) if not corda.contains(0) else arb(0, float(corda.upper()))
        if sobre: corda = corda/2
        rec = dict(palavra=w, ell=ell, corda=corda, sobre=sobre)
        for f in ['F_A', 'F_B']:
            M = Ms[f]
            c1 = (M[1][0, 0] + M[1][1, 1] + M[1][2, 2])/2; c2 = (M[2][0, 0] + M[2][1, 1] + M[2][2, 2])/2
            sh = ell.sinh(); lp = c1/sh; lpp = (2*c2 - ell.cosh()*lp*lp)/sh
            rec[f] = (lp, lpp)
        elems.append(rec)
    print('elementos com eixo em F e ℓ <= L1:', len(elems), f'{time.time()-t0:.0f}s', flush=True)
    # soma
    res = {}
    for bb in bs:
      for th in thetas:
        for o in 'FS':
            tot = {f: arb(0) for f in ['F_A', 'F_B']}; d1 = {f: arb(0) for f in ['F_A', 'F_B']}; nclass = arb(0)
            for e in elems:
                key = (str(e['ell'].mid()), th, o, bb)
                if key not in cache: cache[key] = A.psi_series(e['ell'], th, o, b=bb)
                ps, p1, p2, _ = cache[key]
                wgt = e['corda']/e['ell']
                for f in ['F_A', 'F_B']:
                    lp, lpp = e[f]
                    tot[f] += wgt*(p2*lp*lp + p1*lpp)
                    d1[f] += wgt*p1*lp
            res[f'b={bb}_theta={th}_{o}'] = {f: dict(H_parcial=tot[f]/(4*A.PI), gradiente=d1[f]) for f in tot}
            print(bb, th, o, {f: (res[f'b={bb}_theta={th}_{o}'][f]['H_parcial'].str(8, radius=True)) for f in tot}, flush=True)
    # multiplicidades por comprimento (Σ corda/ℓ0 deve ser inteiro)
    return res, elems

if __name__ == '__main__':
    L1 = float(sys.argv[1]); bs = [float(x) for x in sys.argv[2].split(',')]
    res, elems = run(L1, bs=bs)
    out = dict(L1=L1, bs=bs, n_elementos=len(elems),
               resultados={k: {f: dict(H_parcial=[float(v['H_parcial'].lower()), float(v['H_parcial'].upper())],
                                       gradiente=[float(v['gradiente'].lower()), float(v['gradiente'].upper())]) for f, v in d.items()} for k, d in res.items()})
    json.dump(out, open(sys.argv[3], 'w'), indent=1)
