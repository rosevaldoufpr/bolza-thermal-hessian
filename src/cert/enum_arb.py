"""Enumeração certificada em aritmética intervalar (arb, 128 bits) dos elementos g do grupo de Bolza
com d(o, g·o) <= D (entrega 108). Substitui a busca em float64 das entregas 101–105.

Certificados:
 (a) inclusão conservadora: g entra se o limite inferior de cosh d(o,g·o) = (g)_{00} for <= cosh D;
 (b) deduplicação por células de lado 2 na parte espacial de g·o: centros distintos distam
     >= sep = 2 senh(d_min/2) > 2√2 + 2·raio, logo dois elementos distintos nunca caem na mesma célula;
 (c) a posteriori: nenhum par de centros em células vizinhas a distância < 1 (sem duplicatas);
 (d) completude: propriedade de Voronoi (o segmento de o a g·o só atravessa ladrilhos cujo centro está
     a distância <= d(o,g·o) de o; ladrilhos consecutivos são vizinhos por um lado) + (a) + (b).
Saída (npz): por camada, pai e gerador de cada ladrilho; para os elementos hiperbólicos com
ℓ possivelmente <= L, a palavra e as enclausuras de ℓ.
"""
import sys, time, json, pickle
import numpy as np
from flint import arb, arb_mat, ctx
import arb_comum as A
ctx.prec = 200
G = [g[0] for g in A.geradores('F_A')[0]]
ctx.prec = 128

def run(D, L, out):
    t0 = time.time()
    dmin = min(g[0, 0].acosh() for g in G)
    sep = float((2*(dmin/2).sinh()).lower())
    coshD = arb(D).cosh(); trL = 2*arb(L).cosh() + 1
    one = arb_mat([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    cur = [one]; curK = {(0, 0): (0.0, 0.0)}; prevK = {}
    allc = [np.zeros((1, 2))]; par_all = [np.array([-1], np.int32)]; gen_all = [np.array([-1], np.int8)]
    cand = []; maxrad = 0.0; layer = 0; total = 1; ndup = 0
    NB = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    def found(k, x1, x2, dicts):
        for a, b in NB:
            kk = (k[0] + a, k[1] + b)
            for dct in dicts:
                c = dct.get(kk)
                if c is not None and (c[0] - x1)**2 + (c[1] - x2)**2 < 1.0: return True
        return False
    while cur:
        layer += 1
        nxt = []; nxtK = {}; par = []; gg = []; cen = []
        for j, M in enumerate(cur):
            for i in range(8):
                P = M*G[i]
                x0 = P[0, 0]
                if x0.lower() > coshD: continue
                x1 = float(P[1, 0].mid()); x2 = float(P[2, 0].mid())
                k = (int(np.floor(x1/2)), int(np.floor(x2/2)))
                if found(k, x1, x2, (curK, prevK, nxtK)): ndup += 1; continue
                assert k not in nxtK
                nxtK[k] = (x1, x2); nxt.append(P); par.append(j); gg.append(i); cen.append((x1, x2))
                r = max(float(P[1, 0].rad()), float(P[2, 0].rad()))
                if r > maxrad: maxrad = r
                tr = P[0, 0] + P[1, 1] + P[2, 2]
                if tr.lower() <= trL and tr.upper() > 3:
                    cand.append((layer, len(nxt) - 1))
        prevK, curK, cur = curK, nxtK, nxt
        if not cur: break
        total += len(cur)
        allc.append(np.array(cen)); par_all.append(np.array(par, np.int32)); gen_all.append(np.array(gg, np.int8))
        print(f'camada {layer}: {len(cur)} novos, total {total}, candidatos {len(cand)}, raio max {maxrad:.1e}, '
              f'{time.time()-t0:.0f}s', flush=True)
    assert sep > 2*np.sqrt(2) + 2*maxrad + 1e-9
    C = np.concatenate(allc)
    K = (np.floor(C/2).astype(np.int64) + (1 << 30)); K = K[:, 0]*(1 << 31) + K[:, 1]
    order = np.argsort(K); Ks = K[order]; Cs = C[order]
    assert len(np.unique(Ks)) == len(Ks)
    kx = Ks >> 31; ky = Ks & ((1 << 31) - 1); mind = np.inf
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0: continue
            nk = (kx + dx)*(1 << 31) + (ky + dy)
            pos = np.minimum(np.searchsorted(Ks, nk), len(Ks) - 1); hit = Ks[pos] == nk
            if hit.any(): mind = min(mind, float(np.sqrt(((Cs[hit] - Cs[pos[hit]])**2).sum(1)).min()))
    print("mind", mind, "total", total, flush=True)
    assert mind > 1.0
    info = dict(D=D, L=L, total=total, sep=sep, raio_max=maxrad, menor_dist_vizinhos=mind,
                esperado_area=float(((coshD - 1)/2).mid()), camadas=layer - 1, candidatos=len(cand), tempo_s=time.time()-t0)
    pickle.dump(dict(par=par_all, gen=gen_all, cand=cand, info=info), open(out, 'wb'))
    print(json.dumps(info), flush=True)

if __name__ == '__main__':
    run(float(sys.argv[1]), float(sys.argv[2]), sys.argv[3])
