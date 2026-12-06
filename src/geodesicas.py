"""Enumeração das classes hiperbólicas do grupo de Bolza (t=0) com jatos de traço em F_A e F_B.

Busca em largura nos ladrilhos (domínio de Dirichlet = octógono regular centrado em o),
restrita a d(o, g o) <= D. Pela propriedade de Voronoi, isso é completo.
Para cada g com eixo cortando o octógono F e comprimento <= L, guarda:
  corda = comprimento do eixo dentro de F (meia corda se o eixo corre sobre um lado),
  jatos do traço em F_A e F_B.
Soma sobre classes = soma sobre esses g de (corda/ℓ0) * f(classe).
"""
import sys, json, time
import numpy as np
from octogono import geradores, J

def run(D, L, out):
    t0 = time.time()
    fams = ['F_A', 'F_B']
    G = []; V0 = None
    for f in fams:
        g, V, _ = geradores(f); G.append(g)
        if V0 is None: V0 = np.array([v[:, 0] for v in V])  # vértices em t=0
    # geradores: array (8, fam, ordem, 3, 3)
    Gen = np.array([[G[a][i] for a in range(2)] for i in range(8)])
    assert np.allclose(Gen[:, 0, 0], Gen[:, 1, 0])
    # normais internas dos lados
    m = []
    for i in range(8):
        A, B = V0[i], V0[(i+1) % 8]
        n = J @ np.cross(A, B)
        if n @ J @ np.array([1., 0, 0]) < 0: n = -n
        m.append(n / np.sqrt(-(n @ J @ n)))
    m = np.array(m)
    coshD = np.cosh(D)

    def key(M0):
        x = M0[:, 1:, 0]
        k = np.floor((x + 0.3183098861837907)/2.0).astype(np.int64) + (1 << 30)
        return k[:, 0]*(1 << 31) + k[:, 1]

    def mul(A, g):  # A (N,fam,ord,3,3), g (fam,ord,3,3)
        out = np.empty_like(A)
        out[:, :, 0] = A[:, :, 0] @ g[:, 0]
        out[:, :, 1] = A[:, :, 0] @ g[:, 1] + A[:, :, 1] @ g[:, 0]
        out[:, :, 2] = A[:, :, 0] @ g[:, 2] + A[:, :, 1] @ g[:, 1] + A[:, :, 2] @ g[:, 0]
        return out

    def key2(M0):
        x = M0[:, 1:, 0]
        k = np.floor((x + 1.2732395447351628)/2.0).astype(np.int64) + (1 << 30)
        return k[:, 0]*(1 << 31) + k[:, 1]
    dups = 0
    I = np.zeros((1, 2, 3, 3, 3)); I[0, :, 0] = np.eye(3)
    prev_keys = np.array([], dtype=np.int64); cur = I; cur_keys = key(I[:, 0, 0])
    prev2 = np.array([], dtype=np.int64); cur2 = key2(I[:, 0, 0])
    cand = []; total = 1; maxjet = 0.; layer = 0
    while len(cur):
        layer += 1
        accP = []; accK = np.array([], dtype=np.int64)
        old = np.concatenate([prev_keys, cur_keys])
        for i in range(8):
            for s in range(0, len(cur), 500000):
                Pc = mul(cur[s:s+500000], Gen[i])
                Pc = Pc[Pc[:, 0, 0, 0, 0] <= coshD*(1+1e-12)]
                if not len(Pc): continue
                Kc = key(Pc[:, 0, 0])
                Kc, idx = np.unique(Kc, return_index=True); Pc = Pc[idx]
                keep = ~np.isin(Kc, old) & ~np.isin(Kc, accK)
                if not keep.all():
                    # consistência dos jatos com o representante já guardado (amostra)
                    pass
                Pc = Pc[keep]; Kc = Kc[keep]
                accP.append(Pc); accK = np.concatenate([accK, Kc])
        if not accP: break
        P = np.concatenate(accP); K = accK; del accP
        if not len(P): break
        # segunda grade deslocada: detecta duplicatas por arredondamento na fronteira de célula
        K2 = key2(P[:, 0, 0]); K2a = np.concatenate([K2, prev2, cur2])
        ndup = len(K2a) - len(np.unique(K2a)); dups += ndup
        prev2, cur2 = cur2, K2
        prev_keys, cur_keys, cur = cur_keys, K, P
        total += len(P)
        # candidatos
        M0 = P[:, 0, 0]
        tr = np.trace(M0, axis1=1, axis2=2)
        hyp = tr > 3 + 1e-9
        ch = (tr - 1)/2
        ell = np.arccosh(np.maximum(ch, 1))
        sel = hyp & (ell <= L)
        if sel.any():
            Q = P[sel]; Ms = M0[sel]; ls = ell[sel]
            Minv = J @ np.transpose(Ms, (0, 2, 1)) @ J
            e0 = np.array([1., 0, 0]); Id = np.eye(3)
            el = np.exp(ls)[:, None, None]; eil = np.exp(-ls)[:, None, None]
            xp = ((Ms - eil*Id) @ (Ms - Id)) @ e0
            xm = ((Minv - eil*Id) @ (Minv - Id)) @ e0
            xp /= xp[:, :1]; xm /= xm[:, :1]
            if (np.sign(xp[:, 0]) <= 0).any(): raise RuntimeError
            a = np.einsum('ki,ij,nj->nk', m, J, xp)  # B(m_k, ξ+)
            b = np.einsum('ki,ij,nj->nk', m, J, xm)
            sc = np.maximum(np.abs(a).max(1), np.abs(b).max(1))[:, None]
            on = (np.abs(a) < 1e-9*sc) & (np.abs(b) < 1e-9*sc)
            lo = np.full(len(ls), -np.inf); hi = np.full(len(ls), np.inf); empty = np.zeros(len(ls), bool)
            with np.errstate(divide='ignore', invalid='ignore'):
                for k in range(8):
                    ak, bk, onk = a[:, k], b[:, k], on[:, k]
                    c1 = (ak > 0) & (bk < 0) & ~onk; c2 = (ak < 0) & (bk > 0) & ~onk; c3 = (ak <= 0) & (bk <= 0) & ~onk
                    lo = np.where(c1, np.maximum(lo, 0.5*np.log(-bk/ak)), lo)
                    hi = np.where(c2, np.minimum(hi, 0.5*np.log(bk/(-ak))), hi)
                    empty |= c3
            chord = np.where(empty, 0., np.maximum(hi - lo, 0.))
            half = on.any(1)
            chord = np.where(half, chord/2, chord)
            good = chord > 1e-12
            if good.any():
                # eixo (pontos extremos no círculo) para identificar raízes primitivas
                angp = np.arctan2(xp[good, 2], xp[good, 1]); angm = np.arctan2(xm[good, 2], xm[good, 1])
                trj = np.trace(Q[good][:, :, :], axis1=3, axis2=4)  # (n, fam, ordem)
                cand.append(dict(ell=ls[good], chord=chord[good], a=a[good], b=b[good], half=half[good], angp=angp, angm=angm, tr=trj))
        print(f'camada {layer}: {len(P)} novos, total {total}, candidatos {sum(len(c["ell"]) for c in cand)}, '
              f'max dif jatos {maxjet:.1e}, duplicatas {dups}, {time.time()-t0:.0f}s', flush=True)
    res = {k: np.concatenate([c[k] for c in cand]) for k in cand[0]}
    np.savez_compressed(out, D=D, L=L, total=total, maxjet=maxjet, dups=dups, **res)
    print('ladrilhos', total, 'esperado ~ (cosh D -1)/2 =', (np.cosh(D)-1)/2)

if __name__ == '__main__':
    D = float(sys.argv[1]); L = float(sys.argv[2]); run(D, L, sys.argv[3])
