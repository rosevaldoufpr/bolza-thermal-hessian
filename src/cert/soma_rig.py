"""Soma geodésica certificada até L_M = 14,4 (entrega 108).

Entrada: enumeração certificada (enum_arb.py). Para cada candidato:
 1. reconstrói a palavra e a matriz em arb (200 bits); ℓ = acosh((tr-1)/2);
 2. corda do eixo dentro de F; quando o eixo pode coincidir com um lado k (dois produtos contêm 0),
    a coincidência é DECIDIDA exatamente: o eixo é a reta do lado k sse σ_k g σ_k = g, onde σ_k é a
    reflexão no lado k (σ_k normaliza Γ, pois pertence ao grupo de triângulos estendido Δ*(2,3,8),
    de que Γ é subgrupo normal com quociente de ordem 96). σ_k g σ_k g⁻¹ ∈ Γ é a identidade
    (traço 3) ou hiperbólico (traço >= 1 + 2cosh(sístole) > 22); o teste traço < 4 é exato;
 3. faixa exata (ℓ <= L1): jatos de ℓ', ℓ'' nas famílias F_A, F_B (como na entrega 102);
    faixa média (L1 < ℓ <= LM): só ℓ e corda.
Exige lacunas: nenhum ℓ com enclausura contendo L1 ou LM.
"""
import sys, time, json, pickle
import numpy as np
from flint import arb, arb_mat, ctx
import arb_comum as A
ctx.prec = 200
L1 = arb('12.02'); LM = arb('14.4')

def palavra(par, gen, layer, j):
    w = []
    while layer > 0:
        w.append(int(gen[layer][j])); j = int(par[layer][j]); layer -= 1
    return w[::-1]

def preparar():
    G0 = [g[0] for g in A.geradores('F_A')[0]]
    GJ = {f: A.geradores(f)[0] for f in ['F_A', 'F_B']}
    V0 = A.vertices('F_A')[0]
    Vv = [[V0[k][i][0] for i in range(3)] for k in range(8)]
    mrm = []
    for k in range(8):
        a, b = Vv[k], Vv[(k+1) % 8]
        c = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
        n = [c[0], -c[1], -c[2]]
        if n[0] < 0: n = [-x for x in n]
        mrm.append(n)
    Jm = arb_mat([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    def B(x, y): return x[0]*y[0] - x[1]*y[1] - x[2]*y[2]
    # reflexão no plano de normal n (tipo espaço): σ(x) = x - 2 B(x,n)/B(n,n) n, em matriz
    sig = []
    for n in mrm:
        nn = B(n, n); Jn = [n[0], -n[1], -n[2]]
        sig.append(arb_mat([[(1 if r == c else 0) - 2*n[r]*Jn[c]/nn for c in range(3)] for r in range(3)]))
    return G0, GJ, mrm, Jm, B, sig

def corda_e_lado(M0, ell, mrm, Jm, B, sig):
    e0 = arb_mat([[1], [0], [0]]); I3 = arb_mat([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    eil = 1/ell.exp()
    Mi = Jm*M0.transpose()*Jm
    xp = (M0 - I3*eil)*(M0 - I3)*e0; xm = (Mi - I3*eil)*(Mi - I3)*e0
    xp = [xp[i, 0]/xp[0, 0] for i in range(3)]; xm = [xm[i, 0]/xm[0, 0] for i in range(3)]
    lo = None; hi = None; sobre = []
    for k in range(8):
        a = B(mrm[k], xp); b = B(mrm[k], xm)
        if a.contains(0) and b.contains(0):
            X = sig[k]*M0*sig[k]*Mi
            trX = X[0, 0] + X[1, 1] + X[2, 2]
            if trX < 4: sobre.append(k); continue
            if trX > 20: raise RuntimeError('eixo próximo do lado sem coincidir: aumentar precisão')
            raise RuntimeError('teste de lado indecidido')
        if a > 0 and b < 0:
            s = (-b/a).log()/2; lo = s if lo is None else (lo if lo > s else (s if s > lo else arb.union(lo, s)))
        elif a < 0 and b > 0:
            s = (b/(-a)).log()/2; hi = s if hi is None else (hi if hi < s else (s if s < hi else arb.union(hi, s)))
        elif a > 0 and b > 0: pass
        elif a < 0 and b < 0: return arb(0), sobre, 'fora'
        else: raise RuntimeError('sinal indeciso num lado')
    if lo is None or hi is None: raise RuntimeError('eixo sem dois cortes')
    corda = hi - lo
    if corda < 0: return arb(0), sobre, 'fora'
    if not (corda > 0):   # eixo tangente a F (passa por um vértice): corda em [0, sup]
        corda = arb(0, float(corda.upper())) if corda.upper() > 0 else arb(0)
        # enclausura [−r, r] ∩ [0, ∞) representada por bola centrada em 0; o sinal 0 <= corda é usado nas cotas
    if sobre: corda = corda/2
    return corda, sobre, 'dentro'

def run(enum_pkl, out):
    t0 = time.time()
    E = pickle.load(open(enum_pkl, 'rb')); par, gen = E['par'], E['gen']
    G0, GJ, mrm, Jm, B, sig = preparar()
    I3 = arb_mat([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    exatos = []; medios = []; nfora = 0; nsobre = 0; ntang = 0; cnt = 0
    for (layer, j) in E['cand']:
        cnt += 1
        w = palavra(par, gen, layer, j)
        M0 = I3
        for i in w: M0 = M0*G0[i]
        tr = M0[0, 0] + M0[1, 1] + M0[2, 2]
        c0 = (tr - 1)/2
        if not (c0 > 1): raise RuntimeError('traço indecidido')
        ell = c0.acosh()
        if ell > LM: continue
        if ell.contains(L1) or ell.contains(LM): raise RuntimeError(f'ℓ sobre o corte: {ell}')
        corda, sobre, st = corda_e_lado(M0, ell, mrm, Jm, B, sig)
        if st == 'fora': nfora += 1; continue
        nsobre += bool(sobre); ntang += not (corda > 0)
        if ell < L1:
            jets = {}
            for f in ['F_A', 'F_B']:
                M = [I3, arb_mat(3, 3), arb_mat(3, 3)]
                for i in w: M = A.mmul(M, GJ[f][i])
                c1 = (M[1][0, 0] + M[1][1, 1] + M[1][2, 2])/2; c2 = (M[2][0, 0] + M[2][1, 1] + M[2][2, 2])/2
                sh = ell.sinh(); lp = c1/sh; lpp = (2*c2 - ell.cosh()*lp*lp)/sh
                jets[f] = (lp.str(60, radius=True), lpp.str(60, radius=True))
            exatos.append(dict(w=w, ell=ell.str(60, radius=True), corda=corda.str(60, radius=True), sobre=sobre, jets=jets))
        else:
            medios.append(dict(w=w, ell=ell.str(60, radius=True), corda=corda.str(60, radius=True), sobre=sobre))
        if cnt % 200000 == 0:
            print(cnt, len(exatos), len(medios), f'{time.time()-t0:.0f}s', flush=True)
    info = dict(n_candidatos=len(E['cand']), n_exatos=len(exatos), n_medios=len(medios), n_fora=nfora,
                n_sobre_lado=nsobre, n_tangentes=ntang, tempo_s=time.time()-t0)
    pickle.dump(dict(exatos=exatos, medios=medios, info=info, enum_info=E['info']), open(out, 'wb'))
    print(json.dumps(info), flush=True)

if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
