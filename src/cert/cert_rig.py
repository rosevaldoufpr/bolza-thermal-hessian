"""Fechamento do certificado (entrega 108): soma exata + faixa média + Abel em [LM, X] + integral além de X.
Tudo em arb; nenhuma conversão para float antes das tabelas (que são arredondadas para fora)."""
import sys, json, pickle
from collections import defaultdict
from flint import arb, ctx
import arb_comum as A
import psi_rig as P
import cauda_rig as CR
ctx.prec = 200
# constantes c do lema ℓ'' <= cℓ (entrega 102, cota_lpp.py), arredondadas para cima
CC = {'F_A': arb('8.084272'), 'F_B': arb('15.928335')}
LM = arb('14.4')

def Tbar(x, w):
    w = arb(w); r0 = A.SIS/2
    Aw = 4*A.PI*w.cosh() + 8*A.SIS*w.sinh() + 2*A.PI*(w.cosh() - 1)
    rho = (1 + (x.cosh() - 1)*w.cosh()**2).acosh()
    return Aw*((rho + r0).cosh() - 1)/(r0.cosh() - 1)/(2*w.sinh())

def grupos(elems):
    """agrupa por comprimento (chave = ponto médio arredondado); bola = união das enclausuras."""
    g = defaultdict(list)
    for e in elems:
        l = arb(e['ell']); g[round(float(l.mid()), 9)].append(e)
    out = []
    for k, es in g.items():
        ball = arb(es[0]['ell'])
        for e in es[1:]: ball = arb.union(ball, arb(e['ell']))
        out.append((ball, es))
    return out

def fechar(soma_pkl, sinais, bs, out):
    S = pickle.load(open(soma_pkl, 'rb'))
    gex = grupos(S['exatos']); gmd = grupos(S['medios'])
    # T(LM) por baixo: Σ max(corda_inf, 0) sobre todo ℓ <= LM
    T_LM = arb(0)
    for e in S['exatos'] + S['medios']:
        lo = arb(e['corda']).lower()
        if lo > 0: T_LM += lo
    T_LM = arb(T_LM.lower())
    res = {}
    for bb in bs:
        for th in [0.5, 0.75, 1.0]:
            for obs in 'FS':
                ok, xs, ws = sinais[(bb, th, obs)]
                assert ok, (bb, th, obs)
                okX, _ = CR.sinais_cauda(bb, obs); assert okX
                xs = [arb(x) for x in xs]; ws = [arb(w) for w in ws]
                # soma exata
                H = {f: arb(0) for f in ['F_A', 'F_B']}
                for ball, es in gex:
                    _, p1, p2, _ = P.psi_series(ball, th, obs, b=bb)
                    for e in es:
                        wgt = arb(e['corda'])/arb(e['ell'])
                        for f in H:
                            lp, lpp = (arb(s) for s in e['jets'][f])
                            H[f] += wgt*(p2*lp*lp + p1*lpp)
                H = {f: v/(4*A.PI) for f, v in H.items()}
                # faixa média: Σ corda·|ψ'|
                mid = arb(0)
                for ball, es in gmd:
                    _, p1, _, _ = P.psi_series(ball, th, obs, b=bb)
                    cs = arb(0)
                    for e in es: cs += arb(e['corda'])
                    mid += abs(p1)*cs
                mid = arb(mid.upper())
                # Abel em [LM, X]
                i0 = next(i for i, x in enumerate(xs) if x.mid() == LM.mid())
                best = None
                for w in ['0.3', '0.4', '0.5', '0.6', '0.7', '0.8']:
                    tot = -ws[i0]*T_LM
                    for i in range(i0 + 1, len(xs)):
                        dif = (ws[i-1] - ws[i]).upper()
                        if dif > 0: tot += Tbar(xs[i], w)*arb(dif)
                    tot += CR.integral_alem_X(bb, th, obs, w)
                    tot = arb(tot.upper())
                    if best is None or tot < best[0]: best = (tot, w)
                cauda, wbest = best
                rec = {}
                for f in ['F_A', 'F_B']:
                    corr = (mid + cauda)*CC[f]/(4*A.PI)
                    if obs == 'F':
                        lim = arb((H[f] + corr).upper()); certo = bool(lim < 0)
                    else:
                        lim = arb((H[f] - corr).lower()); certo = bool(lim > 0)
                    rec[f] = dict(H_exato=H[f].str(25, radius=True), correcao=corr.str(10, radius=True),
                                  limite=lim.str(25, radius=True), certificado=certo)
                rec.update(faixa_media=mid.str(10, radius=True), cauda=cauda.str(10, radius=True), largura_tubo=wbest,
                           T_LM_inf=T_LM.str(15, radius=True))
                res[f'b={bb}_theta={th}_{obs}'] = rec
                print(bb, th, obs, {f: (rec[f]['limite'], rec[f]['certificado']) for f in ['F_A', 'F_B']}, flush=True)
                json.dump(dict(info=S['info'], enum=S['enum_info'], certificados=res), open(out, 'w'), indent=1)

if __name__ == '__main__':
    sinais = {}
    for f in sys.argv[2].split(','): sinais.update(pickle.load(open(f, 'rb')))
    fechar(sys.argv[1], sinais, [float(x) for x in sys.argv[3].split(',')], sys.argv[4])
