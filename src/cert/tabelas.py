"""Gera as tabelas do artigo a partir dos JSON do certificado, com arredondamento dirigido para fora:
H_F <= lim  -> imprime valor >= lim (arredonda para +inf); H_S >= lim -> imprime valor <= lim (para -inf).
Confere cada célula impressa contra a bola Arb (falha se a desigualdade impressa não for implicada)."""
import json, sys, glob
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from flint import arb
C = {}
for f in sys.argv[1:]:
    C.update(json.load(open(f))['certificados'])
def lim(b, th, obs, fam):
    r = C.get(f'b={float(b)}_theta={float(th)}_{obs}')
    if r is None: return None
    return r[fam]
def fmt_dec(ball, obs, places):
    a = arb(ball)
    x = Decimal((a.upper() if obs == "F" else a.lower()).str(40, radius=False))  # extremo conservador
    q = Decimal(1).scaleb(-places)
    y = x.quantize(q, rounding=ROUND_CEILING if obs == 'F' else ROUND_FLOOR)
    assert (arb(str(y)) >= a) if obs == 'F' else (arb(str(y)) <= a)
    return y
def fmt_sci(ball, obs, sig=3):
    a = arb(ball); x = Decimal((a.upper() if obs == "F" else a.lower()).str(40, radius=False))
    e = x.adjusted(); q = Decimal(1).scaleb(e - sig + 1)
    y = x.quantize(q, rounding=ROUND_CEILING if obs == 'F' else ROUND_FLOOR)
    assert (arb(str(y)) >= a) if obs == 'F' else (arb(str(y)) <= a)
    m = y.scaleb(-e)
    return f'${m:.{sig-1}f}\\times10^{{{e}}}$' if e != 0 else f'${m}$'
out = {}
# Tabela 1 (b=1): seis casas
rows = []
for th in [0.5, 0.75, 1.0]:
    for fam in ['F_A', 'F_B']:
        rf = lim(1, th, 'F', fam); rs = lim(1, th, 'S', fam)
        rows.append((th, fam, str(fmt_dec(rf['limite'], 'F', 6)), str(fmt_dec(rs['limite'], 'S', 6))))
out['tab1'] = rows
# Tabela 2 (theta=0.75)
rows = []
for b in [0.85, 0.9, 1, 1.25, 1.5, 2, 3, 4, 5]:
    cells = []
    for fam in ['F_A', 'F_B']:
        for obs in 'FS':
            r = lim(b, 0.75, obs, fam)
            if r is None: cells.append('n/a')
            elif not r['certificado']: cells.append('--')
            else: cells.append(fmt_sci(r['limite'], obs))
    rows.append((b, cells))
out['tab2'] = rows
# marcadores da Fig. 3 (F_B): extremos conservadores
out['fig3'] = {o: [(b, str(fmt_sci(lim(b, 0.75, o, 'F_B')['limite'], o, 6))) for b in [1, 1.25, 1.5, 2, 3, 4, 5]] for o in 'FS'}
n = sum(1 for k, v in C.items() for f in ['F_A', 'F_B'] if v[f]['certificado'])
out['n_certificadas'] = n; out['n_total'] = 2*len(C)
json.dump(out, open('tabelas.json', 'w'), indent=1)
for k in ['tab1', 'tab2']:
    for r in out[k]: print(r)
print(out['fig3']); print(n, 2*len(C))
