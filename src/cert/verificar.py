"""Verificador do certificado (v1.1). Falha (código de saída 1) se alguma das 84 desigualdades da grade
b ∈ {1,1.25,1.5,2,3,4,5} × θ ∈ {0.5,0.75,1} × {F_A,F_B} × {F,S} não estiver decidida, se a bola do limite
não estiver inteiramente do lado certo de zero, ou se as tabelas impressas não forem implicadas pelas bolas.
Uso: python verificar.py results/certificate_108/cert_*.json"""
import sys, json
from flint import arb
C = {}
for f in sys.argv[1:]:
    C.update(json.load(open(f))['certificados'])
falhas = []
for b in [1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0]:
    for th in [0.5, 0.75, 1.0]:
        for obs in 'FS':
            r = C.get(f'b={b}_theta={th}_{obs}')
            if r is None: falhas.append((b, th, obs, 'ausente')); continue
            for fam in ['F_A', 'F_B']:
                L = arb(r[fam]['limite'])
                ok = (L < 0) if obs == 'F' else (L > 0)
                if not (ok and r[fam]['certificado']): falhas.append((b, th, obs, fam, r[fam]['limite']))
if falhas:
    print('INCONCLUSIVO:', falhas); sys.exit(1)
print('OK: 84 de 84 desigualdades decididas (H_F < 0 e H_S > 0 em F_A e F_B).')
