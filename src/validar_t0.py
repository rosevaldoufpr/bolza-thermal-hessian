"""Validação em t=0: Σ_k Φ(λ_k) (Galerkin n48, 300 autovalores) contra identidade + lado geodésico."""
import json, sys
import numpy as np, selberg as S
R = 'results/selberg_101/'
ev = np.array(json.load(open(R+'Espectro_t0_n48.json'))['autovalores'])
P = S.prepara(sys.argv[1]); out = []
for th in [.5, .75, 1.]:
    for o in 'FS':
        spec = float(S.Phi(ev, 1, th, o).sum()); idt, e = S.identidade(1, th, o); geo = S.soma(P, 1, th, o)['valor_t0']
        out.append(dict(theta=th, obs=o, espectral=spec, identidade=idt, geodesico=geo, diferenca=spec-idt-geo,
                        Phi_no_ultimo_autovalor=float(S.Phi(ev[-1], 1, th, o))))
        print(out[-1])
json.dump(out, open(R+'Validacao_t0.json', 'w'), indent=1)
