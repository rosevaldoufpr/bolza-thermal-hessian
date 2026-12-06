"""Entrega 101 · Hessiana térmica total por Selberg, convergência em L, resto estimado, comparação."""
import json, sys
import numpy as np
import selberg as S
from scipy.integrate import quad
R = 'results/selberg_101/'
E100 = 'results/galerkin_100/'
npz = sys.argv[1]
P = S.prepara(npz)
ell, tr, k, chord, l0 = P['ell'], P['tr'], P['k'], P['chord'], P['l0']
Lmax = P['L']
out = dict(arquivo=npz.split('/')[-1], D=P['D'], L=Lmax, elementos_candidatos=int(len(ell)),
           classes_contadas=float(np.sum(chord/l0)))
# constantes empíricas das derivadas dos comprimentos
emp = {}
for a, f in enumerate(['F_A', 'F_B']):
    c = tr[:, a, :]/2; c[:, 0] -= .5; sh = np.sinh(ell); lp = c[:, 1]/sh; lpp = (2*c[:, 2]-np.cosh(ell)*lp**2)/sh
    emp[f] = dict(max_abs_lp_sobre_l=float(np.max(np.abs(lp)/ell)), max_abs_lpp_sobre_l=float(np.max(np.abs(lpp)/ell)),
                  min_lpp_sobre_l=float(np.min(lpp/ell)))
out['constantes_empiricas'] = emp
# contagem de classes primitivas N(x) e constante C em N(x) <= C e^x/x
prim = k == 1
xs = np.arange(6, Lmax+1e-9, 0.25)
Nx = np.array([np.sum((chord/l0)[prim & (ell <= x)]) for x in xs])
Cfit = float(np.max(Nx*xs/np.exp(xs)))
out['contagem'] = dict(x=xs.tolist(), N_primitivas=Nx.tolist(), C_em_N_le_C_ex_sobre_x=Cfit)
a_c = 1.2*max(emp[f]['max_abs_lp_sobre_l'] for f in emp); c_c = 1.2*max(emp[f]['max_abs_lpp_sobre_l'] for f in emp)
out['constantes_usadas_no_resto'] = dict(a=a_c, c=c_c, C=1.2*Cfit)

def resto(b, th, o, L):
    def g(x):
        f0, f1, f2 = S.f_derivs(np.array([x]), np.array([1]), b, th, o)
        return (abs(f2[0])*a_c**2*x*x + abs(f1[0])*c_c*x)
    # dN <= d(C e^x/x) ; integrando por partes com g decrescente: <= g(L) N(L) + ∫ g'..., uso direto ∫ g (C e^x/x)' dx
    v = quad(lambda x: g(x)*1.2*Cfit*np.exp(x)*(1/x - 1/x**2), L, L+60, limit=200)[0]
    return v/(4*np.pi)

gal = json.load(open(E100+'../resultados/Somas_e_cauda.json')) if False else json.load(open(E100+'Somas_e_cauda.json'))
tab = {}
for th in [0.5, 0.75, 1.0]:
    for o in 'FS':
        conv = {}
        for Lc in [6, 8, 10, 11, 12, 13, 14, Lmax]:
            if Lc > Lmax: continue
            r = S.soma(P, 1, th, o, Lc); conv[str(Lc)] = {f: r[f]['H'] for f in ['F_A', 'F_B']}
        r = S.soma(P, 1, th, o)
        res = resto(1, th, o, Lmax)
        tab[f'theta={th}_H_{o}'] = dict(convergencia_em_L=conv,
            **{f: dict(H=r[f]['H'], primeira_derivada=r[f]['primeira'], parte_quadratica=r[f]['H_parte_quadratica'],
                       parte_lpp=r[f]['H_parte_lpp'], resto_estimado=res) for f in ['F_A', 'F_B']})
out['resultados'] = tab
# comparação com Galerkin (θ=3/4) e cauda acima dos aglomerados 1–13
comp = {}
for f in ['F_A', 'F_B']:
    g = gal[f]; d = {}
    for o in 'FS':
        Ht = tab[f'theta=0.75_H_{o}'][f]['H']; rr = tab[f'theta=0.75_H_{o}'][f]['resto_estimado']
        lo, hi = g['aglomerados_1_13']['H_'+o]
        d['H_'+o] = dict(selberg_total=Ht, resto=rr, galerkin_total_n48=g['galerkin_total']['H_'+o],
                         diferenca=Ht-g['galerkin_total']['H_'+o],
                         cauda_acima_c13_selberg_menos_galerkin=Ht-g['aglomerados_1_13']['galerkin']['H_'+o],
                         galerkin_modos_acima_39=g['galerkin_modos_acima_39']['H_'+o],
                         cauda_acima_c13_envoltoria=[Ht-hi-rr, Ht-lo+rr],
                         cota_uniforme_entrega_100=g['cauda_uniforme_acima_40_1']['H_'+o+'_abs_max'])
    comp[f] = d
out['comparacao_theta_0_75'] = comp
json.dump(out, open(R+'Hessiana_Selberg.json', 'w'), indent=1)
for key, v in tab.items():
    print(key, {f: ('%.7f' % v[f]['H'], 'resto %.1e' % v[f]['resto_estimado'], 'd1 %.0e' % v[f]['primeira_derivada']) for f in ['F_A', 'F_B']})
print(json.dumps(comp, indent=1)); print(emp, Cfit)
