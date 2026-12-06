"""Prova simbólica: soma dos ângulos no centro e no ciclo de vértices = 2π + O(t³) (F_A, F_B)."""
import sympy as sp
t = sp.symbols('t'); r2 = sp.sqrt(2); C = 3+2*r2; S2 = C**2-1; S = sp.sqrt(S2); D = S2*r2/2
fams = {'F_A': ((C, S, C), (C, -S, C), (2*C-1, 0, 2*C)),
        'F_B': ((C, 0, S2/4), (C, 0, S2/4), (2*C-1, D, S2*(1+r2)/2))}
def J(j, s): return j[0] + s*j[1]*t + j[2]*t**2
def ang(opp, a, b):
    # ângulo oposto ao lado 'opp' num triângulo com cosh dos lados a, b, opp
    sa = sp.sqrt(a**2-1); sb = sp.sqrt(b**2-1)
    return sp.acos((a*b - opp)/(sa*sb))
for fam, (C1, C2, H) in fams.items():
    centro = 0; vert = 0
    for k in range(8):
        s = (-1)**k; c1, c2, h = J(C1, s), J(C2, s), J(H, s)
        centro += ang(h, c1, c2)          # ângulo no centro
        vert += ang(c2, c1, h) + ang(c1, c2, h)   # ângulos em V_k e V_{k+1}
    for nome, e in [('centro', centro), ('vértices', vert)]:
        ser = sp.series(e, t, 0, 3).removeO()
        coefs = [sp.nsimplify(sp.simplify(ser.coeff(t, i))) for i in range(3)]
        print(fam, nome, [sp.simplify(c - (2*sp.pi if i == 0 else 0)) for i, c in enumerate(coefs)])
