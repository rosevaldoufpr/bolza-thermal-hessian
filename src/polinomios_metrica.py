"""Forma polinomial exata da métrica puxada e de τ = tr(g0⁻¹G2), δ = det G2/det g0 (entrega 102).

Y = a p0 + u p1 + v p2 (a = 1-u-v), Q = <Y,Y>, X = Y/√Q. Métrica (espacial) do hiperboloide:
  g_ij = [ ∂iQ ∂jQ / 4 - Q <∂iY,∂jY> ] / Q²,  <∂uY,∂uY> = 2-2C1, <∂vY,∂vY> = 2-2C2,
  <∂uY,∂vY> = H - C1 - C2 + 1.
Gram em jatos (triângulo k=0; o coeficiente de t² não depende do sinal (-1)^k):
  F_A: C1 = C + S t + C t², C2 = C - S t + C t², H = 2C-1 + 2C t²
  F_B: C1 = C2 = C + (S²/4) t², H = 2C-1 + D t + S²(1+√2)/2 t²,  C = 3+2√2, S² = C²-1, D = S²√2/2.
Saída: numeradores e denominadores de τ e δ como polinômios em (u, v) com coeficientes em Q(√2),
convertidos em decimais de 40 dígitos (JSON).
"""
import json, sympy as sp
u, v, t = sp.symbols('u v t')
r2 = sp.sqrt(2); C = 3 + 2*r2; S2 = C**2 - 1; S = sp.sqrt(S2); D = S2*r2/2
fams = {'F_A': (C + S*t + C*t**2, C - S*t + C*t**2, 2*C - 1 + 2*C*t**2),
        'F_B': (C + S2/4*t**2, C + S2/4*t**2, 2*C - 1 + D*t + S2*(1 + r2)/2*t**2)}
out = {}
for fam, (C1, C2, H) in fams.items():
    a = 1 - u - v
    Q = a**2 + u**2 + v**2 + 2*a*u*C1 + 2*a*v*C2 + 2*u*v*H
    Qu = sp.diff(Q, u); Qv = sp.diff(Q, v)
    Guu = 2 - 2*C1; Gvv = 2 - 2*C2; Guv = H - C1 - C2 + 1
    M = sp.Matrix([[Qu*Qu/4 - Q*Guu, Qu*Qv/4 - Q*Guv], [Qu*Qv/4 - Q*Guv, Qv*Qv/4 - Q*Gvv]])
    # g = M / Q² ; série em t até ordem 2
    Q0 = Q.subs(t, 0); Q1 = sp.diff(Q, t).subs(t, 0); Q2 = (sp.diff(Q, t, 2)/2).subs(t, 0)
    M0 = M.subs(t, 0); M1 = sp.diff(M, t).subs(t, 0); M2 = (sp.diff(M, t, 2)/2).subs(t, 0)
    # 1/Q² = 1/Q0² (1 - 2 (Q1 t + Q2 t²)/Q0 + 3 Q1² t²/Q0² + ...)
    # g2·Q0⁴ = M2 Q0² - 2 M1 Q1 Q0 + M0 (3 Q1² - 2 Q2 Q0)
    G2n = (M2*Q0**2 - 2*M1*Q1*Q0 + M0*(3*Q1**2 - 2*Q2*Q0))   # G2 = G2n / Q0⁴
    # g0 = M0/Q0²  =>  g0⁻¹ G2 = adj(M0) G2n / (det M0 · Q0²)
    detM0 = sp.expand(M0.det())
    tau_n = sp.expand(G2n[0, 0]*M0[1, 1] + G2n[1, 1]*M0[0, 0] - 2*G2n[0, 1]*M0[0, 1])
    tau_d = sp.expand(detM0*Q0**2)
    del_n = sp.expand(G2n[0, 0]*G2n[1, 1] - G2n[0, 1]**2)
    del_d = sp.expand(detM0*Q0**4)
    trg0_n = sp.expand(M0[0, 0] + M0[1, 1]); trg0_d = sp.expand(Q0**2)
    def P(e):
        p = sp.Poly(sp.expand(e), u, v)
        return [[int(i), int(j), str(sp.N(c, 40))] for (i, j), c in p.terms()]
    out[fam] = dict(tau_n=P(tau_n), tau_d=P(tau_d), del_n=P(del_n), del_d=P(del_d), trg0_n=P(trg0_n), trg0_d=P(trg0_d),
                    Q0=P(Q0))
    # conferência pontual contra jatos_formas (u=0,3; v=0,2)
    pt = {u: sp.Rational(3, 10), v: sp.Rational(1, 5)}
    print(fam, 'tau', sp.N((tau_n/tau_d).subs(pt), 15), 'delta', sp.N((del_n/del_d).subs(pt), 15),
          'graus', sp.Poly(tau_n, u, v).total_degree(), sp.Poly(del_n, u, v).total_degree(), flush=True)
json.dump(out, open('results/certificate_102/Polinomios_metrica.json', 'w'))
