"""Cauda geodésica além de X = 120: sinais de ψ', ψ'' e integral de Abel, ambos analíticos (entrega 108).

Lema (sinais). Para ℓ >= X, cada termo u_n(ℓ) = ℓ h(d_n)/(4π senh(ℓ/2)) (F: h = (1+δd)e^{-δd}/d³;
S: h = n² e^{-δd}(δ²d²+3δd+3)/(θ³d⁵)) é positivo, decrescente e convexo, porque
  (log u)'  <= 1/ℓ - coth(ℓ/2)/2 <= -(1/2 - 1/X)            (q = h'/h < 0)
  |(log u)''| <= 1/ℓ² + csch²(ℓ/2)/4 + C/ℓ² + (δ + E/ℓ)/ℓ  (F: C=6, E=3;  S: C=7+5, E=5)
e (1/2 - 1/X)² > cota acima. Logo ψ_F = -Σu_n tem ψ'>0, ψ''<0 e ψ_S = Σu_n tem ψ'<0, ψ''>0.

Integral. Σ_{ℓ>X} corda·|ψ'(ℓ)| entra em Abel como ∫_X^∞ T̄(x)|ψ''(x)|dx (o termo de fronteira em X
é absorvido pela soma da grade, ver cota_rig.py). Com |ψ''| <= (A1² + B1)|ψ|, A1 = coth(X/2)/2 + δ + E/X,
|ψ(x)| <= x/(2 senh(x/2))·(1/2π)·P(x)·e^{-δx}·G(x),
  G(x) = (θ/2)·sqrt(π(1+√2)x/δ) + 1/(1-e^{-δ/θ})       [Σ_n e^{-δ d_n} <= e^{-δx}G(x)]
  P_F = (δ+1/x)/x²,  P_S = (δ²+3δ/x+3/x²)/(θx),
e T̄(x) <= K e^x, o integrando é <= f(x) = K'·x^{p}·e^{-(δ-1/2)x} com (log f)' <= 1/(2X) - (δ-1/2),
logo ∫_X^∞ <= f(X)/((δ-1/2) - 1/(2X)).
"""
from flint import arb, ctx
import arb_comum as A
ctx.prec = 200
X = arb(120)

def delta(b): return (arb(b)**2 + arb(1)/4).sqrt()

def sinais_cauda(b, obs):
    m = delta(b); l = X
    C, E = (arb(6), arb(3)) if obs == 'F' else (arb(12), arb(5))
    B1 = 1/l**2 + 1/(4*(l/2).sinh()**2) + C/l**2 + (m + E/l)/l
    return bool((arb(1)/2 - 1/X)**2 > B1), B1

def Kbar(w):
    w = arb(w); r0 = A.SIS/2
    Aw = 4*A.PI*w.cosh() + 8*A.SIS*w.sinh() + 2*A.PI*(w.cosh() - 1)
    return Aw*r0.exp()*(w.cosh()**2 + 2*(-X).exp())/(4*w.sinh()*(r0.cosh() - 1))

def integral_alem_X(b, theta, obs, w):
    ok, B1 = sinais_cauda(b, obs); assert ok
    m = delta(b); th = arb(theta); x = X
    E = arb(3) if obs == 'F' else arb(5)
    A1 = (x/2).cosh()/(x/2).sinh()/2 + m + E/x
    G = th/2*(A.PI*(1 + arb(2).sqrt())*x/m).sqrt() + 1/(1 - (-m/th).exp())
    P = (m + 1/x)/x**2 if obs == 'F' else (m*m + 3*m/x + 3/x**2)/(th*x)
    # x/(2 senh(x/2)) <= x e^{-x/2}/(1-e^{-X})
    f = Kbar(w)*(A1**2 + B1)*x*(-x/2).exp()/(1 - (-X).exp())/(2*A.PI)*P*G*(-m*x).exp()*x.exp()
    kap = m - arb(1)/2 - 1/(2*X)
    assert kap > 0
    return f/kap
