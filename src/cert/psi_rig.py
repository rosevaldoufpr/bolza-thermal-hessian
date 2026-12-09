"""Pesos geodésicos ψ_X(ℓ) com resto RIGOROSO para a série em enrolamentos (entrega 108).

ψ_F(ℓ) = -ℓ/(2 senh(ℓ/2)) · (1/2π) Σ_n f_n,  f_n = (1+δd)e^{-δd}/d³
ψ_S(ℓ) = +ℓ/(2 senh(ℓ/2)) · (1/2π) Σ_n k_n,  k_n = n² e^{-δd}(δ²d²+3δd+3)/(θ³d⁵),
d = sqrt(ℓ² + (n/θ)²), δ = sqrt(b²+1/4).

Truncamento em n <= N. Resto R(z) = z/(2 senh(z/2))·(1/2π)·Σ_{n>N} (termo) é holomorfo no disco
|z - c| <= ρ = 1 (c = centro da bola de ℓ, raio r <= 0,13). Cota uniforme M de |R| no disco:
  a = n/θ >= 2(|c|+1) => |z²| <= a²/4 => d² = a²(1+ε), |ε| <= 1/4, logo
  |d| in [0,866a, 1,119a] e Re d >= 0,866a;  |senh(z/2)| >= senh((c-1)/2).
Pela estimativa de Cauchy, o k-ésimo coeficiente de Taylor do resto em qualquer ponto da bola
é <= M/(ρ-r)^k; a derivada k-ésima, <= k!·M/(ρ-r)^k.
"""
from flint import arb, ctx
import arb_comum as A
from arb_comum import TJ, PI
ctx.prec = 200
LO = arb('0.866'); HI = arb('1.119')   # sqrt(3/4) = 0.8660254 > 0.866; sqrt(5/4) = 1.1180 < 1.119

def _tail_sum(N, th, m, obs):
    """Cota superior de Σ_{n>N} sup_disco |termo_n| (arb, exato por construção)."""
    a1 = arb(N + 1)/th
    kap = LO*m
    if obs == 'F':
        p = arb(1)   # termo <= (1+δ·1.119a)/(0.866a)^3 e^{-κa} = g(a); (log g)' <= 1/a - κ  (para a >= 1/δ)
        g = (1 + m*HI*a1)*(-kap*a1).exp()/(LO*a1)**3
        rate = kap - 1/a1
    else:
        # termo <= (a²θ²)/θ³ · (δ²·1.25a² + 3δ·1.119a + 3)/(0.866a)^5 e^{-κa}  (n = aθ)
        g = a1*a1/th*(m*m*arb('1.25')*a1*a1 + 3*m*HI*a1 + 3)*(-kap*a1).exp()/(LO*a1)**5
        rate = kap - 1/a1
    assert rate > 0
    # Σ_{n>N} g(n/θ) <= g(a1) + θ ∫_{a1}^∞ g <= g(a1)(1 + θ/rate)
    return g*(1 + th/rate)

def psi_series(ell, theta, obs, b=1):
    """(ψ, ψ', ψ'', ψ''') em ell (arb; bola => enclausura sobre a bola). Resto rigoroso."""
    th = arb(theta); m = (arb(b)**2 + arb(1)/4).sqrt()
    c = arb(ell.mid()); r = ell.rad()
    assert r <= arb('0.13') and c > 3
    N = int(float(theta)*(2*(float(c.upper()) + 1) + 80)) + 1
    assert arb(N + 1)/th >= 2*(c + 1)
    x = TJ([ell, arb(1)])
    acc = TJ([arb(0)])
    for n in range(1, N+1):
        a2 = (arb(n)/th)**2
        d = (x*x + a2).sqrt()
        e = (-(m*d)).exp()
        if obs == 'F':
            term = (1 + m*d)*e/(d*d*d)
        else:
            d2 = d*d
            term = e*(m*m*d2 + 3*m*d + 3)*arb(n*n)/(th**3*d2*d2*d)
        acc = acc + term
    W = acc*(-1/(2*PI)) if obs == 'F' else acc*(1/(2*PI))
    sh = (x*arb(0.5)).exp() - (x*arb(-0.5)).exp()
    ps = x*W/sh
    M = (c + 1)/(2*((c - 1)/2).sinh())/(2*PI)*_tail_sum(N, th, m, obs)
    rho = 1 - r
    out = []
    for k in range(4):
        fac = [1, 1, 2, 6][k]
        rad = fac*M/rho**k
        out.append(ps.c[k]*fac + arb(0, rad.upper()))
    return tuple(out)
