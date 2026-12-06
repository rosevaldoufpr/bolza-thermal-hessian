"""Rotinas intervalares (python-flint/arb) da entrega 102: geradores em jatos, pesos ψ e derivadas."""
from flint import arb, arb_mat, arb_series, ctx
ctx.prec = 200
R2 = arb(2).sqrt(); C = 3 + 2*R2; S2 = C*C - 1; S = S2.sqrt(); Dg = S2*R2/2
PI = arb.pi()
SIS = 2*(1 + R2).acosh()          # sístole de Bolza
RCIRC = C.acosh()                 # circunraio do octógono

def gram(fam):
    if fam == 'F_A': return (C, S, C), (C, -S, C), (2*C-1, arb(0), 2*C)
    if fam == 'F_B': return (C, arb(0), S2/4), (C, arb(0), S2/4), (2*C-1, Dg, S2*(1+R2)/2)
    raise ValueError

def jm(a, b): return (a[0]*b[0], a[0]*b[1]+a[1]*b[0], a[0]*b[2]+a[1]*b[1]+a[2]*b[0])
def js(a, b): return tuple(x-y for x, y in zip(a, b))
def ja(a, b): return tuple(x+y for x, y in zip(a, b))
def jinv(a): r = 1/a[0]; return (r, -a[1]*r*r, a[1]*a[1]*r*r*r - a[2]*r*r)
def jdiv(a, b): return jm(a, jinv(b))
def jsqrt(a): v = a[0].sqrt(); d = a[1]/(2*v); return (v, d, (a[2]-d*d)/(2*v))
def jf(f0, f1, f2, a): return (f0, f1*a[1], f1*a[2] + f2*a[1]*a[1]/2)
def jacos(a):
    x = a[0]; s = (1-x*x); return jf(x.acos(), -1/s.sqrt(), -x/(s*s.sqrt()), a)
def jcos(a): x = a[0]; return jf(x.cos(), -x.sin(), -x.cos(), a)
def jsin(a): x = a[0]; return jf(x.sin(), x.cos(), -x.sin(), a)
ONE = (arb(1), arb(0), arb(0))

def vertices(fam):
    C1, C2, H = gram(fam); tri = []
    for k in range(8):
        s = (-1)**k; f = lambda j: (j[0], s*j[1], j[2]); tri.append((f(C1), f(C2), f(H)))
    alpha = []
    for C1, C2, H in tri:
        s1 = jsqrt(js(jm(C1, C1), ONE)); s2 = jsqrt(js(jm(C2, C2), ONE))
        alpha.append(jacos(jdiv(js(jm(C1, C2), H), jm(s1, s2))))
    phi = [(arb(0), arb(0), arb(0))]
    for a in alpha: phi.append(ja(phi[-1], a))
    V = []
    for k in range(8):
        ch = tri[k][0]; sh = jsqrt(js(jm(ch, ch), ONE))
        V.append([ch, jm(sh, jcos(phi[k])), jm(sh, jsin(phi[k]))])   # V[k][coord] = jato
    return V, phi[-1]

def jmat(cols):
    """cols: 3 vetores-jato (lista de 3 coords-jato) -> 3 arb_mat (ordens)."""
    return [arb_mat([[cols[j][i][o] for j in range(3)] for i in range(3)]) for o in range(3)]

def mmul(A, B): return [A[0]*B[0], A[0]*B[1]+A[1]*B[0], A[0]*B[2]+A[1]*B[1]+A[2]*B[0]]
def minv(A):
    i0 = A[0].inv(); i1 = -(i0*A[1]*i0); i2 = i0*A[1]*i0*A[1]*i0 - i0*A[2]*i0
    return [i0, i1, i2]

def crossJ(A, B):
    def comp(i, j): return js(jm(A[i], B[j]), jm(A[j], B[i]))
    c = [comp(1, 2), comp(2, 0), comp(0, 1)]
    return [c[0], tuple(-x for x in c[1]), tuple(-x for x in c[2])]

def geradores(fam):
    V, soma = vertices(fam); g = []
    for i in range(8):
        A, B = V[(i+4) % 8], V[(i+5) % 8]; A2, B2 = V[(i+1) % 8], V[i]
        g.append(mmul(jmat([A2, B2, crossJ(A2, B2)]), minv(jmat([A, B, crossJ(A, B)]))))
    return g, V, soma

# ---- peso geodésico ψ(ℓ) = ℓ W(ℓ)/(2 sinh(ℓ/2)) e derivadas ----
class TJ:
    """Jato de Taylor truncado (coeficientes arb); substitui arb_series, que perdia precisão."""
    K = 4
    def __init__(s, c): s.c = list(c) + [arb(0)]*(TJ.K - len(c))
    @staticmethod
    def k(x): return x if isinstance(x, TJ) else TJ([arb(x) if not isinstance(x, arb) else x])
    def __add__(s, o): o = TJ.k(o); return TJ([a+b for a, b in zip(s.c, o.c)])
    __radd__ = __add__
    def __neg__(s): return TJ([-a for a in s.c])
    def __sub__(s, o): return s + (-TJ.k(o))
    def __rsub__(s, o): return TJ.k(o) - s
    def __mul__(s, o):
        o = TJ.k(o); K = TJ.K
        return TJ([sum((s.c[i]*o.c[n-i] for i in range(n+1)), arb(0)) for n in range(K)])
    __rmul__ = __mul__
    def inv(s):
        K = TJ.K; r = [1/s.c[0]]
        for n in range(1, K):
            r.append(-sum((s.c[i]*r[n-i] for i in range(1, n+1)), arb(0))/s.c[0])
        return TJ(r)
    def __truediv__(s, o): return s*TJ.k(o).inv()
    def __rtruediv__(s, o): return TJ.k(o)*s.inv()
    def exp(s):
        K = TJ.K; r = [s.c[0].exp()]
        for n in range(1, K):
            r.append(sum((i*s.c[i]*r[n-i] for i in range(1, n+1)), arb(0))/n)
        return TJ(r)
    def sqrt(s):
        K = TJ.K; r = [s.c[0].sqrt()]
        for n in range(1, K):
            acc = s.c[n] - sum((r[i]*r[n-i] for i in range(1, n)), arb(0))
            r.append(acc/(2*r[0]))
        return TJ(r)

def psi_series(ell, theta, obs, b=1):
    """Devolve (psi, psi', psi'', psi''') em ell (arb; se for bola, enclausura sobre a bola).
    Soma em n até N = max(90, ceil(theta(2 ell + 80))). Para n > N, d_n >= n/theta >= 2 ell + 80,
    e a soma dos termos restantes (e das derivadas até 3a ordem) é menor que e^{-m(ell+70)} vezes
    o termo n=1; entra como bola relativa de raio 1e-30 em cada coeficiente."""
    th = arb(theta); m = (arb(b)**2 + arb(1)/4).sqrt()
    x = TJ([ell, arb(1)])
    N = max(90, int(float(theta)*(2*float(ell.upper()) + 80)) + 1)
    acc = TJ([arb(0)]); first = None
    for n in range(1, N+1):
        a2 = (arb(n)/th)**2
        d = (x*x + a2).sqrt()
        e = (-(m*d)).exp()
        if obs == 'F':
            term = (1 + m*d)*e/(d*d*d)
        else:
            d2 = d*d
            term = e*(m*m*d2 + 3*m*d + 3)*arb(n*n)/(th**3*d2*d2*d)
        if first is None: first = term
        acc = acc + term
    W = acc*(-1/(2*PI)) if obs == 'F' else acc*(1/(2*PI))
    sh = (x*arb(0.5)).exp() - (x*arb(-0.5)).exp()
    ps = x*W/sh; f1 = x*first/sh
    out = []
    for k in range(4):
        r = arb(0, float(abs(f1.c[k]).upper())*1e-30)
        out.append((ps.c[k] + r)*[1, 1, 2, 6][k])
    return tuple(out)
