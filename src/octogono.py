"""Octógono de Bolza deformado (famílias F_A, F_B) e geradores de Fuchs em jatos de 2ª ordem.

Um jato é um array (...,3) com coeficientes de Taylor (v, d, e): v + d t + e t^2.
As famílias vêm de entrega_93/jatos_formas.py: triângulo k (centro, V_k, V_{k+1})
tem Gram (C1, C2, H) com o termo de 1ª ordem multiplicado por (-1)^k
(o mesmo sgn usado em hessiana_analitica_galerkin.assemble).
"""
import numpy as np

SQ2 = np.sqrt(2.0)
C = 3 + 2*SQ2; S2 = C*C - 1; S = np.sqrt(S2); c = SQ2/2; Dg = S2*c


def gram(family):
    if family == 'F_A':
        return (C, S, C), (C, -S, C), (2*C-1, 0, 2*C)
    if family == 'F_B':
        return (C, 0, S2/4), (C, 0, S2/4), (2*C-1, Dg, S2*(1+SQ2)/2)
    if family == 'zero':
        return (C, 0, 0), (C, 0, 0), (2*C-1, 0, 0)
    raise ValueError(family)

# ---- aritmética de jatos escalares (tuplas de floats) ----
def jm(a, b): return (a[0]*b[0], a[0]*b[1]+a[1]*b[0], a[0]*b[2]+a[1]*b[1]+a[2]*b[0])
def ja(a, b): return tuple(x+y for x, y in zip(a, b))
def js(a, b): return tuple(x-y for x, y in zip(a, b))
def jk(k, a): return tuple(k*x for x in a)
def jinv(a):
    r = 1/a[0]; return (r, -a[1]*r*r, a[1]*a[1]*r**3 - a[2]*r*r)
def jdiv(a, b): return jm(a, jinv(b))
def jsqrt(a):
    v = np.sqrt(a[0]); d = a[1]/(2*v); return (v, d, (a[2]-d*d)/(2*v))
def jf(f, fp, fpp, a):
    """f aplicado a um jato, dados f(v), f'(v), f''(v)."""
    v = a[0]; return (f(v), fp(v)*a[1], fp(v)*a[2] + fpp(v)*a[1]**2/2)
def jacos(a):
    return jf(np.arccos, lambda x: -1/np.sqrt(1-x*x), lambda x: -x/(1-x*x)**1.5, a)
def jacosh(a):
    return jf(np.arccosh, lambda x: 1/np.sqrt(x*x-1), lambda x: -x/(x*x-1)**1.5, a)
def jcos(a): return jf(np.cos, lambda x: -np.sin(x), lambda x: -np.cos(x), a)
def jsin(a): return jf(np.sin, np.cos, lambda x: -np.sin(x), a)


def triangulos(family):
    C1, C2, H = gram(family); out = []
    for k in range(8):
        s = (-1)**k
        f = lambda j: (j[0], s*j[1], j[2])
        out.append((f(C1), f(C2), f(H)))
    return out


def vertices(family):
    tr = triangulos(family)
    for k in range(8):  # coerência das arestas centro-vértice
        assert np.allclose(tr[k][1], tr[(k+1) % 8][0])
    alpha = []
    for C1, C2, H in tr:
        S1 = jsqrt(js(jm(C1, C1), (1, 0, 0))); S2_ = jsqrt(js(jm(C2, C2), (1, 0, 0)))
        cosA = jdiv(js(jm(C1, C2), H), jm(S1, S2_))
        alpha.append(jacos(cosA))
    phi = [(0., 0., 0.)]
    for a in alpha: phi.append(ja(phi[-1], a))
    V = []
    for k in range(8):
        ch = tr[k][0]; sh = jsqrt(js(jm(ch, ch), (1, 0, 0)))
        V.append(np.array([ch, jm(sh, jcos(phi[k])), jm(sh, jsin(phi[k]))]))  # (3 coords, 3 ordens)
    info = dict(soma_angulos_centro=phi[-1])
    # ângulos internos nos vértices do octógono (ciclo único de 8 vértices)
    tot = (0., 0., 0.)
    for k in range(8):
        for (A, B, Cc) in [(V[k], V[(k+1) % 8], None), (V[k], V[(k-1) % 8], None)]:
            pass
    def ang(P, Q, R):  # ângulo em P entre PQ e PR, via Gram em jatos
        g = lambda X, Y: minkj(X, Y)
        a = g(P, Q); b = g(P, R); cc = g(Q, R)
        sa = jsqrt(js(jm(a, a), (1, 0, 0))); sb = jsqrt(js(jm(b, b), (1, 0, 0)))
        return jacos(jdiv(js(jm(a, b), cc), jm(sa, sb)))
    O = np.array([(1., 0, 0), (0., 0, 0), (0., 0, 0)])
    for k in range(8):
        tot = ja(tot, ang(V[k], O, V[(k+1) % 8]))
        tot = ja(tot, ang(V[k], O, V[(k-1) % 8]))
    info['soma_angulos_vertices'] = tot
    return V, info


def minkj(X, Y):
    """<X,Y> = X0Y0 - X1Y1 - X2Y2 para vetores-jato (3,3)."""
    r = jm(tuple(X[0]), tuple(Y[0]))
    r = js(r, jm(tuple(X[1]), tuple(Y[1])))
    return js(r, jm(tuple(X[2]), tuple(Y[2])))

# ---- matrizes-jato: array (3 ordens, 3, 3) ----
def mmul(A, B):
    return np.stack([A[0]@B[0], A[0]@B[1]+A[1]@B[0], A[0]@B[2]+A[1]@B[1]+A[2]@B[0]])
def minv(A):
    i0 = np.linalg.inv(A[0])
    i1 = -i0@A[1]@i0
    i2 = i0@A[1]@i0@A[1]@i0 - i0@A[2]@i0
    return np.stack([i0, i1, i2])
J = np.diag([1., -1., -1.])

def cross_j(A, B):
    """N = J (A x B) em jatos; A,B arrays (3 coords, 3 ordens)."""
    def comp(i, j):
        return js(jm(tuple(A[i]), tuple(B[j])), jm(tuple(A[j]), tuple(B[i])))
    c = np.array([comp(1, 2), comp(2, 0), comp(0, 1)])
    return (J @ c)


def frame(A, B):
    N = cross_j(A, B)
    M = np.stack([A, B, N], axis=1)  # (coords, colunas, ordens)
    return np.transpose(M, (2, 0, 1))  # (ordens, 3, 3)


def geradores(family):
    V, info = vertices(family)
    g = {}
    for i in range(8):
        A, B = V[(i+4) % 8], V[(i+5) % 8]
        A2, B2 = V[(i+1) % 8], V[i]
        g[i] = mmul(frame(A2, B2), minv(frame(A, B)))
    return g, V, info


if __name__ == '__main__':
    for fam in ['F_A', 'F_B']:
        g, V, info = geradores(fam)
        print(fam, 'soma ângulos centro - 2π:', np.array(info['soma_angulos_centro'])-[2*np.pi, 0, 0])
        print(fam, 'soma ângulos vértices - 2π:', np.array(info['soma_angulos_vertices'])-[2*np.pi, 0, 0])
        for i in range(8):
            M = g[i]
            # Lorentz até 2ª ordem: M^T J M = J
            L = mmul(np.transpose(M, (0, 2, 1)), mmul(np.stack([J, 0*J, 0*J]), M))
            assert np.abs(L - np.stack([J, 0*J, 0*J])).max() < 1e-9, np.abs(L-np.stack([J,0*J,0*J])).max()
            assert np.abs(mmul(g[i], g[(i+4) % 8]) - np.stack([np.eye(3), 0*J, 0*J])).max() < 1e-9
        # g_i(o) do outro lado do lado i
        print(fam, 'traços t=0', [round(np.trace(g[i][0]), 6) for i in range(8)])
        print(fam, 'cosh d(o,g o)', [round(g[i][0][0, 0], 6) for i in range(8)], 'esperado cosh(2ρ)=', 2*(1+SQ2)**2-1)
