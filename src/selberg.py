"""Lado geométrico da fórmula do traço de Selberg para a Hessiana térmica (entrega 101).

Peso espectral (ver entrega_93 weights): Φ_F'(λ) = (1/2π) Σ_n K0(n w/θ), w = sqrt(λ+b²);
Φ_F(λ) = -(θ w/π) Σ_n K1(n w/θ)/n;  Φ_S = -∂_θ Φ_F.
Pela representação K0 = ½∫ e^{-s w² - a²/4s} ds/s e pelo núcleo do calor,
  Σ_k Φ_F(λ_k) = ∫ r tanh(πr) Φ_F(1/4+r²) dr  +  Σ_{classes γ} ℓ0 W_F(ℓ)/(2 sinh(ℓ/2)),
  W_F(ℓ) = -(1/2π) Σ_n (1+m d_n) e^{-m d_n}/d_n³,  d_n = sqrt((n/θ)²+ℓ²),  m = sqrt(b²+1/4).
  W_S(ℓ) = -∂_θ W_F = (1/2π) Σ_n e^{-m d}(m²d²+3md+3) n²/(θ³ d⁵).
Área 4π fixa ao longo da família (Gauss–Bonnet) => termo identidade não varia.
H = (1/4π) d²/dt² Σ_k Φ(λ_k(t)) = (1/4π) Σ_classes d²/dt² [ℓ0 W(kℓ0)/(2 sinh(kℓ0/2))].
"""
import numpy as np
from scipy.special import kv
from scipy.integrate import quad

NMAX = 60

def W(ell, b, theta, obs):
    ell = np.asarray(ell, float)[..., None]; n = np.arange(1, NMAX+1)
    m = np.sqrt(b*b + .25); d = np.sqrt((n/theta)**2 + ell**2)
    if obs == 'F':
        return -(1/(2*np.pi))*np.sum((1+m*d)*np.exp(-m*d)/d**3, axis=-1)
    return (1/(2*np.pi))*np.sum(np.exp(-m*d)*(m*m*d*d+3*m*d+3)*n**2/(theta**3*d**5), axis=-1)

def f_class(l0, k, b, theta, obs):
    return l0*W(k*l0, b, theta, obs)/(2*np.sinh(k*l0/2))

def f_derivs(l0, k, b, theta, obs, h=2e-3):
    """f, f', f'' em ℓ0 por diferenças centrais de 6ª ordem."""
    c = {}
    for j in range(-3, 4): c[j] = f_class(l0 + j*h, k, b, theta, obs)
    f0 = c[0]
    f1 = (-c[-3] + 9*c[-2] - 45*c[-1] + 45*c[1] - 9*c[2] + c[3])/(60*h)
    f2 = (2*c[-3] - 27*c[-2] + 270*c[-1] - 490*c[0] + 270*c[1] - 27*c[2] + 2*c[3])/(180*h*h)
    return f0, f1, f2

def Phi(lam, b, theta, obs):
    lam = np.asarray(lam, float)[..., None]; n = np.arange(1, NMAX+1)
    w = np.sqrt(lam + b*b); z = n*w/theta
    if obs == 'F':
        return -(theta*w[..., 0]/np.pi)*np.sum(kv(1, z)/n, axis=-1)
    # Φ_S = -∂θ Φ_F ; ∂θ[θ w K1(nw/θ)/n] = w K1/n + θ w/n * K1'(z) * (-n w/θ²)
    K1p = -(kv(0, z) + kv(1, z)/z)
    d = w*kv(1, z)/n - (w*w/theta)*K1p
    return (1/np.pi)*np.sum(d, axis=-1)

def identidade(b, theta, obs):
    f = lambda r: r*np.tanh(np.pi*r)*Phi(.25 + r*r, b, theta, obs)
    v, e = quad(f, 0, 80, limit=400, epsabs=1e-14, epsrel=1e-13)
    return 2*v, 2*e

def prepara(npz):
    d = np.load(npz)
    ell = d['ell']; chord = d['chord']
    # agrupar por eixo não orientado para obter ℓ0
    ap, am = d['angp'], d['angm']
    lo = np.minimum(ap, am); hi = np.maximum(ap, am)
    key = np.round(lo*1e7).astype(np.int64)*(1 << 32) + np.round(hi*1e7).astype(np.int64)
    u, inv = np.unique(key, return_inverse=True)
    l0 = np.full(len(u), np.inf); np.minimum.at(l0, inv, ell); l0 = l0[inv]
    k = np.rint(ell/l0).astype(int)
    assert np.allclose(k*l0, ell, rtol=1e-8, atol=1e-8)
    return dict(ell=ell, chord=chord, l0=l0, k=k, tr=d['tr'], D=float(d['D']), L=float(d['L']))

def soma(P, b, theta, obs, Lcut=None):
    ell, chord, l0, k, tr = P['ell'], P['chord'], P['l0'], P['k'], P['tr']
    sel = np.ones(len(ell), bool) if Lcut is None else ell <= Lcut
    wgt = chord/l0
    # derivadas de f por comprimento único (muitas degenerescências)
    key = np.round(l0*1e9).astype(np.int64)*64 + k
    u, idx, inv = np.unique(key, return_index=True, return_inverse=True)
    f0, f1, f2 = [x[inv] for x in f_derivs(l0[idx], k[idx], b, theta, obs)]
    out = dict(valor_t0=float(np.sum((wgt*f0)[sel])))
    for a, fam in enumerate(['F_A', 'F_B']):
        c = tr[:, a, :]/2; c[:, 0] -= 0.5  # jato de cosh ℓ = (tr-1)/2: (v, d, e)
        sh = np.sinh(ell)
        lp = c[:, 1]/sh
        lpp = (2*c[:, 2] - np.cosh(ell)*lp**2)/sh
        l0p, l0pp = lp/k, lpp/k
        d1 = wgt*f1*l0p
        d2 = wgt*(f2*l0p**2 + f1*l0pp)
        out[fam] = dict(primeira=float(np.sum(d1[sel])), H=float(np.sum(d2[sel])/(4*np.pi)),
                        H_parte_quadratica=float(np.sum((wgt*f2*l0p**2)[sel])/(4*np.pi)),
                        H_parte_lpp=float(np.sum((wgt*f1*l0pp)[sel])/(4*np.pi)))
    return out
