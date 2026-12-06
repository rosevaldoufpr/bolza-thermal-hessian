# Thermal Hessian of the Bolza surface: certified computation

Code and data for the paper

> R. de Oliveira, *Is the most symmetric genus-two surface a thermal minimum? A certified answer from the Selberg trace formula* (2026).

A free real scalar field at temperature θ lives on S¹_β × ℝ × X, where X is a closed hyperbolic surface of genus two, held fixed. At the Bolza surface every thermal quantity is stationary by symmetry. This repository computes the second variation (the "shape Hessian") of the thermal free energy and entropy along the two irreducible deformation blocks F_A and F_B. It also certifies the signs H_F < 0 (free energy maximum) and H_S > 0 (entropy minimum) with interval arithmetic.

## Main results reproduced here

| Result | Where in the paper | Script | Output |
|---|---|---|---|
| Geodesic enumeration (16 416 225 tiles, ℓ ≤ 14.45) | Sec. 5 | `src/geodesicas.py` | `geo_D18.npz` (not stored, see below) |
| Complete Hessians, floating point | Table 1 | `src/selberg.py`, `src/resultados.py` | `results/selberg_101/` |
| Bound ℓ'' ≤ c ℓ (c = 8.085, 15.93) | Sec. 6, Appendix | `src/polinomios_metrica.py`, `src/cota_lpp.py` | `results/certificate_102/Cota_lpp.json` |
| Exact sum ℓ ≤ 12.02 in Arb | Theorem 1 | `src/soma_exata.py` | `results/*/Soma_exata_*.json` |
| Tail bound and certificate | Theorems 1–2 | `src/cota_cauda.py`, `src/pre_sinais.py`, `src/fechar.py` | `results/*/Certificado_*.json` |
| Mass sweep (Table 2, Fig. 3) | Sec. 5.1 | `src/gera_secao.py` | `results/mass_sweep_105/` |
| Partial spectral sums (Fig. 2), finite elements | Fig. 2 | data only | `results/galerkin_100/` |

Variable names and comments in the code are in Portuguese.

## Requirements

Python ≥ 3.11 and the packages in `requirements.txt` (NumPy, SciPy, SymPy, mpmath, python-flint ≥ 0.9). `python-flint` provides the Arb interval arithmetic.

```
pip install -r requirements.txt
```

## How to reproduce

Run everything from the repository root.

```
# 1. Enumerate group elements (about 40 min, about 5 GB RAM)
python src/geodesicas.py 18 14.45 geo_D18.npz

# 2. Exact part of the certificate, l <= 12.02, for a list of masses b
python src/soma_exata.py 12.02 1,1.25,1.5,2,3,4,5 Soma.json

# 3. Signs of the weights on [12, 120], then close the certificate
python src/pre_sinais.py 1,1.25,1.5,2,3,4,5 sinais.pkl
python src/fechar.py geo_D18.npz Soma.json sinais.pkl Certificado.json
```

`geo_D18.npz` (195 MB) is not stored here. Its SHA-256 is in `results/mass_sweep_105/geo_D18.sha256`.

## What is and is not interval arithmetic

The exact sum, the signs of the weights, the ℓ'' bound and the tail bound are rigorous. The selection of group elements (double precision with tolerance 1e-12) and the intermediate range 12.02 < ℓ ≤ 14.4 use validated floating point. See the paper, Sec. 6.

## License

Code: MIT (see `LICENSE`). Data in `results/` and the paper sources: CC BY 4.0.

## How to cite

See `CITATION.cff`, or use the Zenodo DOI shown on the badge once the archive is created.

## AI assistance

Parts of the code were written with the assistance of an AI system (Claude, Anthropic), under the author's direction. The author checked and re-ran all computations.
