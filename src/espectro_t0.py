"""Espectro de Bolza em t=0 (Galerkin P2, malha diádica n48, 300 autovalores) para validar a fórmula do traço."""
import sys, json
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import eigsh
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'entrega_97'))
from preparar_j2 import ROOT, assemble
n = int(sys.argv[1]) if len(sys.argv) > 1 else 48
K, M = assemble('F_A', n, 2, 6, 'dyadic')
v = np.sort(eigsh(K[0], k=300, M=M[0], sigma=-0.5, which='LM', tol=1e-12, v0=np.ones(K[0].shape[0]))[0])
(ROOT / f'resultados/entrega_101/Espectro_t0_n{n}.json').write_text(json.dumps(dict(malha_n=n, autovalores=v.tolist()), indent=1))
print(v[:12], v[-3:])
