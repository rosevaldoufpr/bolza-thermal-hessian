import sys, json, pickle, numpy as np
import cota_cauda as C
from flint import arb
pre = {}
for f in sys.argv[3].split(','): pre.update(pickle.load(open(f, 'rb')))
d = np.load(sys.argv[1]); dados = (d['ell'], d['chord'])
ex = json.load(open(sys.argv[2]))
C.sinais_e_w = lambda th, obs, bb: (lambda r: (r[0], r[1], [arb(s) for s in r[2]]))(pre[(bb, th, obs)])
out = dict(L1=C.L1, LM=C.LM, X=C.X, c=C.CC, certificados={})
for bb in ex['bs']:
    for th in [0.5, 0.75, 1.0]:
        for obs in 'FS':
            rec = C.certificar(bb, th, obs, dados, ex)
            out['certificados'][f'b={bb}_theta={th}_{obs}'] = rec
            print(bb, th, obs, json.dumps(rec), flush=True)
            json.dump(out, open(sys.argv[4], 'w'), indent=1)
