"""Executa soma_rig em P partes (fatia k::P dos candidatos) e junta. Uso: soma_par.py enum.pkl out.pkl P"""
import sys, pickle, json, subprocess, os
enum_pkl, out, P = sys.argv[1], sys.argv[2], int(sys.argv[3])
E = pickle.load(open(enum_pkl, 'rb'))
for k in range(P):
    pickle.dump(dict(par=E['par'], gen=E['gen'], cand=E['cand'][k::P], info=E['info']), open(f'part{k}.pkl', 'wb'))
del E
procs = [subprocess.Popen([sys.executable, 'soma_rig.py', f'part{k}.pkl', f'soma_part{k}.pkl'],
                          stdout=open(f'soma_part{k}.log', 'w'), stderr=subprocess.STDOUT) for k in range(P)]
rc = [p.wait() for p in procs]
assert all(r == 0 for r in rc), rc
R = [pickle.load(open(f'soma_part{k}.pkl', 'rb')) for k in range(P)]
info = {key: sum(r['info'][key] for r in R) for key in R[0]['info'] if key != 'tempo_s'}
info['tempo_s_max'] = max(r['info']['tempo_s'] for r in R)
pickle.dump(dict(exatos=sum((r['exatos'] for r in R), []), medios=sum((r['medios'] for r in R), []),
                 info=info, enum_info=R[0]['enum_info']), open(out, 'wb'))
print(json.dumps(info))
