#!/bin/sh
# Certificado completo v1.1. Rodar dentro de src/cert. Tempos medidos num contêiner de 4 núcleos, 16 GB.
set -e
python enum_arb.py 17.98 14.45 enum_D17.98.pkl            # ~10 min, ~8 GB
python soma_par.py enum_D17.98.pkl soma_rig.pkl 4           # ~2 min em 4 processos
for B in 1,5 1.25,4 1.5,3 2 0.85,0.9; do                    # ~5 min cada grupo
  python sinais_rig.py $B sin_$(echo $B | tr , _).pkl
done
python cert_rig.py soma_rig.pkl sin_1_5.pkl 1,5 cert_b1_5.json          # ~2-3 min por b
python cert_rig.py soma_rig.pkl sin_1.25_4.pkl 1.25,4 cert_b125_4.json
python cert_rig.py soma_rig.pkl sin_1.5_3.pkl,sin_2.pkl 1.5,3,2 cert_b15_3_2.json
python cert_rig.py soma_rig.pkl sin_0.85_0.9.pkl 0.85,0.9 cert_b085_09.json
python verificar.py cert_b1_5.json cert_b125_4.json cert_b15_3_2.json
python tabelas.py cert_*.json
