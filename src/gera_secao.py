import json, math
C = {}
for f in ['res/Certificado_varredura_b.json', 'res/Certificado_extra.json']:
    try: C.update(json.load(open('results/mass_sweep_105/'+f.split('/')[-1]))['certificados'])
    except FileNotFoundError: pass
cur = json.load(open('results/mass_sweep_105/curva_b_float_D18.json'))
bs = sorted({float(k.split('_')[0][2:]) for k in C})
def fmt(x):
    if x == 0: return '0'
    e = math.floor(math.log10(abs(x)))
    m = x/10**e
    return f'${m:.2f}\\times10^{{{e}}}$'
rows = []
for b in [x for x in bs if x >= 0.5]:
    rF = C[f'b={b}_theta=0.75_F']; rS = C[f'b={b}_theta=0.75_S']
    cells = []
    for fam in ['F_A', 'F_B']:
        cF = rF[fam]; cS = rS[fam]
        cen = cF['H_exato_ate_L1'][0]; cenS = cS['H_exato_ate_L1'][0]
        okF = cF['sinal_certificado'] != 'não fecha'; okS = cS['sinal_certificado'] != 'não fecha'
        cells.append(fmt(cF['H_cota_superior']) if okF else '--')
        cells.append(fmt(cS['H_cota_inferior']) if okS else '--')
    bstr = f'{b:g}'
    rows.append(f'{bstr} & ' + ' & '.join(cells) + r' \\')
tab = r'''\begin{table}[t]
\caption{Certified bounds on the thermal Hessians at $\theta=0.75$ for several effective masses $b$. An entry
``--'' means that the certificate does not close: the bound on the long geodesics is larger than the exact part,
although the floating-point value has the same sign (Fig.~\ref{fig:mass}). For $b\ge1$ all signs are also
certified at $\theta=0.5$ and $\theta=1$; for $b=0.85$ and $0.9$ the certified entries differ slightly between
temperatures (supplementary data).}
\label{tab:mass}
\centering
\begin{tabular}{lrrrr}
\toprule
 & \multicolumn{2}{c}{$F_A$} & \multicolumn{2}{c}{$F_B$}\\
$b$ & $H_F\le$ & $H_S\ge$ & $H_F\le$ & $H_S\ge$\\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\end{table}
'''
def coords(key, th=0.75, sgn=1):
    return ' '.join(f'({r["b"]},{sgn*r[key]:.6e})' for r in cur if r['theta'] == th and r['b'] >= 0.5)
cert = [b for b in bs if all(C[f'b={b}_theta={t}_{o}'][fam]['sinal_certificado'] != 'não fecha' for t in [0.5,0.75,1.0] for o in 'FS' for fam in ['F_A','F_B'])]
def certc(key, sgn):
    o = key[2]; fam = key[4:]
    pts = []
    for b in cert:
        c = C[f'b={b}_theta=0.75_{o}'][fam]
        v = c['H_cota_superior'] if o == 'F' else c['H_cota_inferior']
        pts.append(f'({b},{sgn*v:.6e})')
    return ' '.join(pts)
fig = r'''\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[
  width=0.9\textwidth, height=7cm, ymode=log,
  xlabel={effective mass $b$}, ylabel={$-H_F$ and $H_S$},
  xmin=0.4, xmax=5.1, ymin=1e-7, ymax=3e-2,
  legend style={font=\small, at={(0.5,-0.2)}, anchor=north, legend columns=2},
  grid=major, grid style={gray!25}]
\addplot[blue, thick] coordinates {''' + coords('H_F_F_A', sgn=-1) + r'''};
\addlegendentry{$-H_F$, $F_A$}
\addplot[blue, thick, dashed] coordinates {''' + coords('H_F_F_B', sgn=-1) + r'''};
\addlegendentry{$-H_F$, $F_B$}
\addplot[red, thick] coordinates {''' + coords('H_S_F_A') + r'''};
\addlegendentry{$H_S$, $F_A$}
\addplot[red, thick, dashed] coordinates {''' + coords('H_S_F_B') + r'''};
\addlegendentry{$H_S$, $F_B$}
\addplot[only marks, mark=triangle*, mark size=2.2pt, blue] coordinates {''' + certc('H_F_F_B', -1) + r'''};
\addlegendentry{certified bound, $F_B$}
\addplot[only marks, mark=triangle*, mark size=2.2pt, red, mark options={rotate=180}] coordinates {''' + certc('H_S_F_B', 1) + r'''};
\addlegendentry{certified bound, $F_B$}
\end{axis}
\end{tikzpicture}
\caption{Dependence of the thermal Hessians on the effective mass $b$ at $\theta=0.75$, on a logarithmic scale
(the plotted quantities are positive, i.e.\ $H_F<0$ and $H_S>0$ throughout). Lines: geodesic sum up to
$\ell=14.45$ in floating point. Triangles: certified bounds for the block $F_B$, which has the smaller margins
(Table~\ref{tab:mass}); the true value lies above each triangle.}
\label{fig:mass}
\end{figure}
'''
open('paper/secao_massa_tab.tex', 'w').write(tab)
open('paper/secao_massa_fig.tex', 'w').write(fig)
print(cert)
print(tab)
