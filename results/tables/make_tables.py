"""Tables of the paper from results/raw. No number is typed by hand.
usage: python results/tables/make_tables.py     -> tables.tex and tables.md in this folder

ScanNet and TUM RGB-D: quality after the color refinement, frames 0, 5, 10, ... including keyframes.
SplaTAM, memory and speed, ablation: the map of SLAM, before refinement.
ATE on MonoGS: RMSE over keyframes after a rigid alignment without scale. ATE on SplaTAM: RMSE over all frames.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, '..', 'raw')
sys.path.insert(0, os.path.join(HERE, '..', '..', 'scripts'))
from summarize_splatam import align_err  # noqa: E402

SN = ['0000', '0059', '0106', '0169', '0181', '0207']
TU = ['fr1', 'fr2', 'fr3']
SCENE = dict(fr1='fr1_desk', fr2='fr2_xyz', fr3='fr3_office', **{s: f'scene{s}_00' for s in SN})
METHOD = dict(b0='base', lightgs='lightgaussian', pup='pup', ours='capasplat')
RUN = {v: {s: os.path.join(RAW, 'monogs', SCENE[s], m) for s in TU + SN} for v, m in METHOD.items()}


def J(p): return json.load(open(p))
def ate(d):
    e, g = np.loadtxt(d + '/traj_kf.txt'), np.loadtxt(d + '/traj_gt_kf.txt'); m = {round(r[0], 4): r for r in g}
    e = np.array([r for r in e if round(r[0], 4) in m]); g = np.array([m[round(r[0], 4)] for r in e]); ok = np.isfinite(g).all(1) & np.isfinite(e).all(1)
    return float(100 * np.sqrt((align_err(g[ok, 1:4], e[ok, 1:4]) ** 2).mean()))
def cell(v, s):
    a = J(RUN[v][s] + '/psnr/after_opt/final_result.json')
    return dict(ate=ate(RUN[v][s]), psnr=a['mean_psnr_fixed'], ssim=a['mean_ssim_fixed'], lpips=a['mean_lpips_fixed'], N=J(RUN[v][s] + '/extra_metrics.json')['N_final'] / 1e3, n=a['n_frames_fixed'])
ME = ['b0', 'lightgs', 'pup', 'ours']
D = {v: {s: cell(v, s) for s in TU + SN} for v in ME}
for s in TU + SN: assert len({D[v][s]['n'] for v in ME}) == 1, ('frame sets differ', s)
C = {'b0': r'MonoGS~\cite{matsuki2024gaussian}', 'lightgs': r'+ LightGaussian~\cite{fan2024lightgaussian}', 'pup': r'+ PUP 3D-GS~\cite{hanson2025pup}', 'ours': r'\textbf{+ CapaSplat (Ours)}'}
MT = [('ate', r'ATE (cm)$\downarrow$', 2, 1), ('psnr', r'PSNR (dB)$\uparrow$', 2, 0), ('ssim', r'SSIM$\uparrow$', 3, 0), ('lpips', r'LPIPS$\downarrow$', 3, 1), ('N', r'\#G (k)$\downarrow$', 1, 1)]
def rank(x, d, low, second=True):
    """Bold best, underline second, on the printed precision (ties share the mark)."""
    t = [f'{v:.{d}f}' for v in x]; u = sorted(set(map(float, t)), reverse=not low)
    return [r'\textbf{%s}' % q if float(q) == u[0] else r'\underline{%s}' % q if second and len(u) > 2 and float(q) == u[1] else q for q in t]
def quality(S, wide):
    val = {m: {v: [D[v][s][m] for s in S] + [np.mean([D[v][s][m] for s in S])] for v in ME} for m, *_ in MT}
    out = {}
    for m, _, d, low in MT:
        for c in range(len(S) + 1):
            for v, q in zip(ME, rank([val[m][v][c] for v in ME], d, low)): out[m, v, c] = q
    rows = []
    for v in ME:
        name = C[v] if wide else {'b0': 'MonoGS', 'lightgs': r'\shortstack[l]{+ Light-\\ Gaussian}', 'pup': r'\shortstack[l]{+ PUP\\ 3D-GS}', 'ours': r'\textbf{+ Ours}'}[v]
        for i, (m, lab, *_) in enumerate(MT):
            rows.append((r'\multirow{5}{*}{%s}' % name if i == 0 else '') + f' & {lab} & ' + ' & '.join(out[m, v, c] for c in range(len(S) + 1)) + r' \\')
        rows.append(r'\midrule' if v != ME[-1] else r'\bottomrule')
    return '\n'.join(rows), val
O = []
b, VS = quality(SN, True)
O.append(r'''\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{6pt}
\begin{tabular}{@{}ll|rrrrrr|r@{}}
\toprule
Method & Metric & \texttt{0000} & \texttt{0059} & \texttt{0106} & \texttt{0169} & \texttt{0181} & \texttt{0207} & Avg. \\
\midrule
''' + b + r'''
\end{tabular}
\caption{Comparison on ScanNet with MonoGS as the backbone. All pruning methods share the same capacity of 30k Gaussians. ATE is the RMSE over keyframes; \#G is the final number of Gaussians in thousands. Rendering metrics are computed after map refinement on every fifth frame. Best results are in bold and second-best results are underlined.}
\label{tab:scannet}
\end{table*}
''')
b, VT = quality(TU, False)
O.append(r'''\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}ll|rrr|r@{}}
\toprule
Method & Metric & fr1/desk & fr2/xyz & fr3/office & Avg. \\
\midrule
''' + b + r'''
\end{tabular}
\caption{Comparison on TUM RGB-D with MonoGS as the backbone. All pruning methods share the same capacity of 16k Gaussians, which is almost never reached on \texttt{fr2/xyz}. Metrics and marks follow Table~\ref{tab:scannet}.}
\label{tab:tum}
\end{table}
''')
# memory and speed
def eff(v, S):
    q = []
    for s in S:
        d = RUN[v][s]; t = J(d + '/timing.json'); n = J(d + '/extra_metrics.json')['N_final']
        q.append((n / 1e3, n * 68 / 1e6, J(d + '/backend_summary.json')['peak_vram_backend_GB'], 1000 / t['ms_track_mean'], t['total_s'] / 60))
    return [float(np.mean(x)) for x in zip(*q)]
bl = []
E = {}
for title, S in ((r'TUM RGB-D, average of \texttt{fr2/xyz} and \texttt{fr3/office}', ['fr2', 'fr3']), (r'ScanNet \texttt{0000}, the longest sequence (5578 frames)', ['0000'])):
    M3 = ['b0', 'lightgs', 'ours']; x = {v: eff(v, S) for v in M3}; E[title] = x
    cs = [rank([x[v][i] for v in M3], d, low, second=False) for i, (d, low) in enumerate(((1, 1), (2, 1), (2, 1), (2, 0), (1, 1)))]
    bl.append(r'\midrule' + '\n' + r'\multicolumn{6}{@{}l}{\textit{%s}} \\' % title + '\n' + '\n'.join(n + ' & ' + ' & '.join(c[i] for c in cs) + r' \\' for i, n in enumerate(('MonoGS', '+ LightGaussian', r'\textbf{+ Ours}'))))
O.append(r'''\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{@{}l|rrrrr@{}}
\toprule
Method & \#G$\downarrow$ & Map$\downarrow$ & VRAM$\downarrow$ & FPS$\uparrow$ & Time$\downarrow$ \\
 & (k) & (MB) & (GB) & & (min) \\
''' + '\n'.join(bl) + r'''
\bottomrule
\end{tabular}
\caption{Memory and speed. VRAM is the peak memory of the mapping process, which holds the Gaussian map. FPS is the tracking rate, and Time covers the whole SLAM run without map refinement. Each block uses one GPU type with one job at a time: an NVIDIA L4 for TUM RGB-D and an RTX 2000 Ada for ScanNet.}
\label{tab:efficiency}
\end{table}
''')
# ablation
def ab(d): p = J(d + '/psnr/before_opt/final_result.json'); return [J(d + '/extra_metrics.json')['N_final'] / 1e3, ate(d), p['mean_psnr_fixed'], p['mean_ssim_fixed'], p['mean_lpips_fixed']]
AB = [ab(RUN['b0']['fr1'])] + [ab(os.path.join(RAW, 'monogs', 'fr1_desk', n)) for n in ('cap', 'cap_dc', 'cap_dc_v', 'cap_dc_v_a', 'capasplat')]
cs = [[f'{r[0]:.1f}' for r in AB]] + [rank([r[i] for r in AB], d, low, second=False) for i, d, low in ((1, 2, 1), (2, 2, 0), (3, 3, 0), (4, 3, 1))]
ck = r'\checkmark'
rows = [(r'\multicolumn{5}{@{}l|}{MonoGS}' if k == 0 else ' & '.join([ck] * k + [''] * (5 - k))) + ' & ' + ' & '.join(c[k] for c in cs) + r' \\' + ('\n' + r'\midrule' if k == 0 else '') for k in range(6)]
O.append(r'''\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}ccccc|rrrrr@{}}
\toprule
Cap & DC & $V$ & $A$ & $R$ & \#G (k) & ATE$\downarrow$ & PSNR$\uparrow$ & SSIM$\uparrow$ & LPIPS$\downarrow$ \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\caption{Ablation on \texttt{fr1/desk}, measured on the online map before refinement. Each row adds one component. Cap: capacity of 16k Gaussians, enforced by removing the lowest opacities; DC: density control adapted to the sliding window; $V$: removal by value instead of opacity; $A$: archive of past views; $R$: in-place recycling. The last row is the full method. ATE is in cm and PSNR in dB.}
\label{tab:ablation}
\end{table}
''')
# SplaTAM
SPL = ['freiburg1_desk', 'freiburg3_long_office_household', 'scene0059_00', 'scene0207_00']
SP = {k: [os.path.join(RAW, 'splatam', s, m) for s in SPL] for k, m in (('SplaTAM', 'base'), (r'\textbf{+ Ours}', 'capasplat'))}
F = ['num_gaussians_final', 'ate_c2w_rmse_cm', 'psnr', 'ssim', 'lpips']
S5 = {k: [float(np.mean([J(d + '/summary.json')[f] for d in v])) for f in F] for k, v in SP.items()}
for r in S5.values(): r[0] /= 1e3
cs = [rank([r[i] for r in S5.values()], d, low, second=False) for i, (d, low) in enumerate(((0, 1), (2, 1), (2, 0), (3, 0), (3, 1)))]
O.append(r'''\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}l|rrrrr@{}}
\toprule
Method & \#G (k)$\downarrow$ & ATE$\downarrow$ & PSNR$\uparrow$ & MS-SSIM$\uparrow$ & LPIPS$\downarrow$ \\
\midrule
''' + '\n'.join(k + ' & ' + ' & '.join(c[i] for c in cs) + r' \\' for i, k in enumerate(S5)) + r'''
\bottomrule
\end{tabular}
\caption{CapaSplat on SplaTAM, averaged over \texttt{fr1/desk}, \texttt{fr3/office}, \texttt{0059}, and \texttt{0207}. The capacity is 500k Gaussians on TUM RGB-D and 1200k on ScanNet. ATE is the RMSE over all frames in cm, and PSNR is in dB.}
\label{tab:splatam}
\end{table}
''')
open(os.path.join(HERE, 'tables.tex'), 'w').write('\n'.join(O))


def md(head, rows):
    return '\n'.join('| ' + ' | '.join(r) + ' |' for r in [head, ['---'] + ['---:'] * (len(head) - 1)] + rows)


NAME = dict(b0='MonoGS', lightgs='+ LightGaussian', pup='+ PUP 3D-GS', ours='**+ CapaSplat**')
M = []
for title, X, S in (('ScanNet, average of 6 sequences (capacity 30k)', VS, SN), ('TUM RGB-D, average of 3 sequences (capacity 16k)', VT, TU)):
    M += [f'**{title}**', md(['Method', 'ATE (cm) ↓', 'PSNR (dB) ↑', 'SSIM ↑', 'LPIPS ↓', '#G (k) ↓'],
                             [[NAME[v]] + [f'{X[m][v][-1]:.{d}f}' for m, _, d, _ in MT] for v in ME])]
M += ['**SplaTAM, average of fr1/desk, fr3/office, 0059, 0207 (capacity 500k / 1200k)**',
      md(['Method', '#G (k) ↓', 'ATE (cm) ↓', 'PSNR (dB) ↑', 'MS-SSIM ↑', 'LPIPS ↓'],
         [[n] + [f'{x:.{d}f}' for x, d in zip(r, (0, 2, 2, 3, 3))] for n, r in zip(('SplaTAM', '**+ CapaSplat**'), S5.values())])]
for title, x in zip(('TUM RGB-D fr2/xyz and fr3/office (NVIDIA L4)', 'ScanNet 0000, 5578 frames (RTX 2000 Ada)'), E.values()):
    M += [f'**Memory and speed, {title}**', md(['Method', '#G (k) ↓', 'Map (MB) ↓', 'Mapping VRAM (GB) ↓', 'Tracking FPS ↑', 'Time (min) ↓'],
                                              [[NAME[v]] + [f'{a:.{d}f}' for a, d in zip(x[v], (1, 2, 2, 2, 1))] for v in x])]
M += ['**Ablation on fr1/desk (capacity 16k, before refinement)**',
      md(['Configuration', '#G (k) ↓', 'ATE (cm) ↓', 'PSNR (dB) ↑', 'SSIM ↑', 'LPIPS ↓'],
         [[n] + [f'{a:.{d}f}' for a, d in zip(r, (1, 2, 2, 3, 3))] for n, r in zip((
             'MonoGS', 'capacity, lowest opacity first', '+ density control for a sliding window', '+ removal by value',
             '+ archive of past views', '+ in-place recycling (full method)'), AB)])]
open(os.path.join(HERE, 'tables.md'), 'w').write('\n\n'.join(M) + '\n')
print('wrote tables.tex and tables.md')
