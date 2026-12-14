"""results_comparison.xlsx: our results vs published methods (tau, rho, F1) on TVSum, SumMe, MoSu.
Our numbers: text_exp_logs/nested_{tvsum,summe}.log, supervised_reference.log, MoSu official-protocol run 2026-12-01.
Published numbers: copied from the papers (status column says verified = read from the paper's own table text,
unverified = from a page-reader summary only)."""
import sys
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

OUT = sys.argv[1]
F = 'Arial'
H1 = Font(name=F, size=14, bold=True)
HD = Font(name=F, size=10, bold=True, color='FFFFFF')
B = Font(name=F, size=10)
BB = Font(name=F, size=10, bold=True)
NOTE = Font(name=F, size=9, italic=True, color='555555')
HFILL = PatternFill('solid', fgColor='1F3A5F')
OURS = PatternFill('solid', fgColor='E2EFDA')
OURS_SUP = PatternFill('solid', fgColor='FFF2CC')
SEC = PatternFill('solid', fgColor='D9E1F2')
thin = Side(style='thin', color='BFBFBF')
BOX = Border(bottom=thin)

TRIPLE = 'TripleSumm (arXiv 2603.01169, ICLR 2026), Table 3 / Table XIII / Table 2'
VAST = 'VASTSum (arXiv 2605.09507, IJCNN 2026), Table I (TVT) / Table II (5FCV)'
LLMVS = 'LLMVS (arXiv 2504.11199, CVPR 2025), Table 1'
TRIM = 'TRIM (arXiv 2506.20588v2), Table 1 / supp. Table 3'
HIER = 'HierSum (arXiv 2504.18689v2), Table 2'

wb = Workbook()


def sheet(title, heading, notes, cols, widths):
    ws = wb.create_sheet(title)
    ws['A1'] = heading
    ws['A1'].font = H1
    r = 2
    for n in notes:
        ws.cell(r, 1, n).font = NOTE
        r += 1
    r += 1
    for j, c in enumerate(cols, 1):
        x = ws.cell(r, j, c)
        x.font, x.fill = HD, HFILL
        x.alignment = Alignment(wrap_text=True, vertical='center')
    ws.row_dimensions[r].height = 30
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[chr(64 + j)].width = w
    ws.freeze_panes = ws.cell(r + 1, 1)
    return ws, r + 1


def section(ws, r, text, ncol):
    for j in range(1, ncol + 1):
        ws.cell(r, j).fill = SEC
    ws.cell(r, 1, text).font = BB
    return r + 1


def row(ws, r, vals, fill=None, bold=False, fmt=None):
    for j, v in enumerate(vals, 1):
        c = ws.cell(r, j, v)
        c.font = BB if bold else B
        c.border = BOX
        if fill:
            c.fill = fill
        if fmt and j in fmt and v is not None and v != '':
            c.number_format = fmt[j]
    return r + 1


# ------------------------------------------------------------------ TVSum / SumMe
COLS = ['Method', 'Year / venue', 'Labels used', 'Protocol', 'Kendall τ', 'Spearman ρ', 'F1 (%)',
        'Δτ vs ours (main)', 'Source', 'Status / note']
W = [44, 16, 22, 26, 10, 11, 9, 12, 52, 46]
FMT = {5: '0.000', 6: '0.000', 7: '0.00', 8: '+0.000;-0.000;0.000'}


def bench(name, ours_main, ours_rows, sup_rows, tvt, tv, unsup, human):
    ws, r = sheet(name, f'{name}: our method vs published methods (Kendall τ, Spearman ρ, F1)', [
        'Green = our unsupervised method (no labels). Yellow = our own controlled supervised baselines (same splits / evaluator as ours).',
        'TVT = 5 folds with separate train / validation / test (strict; TripleSumm, SummDiff, VASTSum use it). '
        'TV / 5FCV = 5 folds without a separate test set (older protocol; tends to overfit the test fold).',
        'Our evaluator: CTVSUM\'s (5 seeds x 5 splits; scores exp(s-1) and Gaussian-smoothed (σ=1) before per-annotator '
        'τ / ρ). Check whether published methods smooth too before claiming exact parity.',
        'F1: most recent papers report only τ / ρ (blank = not reported). F1 protocols (canonical / augmented, avg / max) '
        'differ between papers, so compare F1 only within a source.',
        'Δτ vs ours = method τ minus our main τ (formula; negative = below us).'], COLS, W)
    ref = None
    r = section(ws, r, 'Ours (unsupervised, no labels)', len(COLS))
    for i, (m, p, t, rho, f1, src, note) in enumerate([ours_main] + ours_rows):
        if i == 0:
            ref = f'$E${r}'
        r = row(ws, r, [m, 'this work', '0 (unsupervised)', p, t, rho, f1, f'=E{r}-{ref}', src, note],
                OURS, bold=(i == 0), fmt=FMT)
    r = section(ws, r, 'Ours: controlled supervised baselines (labels, same splits / evaluator; not published methods)',
                len(COLS))
    for m, lab, t, rho, f1, src, note in sup_rows:
        r = row(ws, r, [m, 'this work', lab, 'ours (5 seeds x 5 splits)', t, rho, f1, f'=E{r}-{ref}', src, note],
                OURS_SUP, fmt=FMT)
    for title, block, prot in [('Published, strict protocol (TVT), supervised unless noted', tvt, 'TVT'),
                               ('Published, older protocol (TV / 5FCV), supervised unless noted', tv, 'TV / 5FCV'),
                               ('Published unsupervised / self-supervised (TRIM\'s table; its own protocol)', unsup,
                                '5FCV x 10 runs (TRIM)')]:
        r = section(ws, r, title, len(COLS))
        for m, yr, lab, t, rho, f1, src, st in block:
            r = row(ws, r, [m, yr, lab, prot, t, rho, f1, f'=IF(ISNUMBER(E{r}),E{r}-{ref},"")', src, st], fmt=FMT)
    r = section(ws, r, 'Reference', len(COLS))
    for m, t, rho, f1, src in human:
        r = row(ws, r, [m, '', '', '', t, rho, f1, f'=IF(ISNUMBER(E{r}),E{r}-{ref},"")', src, ''], fmt=FMT)
    return ws


S = 'supervised = trained on gt labels'
tv_main = ('ours: nested full-grid recipe (main result)', 'ours (5 seeds x 5 splits, nested selection)', 0.1741, 0.2288,
           61.19, 'text_exp_logs/nested_tvsum.log', 'recipe chosen on other splits\' videos only (no test labels)')
tv_ours = [('ours: hybrid + text (pre-specified)', 'ours (5 seeds x 5 splits)', 0.1591, 0.2089, 60.88,
            'text_exp_logs/nested_tvsum.log', ''),
           ('CTVSUM visual (trained, original method)', 'ours (5 seeds x 5 splits)', 0.1516, 0.1991, 60.63,
            'text_exp_logs/nested_tvsum.log', 'baseline we build on')]
tv_sup = [('sup V+T regress (transformer, MSE)', 'all train-split labels', 0.2060, 0.2689, 61.67,
           'text_exp_logs/supervised_reference.log', 'plain supervised model, does not use our score'),
          ('sup V regress', 'all train-split labels', 0.1473, 0.1936, 60.87, 'text_exp_logs/supervised_reference.log', ''),
          ('sup V rank (RankNet)', 'all train-split labels', 0.1581, 0.2077, 61.04, 'text_exp_logs/supervised_reference.log', ''),
          ('sup V regress, k=5 labelled videos', '5 videos', 0.0889, 0.1170, 59.66, 'text_exp_logs/supervised_reference.log', ''),
          ('sup V regress, k=10', '10 videos', 0.1036, 0.1359, 59.76, 'text_exp_logs/supervised_reference.log', ''),
          ('sup V regress, k=20', '20 videos', 0.1349, 0.1773, 60.46, 'text_exp_logs/supervised_reference.log', '')]
FULL = 'full train folds'
tv_tvt = [('TripleSumm (MoSu-pretrained)', 'ICLR 2026', FULL + ' + MoSu', 0.200, 0.262, None, TRIPLE, 'verified'),
          ('TripleSumm', 'ICLR 2026', FULL, 0.198, 0.259, None, TRIPLE, 'verified'),
          ('VASTSum', 'IJCNN 2026', FULL, 0.179, 0.270, None, VAST, 'verified'),
          ('SummDiff', 'ICCV 2025', FULL, 0.173, 0.226, None, VAST, 'verified'),
          ('SSPVS', '2023', FULL, 0.171, 0.226, None, TRIPLE, 'verified'),
          ('CSTA', 'CVPR 2024', FULL, 0.168, 0.221, None, TRIPLE, 'verified (same value in VASTSum)'),
          ('A2Summ', 'CVPR 2023', FULL, 0.157, 0.206, None, TRIPLE, 'verified'),
          ('VASNet', '2018', FULL, 0.153, 0.205, None, TRIPLE, 'verified'),
          ('UMT', 'CVPR 2022', FULL, 0.144, 0.189, None, TRIPLE, 'verified'),
          ('Joint-VA', 'ICCV 2021', FULL, 0.142, 0.188, None, TRIPLE, 'verified'),
          ('PGL-SUM', '2021', FULL, 0.141, 0.186, None, TRIPLE, 'verified')]
tv_tv = [('VASTSum', 'IJCNN 2026', FULL, 0.229, 0.298, None, VAST, 'verified'),
         ('TripleSumm (MoSu-pretrained)', 'ICLR 2026', FULL + ' + MoSu', 0.217, 0.282, None, TRIPLE, 'verified'),
         ('TripleSumm', 'ICLR 2026', FULL, 0.211, 0.275, None, TRIPLE, 'verified'),
         ('LLMVS', 'CVPR 2025', FULL, 0.211, 0.275, None, LLMVS, 'verified (paper excludes F1 on purpose)'),
         ('DMASum', '', FULL, 0.203, 0.267, None, LLMVS, 'verified'),
         ('SummDiff', 'ICCV 2025', FULL, 0.195, 0.255, None, TRIPLE, 'verified'),
         ('CSTA', 'CVPR 2024', FULL, 0.194, 0.255, None, LLMVS, 'verified'),
         ('MSVA', '2021', FULL, 0.190, 0.210, None, LLMVS, 'verified'),
         ('VSS-Net', '', FULL, 0.190, 0.249, None, VAST, 'verified'),
         ('SSPVS', '2023', FULL, 0.181, 0.238, None, LLMVS, 'verified'),
         ('MAAM', '', FULL, 0.179, 0.236, None, VAST, 'verified'),
         ('UMT', 'CVPR 2022', FULL, 0.179, 0.235, None, TRIPLE, 'verified'),
         ('HierSum', '2025/26', 'supervised', 0.172, 0.225, 62.5, HIER, 'verified table; split protocol not stated'),
         ('AAAM', '', FULL, 0.169, 0.223, None, VAST, 'verified'),
         ('Joint-VA', 'ICCV 2021', FULL, 0.166, 0.220, None, TRIPLE, 'verified'),
         ('VASNet', '2018', FULL, 0.160, 0.170, None, LLMVS, 'verified'),
         ('PGL-SUM', '2021', FULL, 0.157, 0.206, None, TRIPLE, 'verified (LLMVS prints 0.206 / 0.157 swapped)'),
         ('A2Summ', 'CVPR 2023', FULL, 0.137, 0.165, 63.4, LLMVS, 'τ/ρ verified; F1 from HierSum Table 2'),
         ('iPTNet', 'ECCV 2022', FULL, 0.134, 0.163, None, LLMVS, 'verified'),
         ('DSNet-AF', '2020', FULL, 0.113, 0.138, None, LLMVS, 'verified'),
         ('CLIP-It', 'NeurIPS 2021', FULL, 0.108, 0.147, 64.2, LLMVS, 'τ/ρ verified; F1 from HierSum Table 2'),
         ('DSNet-AB', '2020', FULL, 0.108, 0.129, None, LLMVS, 'verified'),
         ('LLM zero-shot (Llama-2 scoring)', 'CVPR 2025', '0 (zero-shot)', 0.051, 0.056, None, LLMVS, 'verified; ablation row in LLMVS'),
         ('AC-SUM-GAN (unsupervised)', '2020', '0', 0.031, 0.041, None, TRIPLE, 'verified'),
         ('SUM-GAN (unsupervised)', '2017', '0', 0.024, 0.031, None, TRIPLE, 'verified')]
tv_un = [('TRIM (self-supervised)', '2025/26', '0', 0.181, 0.228, 59.61, TRIM, 'UNVERIFIED (page summary); ResNet-50 features'),
         ('MA (self-supervised)', '', '0', 0.110, 0.144, None, TRIM, 'UNVERIFIED'),
         ('CSNet+GL+RPE', '', '0', 0.070, 0.091, None, TRIM, 'UNVERIFIED'),
         ('GANSUM+GL+RPE', '', '0', 0.064, 0.084, None, TRIM, 'UNVERIFIED'),
         ('CSNet', '', '0', 0.025, 0.034, None, TRIM, 'UNVERIFIED'),
         ('GANSUM (SUM-GAN)', '2017', '0', 0.024, 0.032, 50.8, TRIM, 'UNVERIFIED; F1 from TRIM supp. Table 3'),
         ('DR-DSN', '2018', '0', 0.020, 0.026, 57.6, TRIM, 'UNVERIFIED; F1 from TRIM supp. Table 3'),
         ('GANSUM+AAE', '', '0', -0.047, -0.062, None, TRIM, 'UNVERIFIED')]
tv_h = [('Human (leave-one-out, published)', 0.177, 0.204, None, LLMVS),
        ('Human: single other annotator (our evaluator)', 0.1730, 0.1993, None, 'text_exp_logs/supervised_reference.log'),
        ('Random', 0.0, 0.0, None, LLMVS)]
bench('TVSum', tv_main, tv_ours, tv_sup, tv_tvt, tv_tv, tv_un, tv_h)

sm_main = ('ours: nested full-grid recipe (main result)', 'ours (5 seeds x 5 splits, nested selection)', 0.1067, 0.1304,
           45.51, 'text_exp_logs/nested_summe.log', 'recipe chosen on other splits\' videos only')
sm_ours = [('ours: hybrid + text (pre-specified)', 'ours (5 seeds x 5 splits)', 0.0556, 0.0680, 46.97,
            'text_exp_logs/nested_summe.log', ''),
           ('CTVSUM visual (trained, original method)', 'ours (5 seeds x 5 splits)', 0.0546, 0.0667, 44.32,
            'text_exp_logs/nested_summe.log', '')]
sm_sup = [('sup V+T regress (transformer, MSE)', 'all train-split labels', 0.0332, 0.0406, 44.73, 'text_exp_logs/supervised_reference.log', ''),
          ('sup V regress', 'all train-split labels', 0.0000, 0.0000, 42.85, 'text_exp_logs/supervised_reference.log', ''),
          ('sup V rank (RankNet)', 'all train-split labels', 0.0315, 0.0385, 45.78, 'text_exp_logs/supervised_reference.log', '')]
sm_tvt = [('TripleSumm (MoSu-pretrained)', 'ICLR 2026', FULL + ' + MoSu', 0.172, 0.192, None, TRIPLE, 'verified'),
          ('TripleSumm', 'ICLR 2026', FULL, 0.162, 0.187, None, TRIPLE, 'verified'),
          ('VASTSum', 'IJCNN 2026', FULL, 0.157, 0.161, None, VAST, 'verified'),
          ('UMT', 'CVPR 2022', FULL, 0.148, 0.165, None, TRIPLE, 'verified'),
          ('SSPVS', '2023', FULL, 0.142, 0.157, None, TRIPLE, 'verified'),
          ('CSTA', 'CVPR 2024', FULL, 0.133, 0.148, None, TRIPLE, 'verified; VASTSum prints 0.108 / 0.120'),
          ('SummDiff', 'ICCV 2025', FULL, 0.133, 0.148, None, VAST, 'verified'),
          ('Joint-VA', 'ICCV 2021', FULL, 0.117, 0.129, None, TRIPLE, 'verified'),
          ('PGL-SUM', '2021', FULL, 0.104, 0.116, None, TRIPLE, 'verified'),
          ('VASNet', '2018', FULL, 0.089, 0.099, None, TRIPLE, 'verified'),
          ('A2Summ', 'CVPR 2023', FULL, 0.088, 0.096, None, TRIPLE, 'verified')]
sm_tv = [('TripleSumm (MoSu-pretrained)', 'ICLR 2026', FULL + ' + MoSu', 0.282, 0.314, None, TRIPLE, 'verified'),
         ('TripleSumm', 'ICLR 2026', FULL, 0.265, 0.296, None, TRIPLE, 'verified'),
         ('SummDiff', 'ICCV 2025', FULL, 0.256, 0.285, None, TRIPLE, 'verified'),
         ('LLMVS', 'CVPR 2025', FULL, 0.253, 0.282, None, LLMVS, 'verified'),
         ('VASTSum', 'IJCNN 2026', FULL, 0.253, 0.281, None, VAST, 'verified'),
         ('CSTA', 'CVPR 2024', FULL, 0.246, 0.274, None, LLMVS, 'verified'),
         ('UMT', 'CVPR 2022', FULL, 0.241, 0.268, None, TRIPLE, 'verified'),
         ('Joint-VA', 'ICCV 2021', FULL, 0.230, 0.256, None, TRIPLE, 'verified'),
         ('MSVA', '2021', FULL, 0.200, 0.230, None, LLMVS, 'verified'),
         ('SSPVS', '2023', FULL, 0.192, 0.257, 48.7, LLMVS, 'τ/ρ verified; F1 from TRIM supp. Table 3 (unverified)'),
         ('PGL-SUM', '2021', FULL, 0.192, 0.213, None, TRIPLE, 'verified'),
         ('LLM zero-shot (Llama-2 scoring)', 'CVPR 2025', '0 (zero-shot)', 0.170, 0.189, None, LLMVS, 'verified; ablation row in LLMVS'),
         ('VASNet', '2018', FULL, 0.160, 0.170, None, LLMVS, 'verified'),
         ('A2Summ', 'CVPR 2023', FULL, 0.108, 0.129, None, LLMVS, 'verified'),
         ('AC-SUM-GAN (unsupervised)', '2020', '0', 0.102, 0.088, None, TRIPLE, 'verified'),
         ('iPTNet', 'ECCV 2022', FULL, 0.101, 0.119, None, LLMVS, 'verified'),
         ('DMASum', '', FULL, 0.063, 0.089, None, LLMVS, 'verified'),
         ('DSNet-AB', '2020', FULL, 0.051, 0.059, None, LLMVS, 'verified'),
         ('SUM-GAN (unsupervised)', '2017', '0', 0.049, 0.066, None, TRIPLE, 'verified'),
         ('DSNet-AF', '2020', FULL, 0.037, 0.046, None, LLMVS, 'verified')]
sm_un = [('TRIM (self-supervised)', '2025/26', '0', 0.127, 0.140, 43.67, TRIM, 'UNVERIFIED (page summary); ResNet-50 features'),
         ('MA (self-supervised)', '', '0', 0.046, 0.057, None, TRIM, 'UNVERIFIED'),
         ('DR-DSN', '2018', '0', 0.043, 0.050, 41.1, TRIM, 'UNVERIFIED; F1 from TRIM supp. Table 3'),
         ('GANSUM (SUM-GAN)', '2017', '0', -0.010, -0.012, 38.7, TRIM, 'UNVERIFIED; F1 from TRIM supp. Table 3'),
         ('GANSUM+AAE', '', '0', -0.018, -0.023, None, TRIM, 'UNVERIFIED')]
sm_h = [('Human (published)', 0.205, 0.213, None, LLMVS),
        ('Human: single other annotator (our evaluator)', 0.2214, 0.2214, None, 'text_exp_logs/supervised_reference.log'),
        ('Random', 0.0, 0.0, None, LLMVS)]
bench('SumMe', sm_main, sm_ours, sm_sup, sm_tvt, sm_tv, sm_un, sm_h)

# ------------------------------------------------------------------ MoSu (official protocol)
MC = ['Method', 'Labelled train videos', 'Test set', 'Seed', 'Kendall τ', 'Spearman ρ', 'mAP50', 'mAP15', 'F1 (%)',
      'Δτ vs ours + head (PE)', 'Source', 'Note']
MW = [40, 14, 26, 7, 10, 11, 9, 9, 8, 14, 46, 44]
MF = {5: '0.000', 6: '0.000', 7: '0.00', 8: '0.00', 9: '0.00', 10: '+0.000;-0.000;0.000'}
ws, r = sheet('MoSu', 'MoSu (TripleSumm protocol): our method, TripleSumm at equal labels, published methods', [
    'TripleSumm protocol: official split; τ / ρ of raw per-second predictions vs gt_score; mAP50 / mAP15 on 5-s segments. '
    'F1 is not part of this protocol (blank).',
    'Local runs: 819 official train videos (all we have features for), 100 official val videos, 2105 official test videos '
    '(random subset of 5263). Released TripleSumm on these 2105: τ 0.347 vs paper 0.351, so the subset is representative.',
    'Published rows: TripleSumm paper Table 2, all trained on the full 42,152-video train set and tested on all 5263.',
    'Seed-mean rows are formulas over the seed rows above them.'], MC, MW)
O = 'MoSu official-protocol run, 2026-12-01 (mosu_official.py, out_ext/ours.log)'
T = 'TripleSumm code (their repo) run locally, 2026-12-01'
r = section(ws, r, 'Ours (local run, same 2105 test videos)', len(MC))
ours0 = r
r = row(ws, r, ['ours (unsupervised)', 0, '2105 official test', 0, 0.076, 0.112, 60.12, 27.28, None, '', O, 'no labels'], OURS, fmt=MF)
r = row(ws, r, ['position baseline: earlier is better', 0, '2105 official test', '', 0.094, 0.107, 58.55, 29.27, None, '', O, 'no labels; beats our τ on MoSu'], fmt=MF)
ref_r = r
r = row(ws, r, ['ours + head, PE', 819, '2105 official test', 0, 0.194, 0.278, 66.58, 32.71, None, '', O, 'our score as prior + MSE head'], OURS_SUP, bold=True, fmt=MF)
REF = f'$E${ref_r}'
for m, n, t, rho, a, b, note in [('ours + head, no PE', 819, 0.161, 0.233, 64.16, 30.07, 'no position encoding'),
                                 ('head without prior, PE', 819, 0.192, 0.273, 66.17, 32.40, 'same head, our score removed'),
                                 ('ours + head, PE', 100, 0.110, 0.160, 61.64, 27.27, '100 labelled videos')]:
    r = row(ws, r, [m, n, '2105 official test', 0, t, rho, a, b, None, f'=E{r}-{REF}', O, note], OURS_SUP, fmt=MF)
for c in range(ours0, ref_r):
    ws.cell(c, 10, f'=E{c}-{REF}').number_format = MF[10]
r = section(ws, r, 'TripleSumm trained locally on the same 819 videos (equal labels)', len(MC))
b0 = r
r = row(ws, r, ['TripleSumm', 819, '2105 official test', 0, 0.193, 0.270, 66.36, 34.00, None, f'=E{r}-{REF}', T, 'early stop epoch 55'], fmt=MF)
r = row(ws, r, ['TripleSumm', 819, '2105 official test', 1, 0.198, 0.279, 66.69, 34.43, None, f'=E{r}-{REF}', T, 'early stop epoch 39'], fmt=MF)
b1 = r - 1
r = row(ws, r, ['TripleSumm, mean over seeds', 819, '2105 official test', 'mean', f'=AVERAGE(E{b0}:E{b1})', f'=AVERAGE(F{b0}:F{b1})',
                f'=AVERAGE(G{b0}:G{b1})', f'=AVERAGE(H{b0}:H{b1})', None, f'=E{r}-{REF}', 'formula', 'seed 2 pending'], bold=True, fmt=MF)
p0 = r
r = row(ws, r, ['TripleSumm + our prior (4th stream)', 819, '2105 official test', 0, 0.183, 0.262, 65.34, 30.88, None, f'=E{r}-{REF}', T + ' + prior patch', 'early stop epoch 22'], OURS_SUP, fmt=MF)
r = row(ws, r, ['TripleSumm + our prior (4th stream)', 819, '2105 official test', 1, 0.197, 0.279, 66.37, 32.04, None, f'=E{r}-{REF}', T + ' + prior patch', 'early stop epoch 25'], OURS_SUP, fmt=MF)
p1 = r - 1
r = row(ws, r, ['TripleSumm + our prior, mean over seeds', 819, '2105 official test', 'mean', f'=AVERAGE(E{p0}:E{p1})',
                f'=AVERAGE(F{p0}:F{p1})', f'=AVERAGE(G{p0}:G{p1})', f'=AVERAGE(H{p0}:H{p1})', None, f'=E{r}-{REF}', 'formula',
                'seed 2 pending: extend the AVERAGE ranges when it lands'], OURS_SUP, bold=True, fmt=MF)
r = row(ws, r, ['TripleSumm, released checkpoint', '42,152', '2105 official test', '', 0.347, 0.466, 74.29, 43.86, None, f'=E{r}-{REF}', T, 'reproduces paper within 0.004 τ'], fmt=MF)
r = section(ws, r, 'Published (TripleSumm paper Table 2; full train set, full 5263 test set)', len(MC))
for m, t, rho, a, b, note in [('TripleSumm (ICLR 2026)', 0.351, 0.472, 74.72, 44.42, 'V + T + A'),
                              ('CSTA (CVPR 2024)', 0.291, 0.398, 71.77, 40.65, 'visual'),
                              ('CFSum (2025)', 0.277, 0.374, 70.97, 38.20, 'V + T + A'),
                              ('UMT (CVPR 2022)', 0.239, 0.334, 68.83, 36.73, 'two modalities'),
                              ('Joint-VA (ICCV 2021)', 0.190, 0.272, 65.68, 32.25, 'visual + audio'),
                              ('SSPVS (2023)', 0.190, 0.271, 66.10, 32.65, 'two modalities'),
                              ('A2Summ (CVPR 2023)', 0.181, 0.257, 66.48, 35.70, 'two modalities'),
                              ('VASNet (2018)', 0.151, 0.219, 64.49, 31.05, 'visual'),
                              ('PGL-SUM (2021)', 0.151, 0.218, 64.97, 30.63, 'visual')]:
    r = row(ws, r, [m, '42,152', '5263 official test', '', t, rho, a, b, None, f'=E{r}-{REF}', TRIPLE, note + '; verified'], fmt=MF)
r += 1
r = section(ws, r, 'Earlier MoSu-1000 experiments (our own 5 splits, 670 test videos, our evaluator; has F1; NOT comparable to the rows above)', len(MC))
SR = 'text_exp_logs/supervised_reference.log'
for m, n, f1, t, rho, note, fill in [('ours: hybrid + text (pre-specified)', 0, 53.90, 0.0833, 0.1207, 'unsupervised', OURS),
                                     ('CTVSUM visual (trained)', 0, 51.52, 0.0589, 0.0857, 'unsupervised', OURS),
                                     ('sup V+T regress', 'train split', 56.99, 0.1115, 0.1604, 'supervised reference', OURS_SUP),
                                     ('sup V regress', 'train split', 56.87, 0.0980, 0.1417, 'supervised reference', OURS_SUP),
                                     ('sup V regress, k=100', 100, 56.03, 0.0630, 0.0921, 'supervised reference', OURS_SUP)]:
    r = row(ws, r, [m, n, '670 videos, own splits', '5 seeds', t, rho, None, None, f1, '', SR, note], fill, fmt=MF)

# ------------------------------------------------------------------ Summary + README
ws = wb['Sheet']
ws.title = 'Summary'
ws['A1'] = 'Where our method stands (Kendall τ; higher is better)'
ws['A1'].font = H1
rows = [['Benchmark', 'Ours', 'Labels', 'Best published (same protocol)', 'Its τ', 'Gap (formula)', 'Takeaway'],
        ['TVSum (TVT)', 0.1741, 0, 'TripleSumm (ICLR 2026)', 0.198, None, 'unsupervised; above CSTA 0.168, SSPVS 0.171, SummDiff 0.173'],
        ['TVSum, unsupervised only', 0.1741, 0, 'TRIM (self-supervised; unverified)', 0.181, None, 'about level with the best unsupervised method'],
        ['SumMe (TVT)', 0.1067, 0, 'TripleSumm (ICLR 2026)', 0.162, None, 'below supervised SOTA; above A2Summ 0.088, VASNet 0.089, PGL-SUM 0.104'],
        ['SumMe, unsupervised only', 0.1067, 0, 'TRIM (self-supervised; unverified)', 0.127, None, '0.02 behind'],
        ['MoSu, no labels', 0.076, 0, 'position baseline (no labels)', 0.094, None, 'below the position rule on MoSu'],
        ['MoSu, 819 labels (ours + head)', 0.194, 819, 'TripleSumm on same 819 videos (seed mean)', "=MoSu!E{}".format(b1 + 1), None, 'tied at equal labels'],
        ['MoSu vs published (42k labels)', 0.194, 819, 'TripleSumm paper', 0.351, None, 'ours uses 2% of the labels; beats VASNet / PGL-SUM / A2Summ']]
for i, rw in enumerate(rows, 4):
    for j, v in enumerate(rw, 1):
        c = ws.cell(i, j, v)
        c.font = HD if i == 4 else B
        if i == 4:
            c.fill = HFILL
        c.border = BOX
    if i > 4:
        ws.cell(i, 6, f'=B{i}-E{i}').number_format = '+0.000;-0.000;0.000'
        for col in (2, 5):
            ws.cell(i, col).number_format = '0.000'
for j, w in enumerate([30, 9, 8, 40, 9, 12, 62], 1):
    ws.column_dimensions[chr(64 + j)].width = w
notes = ['Gap = ours minus best published τ (negative = behind).',
         'Each benchmark tab lists every method with τ, ρ, F1 (where reported), labels used, protocol, source and whether the '
         'number was verified in the paper text.',
         'Caveat 1: our TVSum / SumMe evaluator smooths scores (CTVSUM evaluator, Gaussian σ=1) before τ; re-check without '
         'smoothing before claiming exact parity with published numbers.',
         'Caveat 2: our TVSum / SumMe splits are our own 5 random splits x 5 seeds, not the published TVT folds.',
         'Caveat 3: MoSu local rows use 2105 of the 5263 official test videos and 819 train videos.',
         'No video titles are used anywhere.']
for k, n in enumerate(notes, len(rows) + 6):
    ws.cell(k, 1, n).font = NOTE
wb.save(OUT)
print('saved', OUT)
