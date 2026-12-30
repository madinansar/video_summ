"""Build slides&reports/ctvsum_results_all.xlsx (Google-Sheets importable) from the recomputed caches + the logs.

Every number comes from a file: recomputed rows from results_table_{name}.pkl (results_aggregate.py) and the grid
caches (results_grid_rows.py); reference values are PARSED from the log files (regex, no typing) and shown beside
the recomputed value with a match formula. Rows of training runs come straight from their logs.
"""
import os
import re

import numpy as np
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from results_aggregate import aggregate
from results_grid_rows import grid_rows

L = 'text_exp_logs/'
NAMES = ['tvsum', 'summe', 'mosu', 'videoxum']
TITLE = {'tvsum': 'TVSum', 'summe': 'SumMe', 'mosu': 'MoSu', 'videoxum': 'VideoXum'}
NUM = r'([+-]?\d+\.\d+)'


# ---------------------------------------------------------------- log parsing
def section(path, start, stop=r'^(== |===== )'):
    lines = open(path).read().splitlines()
    out, on = [], False
    for ln in lines:
        if re.search(start, ln):
            on = True
            continue
        if on and re.search(stop, ln):
            break
        if on:
            out.append(ln)
    return out


def subsection(lines, start):
    out, on = [], False
    for ln in lines:
        if re.search(start, ln):
            on = True
            out.append(ln)
            continue
        if on and re.match(r'^\s*-- ', ln):
            break
        if on:
            out.append(ln)
    return out


def find(lines, label, pattern=None):
    """First line whose text starts (after spaces) with label followed by spaces; returns (tau, F1 or None, line)."""
    rx = re.compile(r'^\s*' + re.escape(label) + r'\s+' + (pattern or r'(?:tau\s+)?' + NUM))
    for ln in lines:
        m = rx.search(ln)
        if m:
            f1 = re.search(r'F1 (\d+\.\d+)%', ln)
            return float(m.group(1)), (float(f1.group(1)) if f1 else None), ln.strip()
    return None


def ref(name, row):
    """(protocol, tau, F1, log file, line) for a recomputed row, or None."""
    sr = {'tvsum': r'^== tvsum', 'summe': r'^== summe', 'mosu': r'^== mosu', 'videoxum': r'^== videoxum'}[name]
    S = {'CTVSUM visual (trained, paper)': 'CTVSUM visual (trained)',
         'CTVSUM + text (trained, 0.7/0.3)': 'CTVSUM + text (trained, 0.7/0.3)',
         'untrained LD (Pang et al. L*)': 'untrained frame LD (Pang et al.)',
         'hybrid + text (pre-specified)': 'hybrid + text (base)',
         'hybrid + text + 0.2 text shot GC': '+ text shot GC',
         'hybrid + text + 0.2 LLM saliency (no title)': '+ LLM saliency (no title)',
         'hybrid + text + 0.2 text shot GC + 0.2 saliency': '+ text shot GC + LLM saliency',
         'hybrid + text + 0.2 visual shot LD': '+ visual shot LD',
         'untrained LD + 0.2 visual shot LD': 'untrained frame LD + visual shot LD',
         'position: earlier is better': 'baseline: earlier is better',
         'shot length: shorter is better': 'baseline: shorter shot is better'}
    G = {'CTVSUM visual (trained, paper)': 'trained CTVSUM (visual)', 'CTVSUM + text (trained, 0.7/0.3)':
         'trained CTVSUM + text', 'untrained LD (Pang et al. L*)': 'untrained LD alone (paper L*)',
         'hybrid + text (pre-specified)': 'hybrid + text (pre-specified)',
         'nested selection over 260 recipes': 'nested selection (honest)'}
    if name in ('tvsum', 'summe') and row in S:
        r = find(section(L + 'summary_results.log', sr), S[row])
        if r:
            return ('standard', *r[:2], 'summary_results.log', r[2])
    if name in ('tvsum', 'summe', 'mosu') and row in G:
        r = find(section(L + 'adaptive_gc_grid_all.log', sr), G[row])
        if r:
            return ('standard', *r[:2], 'adaptive_gc_grid_all.log', r[2])
    if name == 'mosu':
        M = {'hybrid + text + 0.2 text shot GC': 'base  | + 0.2 text shot GC (PRE-SPECIFIED)',
             'hybrid + text + 0.2 visual shot GC': 'base  | + 0.2 visual shot GC (exploratory)',
             'hybrid + text + 0.2 visual shot LD': 'base  | + 0.2 visual shot LD (exploratory)',
             'shot length: shorter is better': 'alone | short shots'}
        if row in M:
            r = find(open(L + 'mosu_shot_check.log').read().splitlines(), M[row])
            if r:
                return ('standard', *r[:2], 'mosu_shot_check.log', r[2])
    if name == 'videoxum':
        A = {'position: earlier is better': 'position: earlier is better',
             'nested pick: trained LD x raw GC': 'trained LD * raw GC',
             'CTVSUM visual (trained, paper)': 'trained LD * trained GC * UNQ',
             'untrained LD (Pang et al. L*)': 'raw LD', 'untrained LD x GC': 'raw LD * raw GC'}
        X = {'nested pick + 0.2 visual shot GC': 'trained LD x GC (nested pick) | + 0.2 visual shot GC',
             'nested pick + 0.2 visual shot LD': 'trained LD x GC (nested pick) | + 0.2 visual shot LD (expected to hurt)',
             'visual shot GC alone': 'alone | visual shot GC', 'shot length: shorter is better': 'alone | short shots'}
        if row in A:
            r = find(open(L + 'adaptive_gc_videoxum_analysis.log').read().splitlines(), A[row])
            if r:
                return ('standard', *r[:2], 'adaptive_gc_videoxum_analysis.log', r[2])
        if row in X:
            r = find(open(L + 'videoxum_shot_check.log').read().splitlines(), X[row])
            if r:
                return ('standard', *r[:2], 'videoxum_shot_check.log', r[2])
    if row == 'hybrid + text + 0.2 cross-modal rarity (CLIP attention)':
        r = find(section(L + 'adaptive_gc_aligned_fusion_titles.log', rf'^===== {name} \(captions qwen\)'),
                 'hybrid + text  | fixed + 0.2 cross-modal rarity')
        if r:
            return ('standard', *r[:2], 'adaptive_gc_aligned_fusion_titles.log', r[2])
    m = re.match(r'family (V\+T|V) \| (frame\+shot|frame|shot) \| (.*)$', row)
    if m:
        ms, lv, opt = m.groups()
        for ln in section(L + 'level_grid.log', sr):
            mm = re.search(rf'^\s*{re.escape(ms)}\s+{re.escape(lv)}\s+hand-picked {NUM} \[(.*?)\]', ln)
            if mm and mm.group(2) == opt:
                return ('distinct', float(mm.group(1)), None, 'level_grid.log', ln.strip()[:90])
        if lv == 'frame+shot' and 'UNQ' not in opt and ms == ('V' if name == 'videoxum' else 'V+T'):
            sub = subsection(section(L + 'and_attention_check.log', sr), rf'^\s*-- {opt}')
            if sub:
                mm = re.search(r'base tau ' + NUM, sub[0])
                if mm:
                    return ('distinct', float(mm.group(1)), None, 'and_attention_check.log', sub[0].strip())
    m = re.match(r'attn (V\+T|V) (typicality|rarity) (.*)$', row)
    if m:
        _, f, rest = m.groups()
        lab = {'+ 0.2 received attention V global tau 0.2': ('and_attention_check.log', '+ r V global tau 0.2'),
               '+ 0.2 received attention T global tau 0.2': ('and_attention_check.log', '+ r T global tau 0.2'),
               'AND prod (LD_v x LD_t)': ('and_attention_check.log', 'AND prod'),
               'AND min': ('and_attention_check.log', 'AND min'),
               'GC -> R (tau 0.2)': ('attention_replace_check.log', 'GC -> R'),
               'LD -> R (tau 0.05)': ('attention_replace_check.log', 'LD -> R'),
               'both -> R': ('attention_replace_check.log', 'both -> R')}[rest]
        sub = subsection(section(L + lab[0], sr), rf'^\s*-- {f}')
        r = find(sub, lab[1], NUM + r'\s+d ')
        if r:
            return ('distinct', r[0], None, lab[0], r[2])
    if name in ('tvsum', 'summe'):
        E = {'hybrid + text + 0.2 visual shot GC': '+ visual shot GC [GoogLeNet]',
             'family V | shot | typicality': 'alone: visual shot GC [GoogLeNet]'}
        if row in E:
            r = find(section(L + 'shot_gc_encoder_check.log', sr), E[row])
            if r:
                return ('distinct', r[0], None, 'shot_gc_encoder_check.log', r[2])
    return cache_ref(name, row)


def cache_ref(name, row):
    """Rows the logs never printed (only the best option is printed): read the cache the log was printed from."""
    import pickle
    from adaptive_gc_grid import RECIPES
    m = re.match(r'family (V\+T|V) \| (frame\+shot|frame|shot) \| (.*)$', row)
    if m:
        res = pickle.load(open(f'{L}level_grid_{name}.pkl', 'rb'))
        lab = ' | '.join(m.groups())
        x = np.array([res[k][lab] for k in res], dtype=float)
        return ('distinct', float(np.nanmean(x)), None, f'level_grid_{name}.pkl (cache of level_grid.log)',
                f'mean over {np.isfinite(x).sum()} distinct videos of cell "{lab}"')
    G = {'untrained LD x GC': (('raw', 'raw', 0), None),
         'CTVSUM + soft spike flip (visual)': (('trained', 'trained-soft', 1), None),
         'hybrid visual (raw LD x raw GC x trained UNQ)': (('raw', 'raw', 1), None)}
    path = f'{L}adaptive_gc_grid_{name}.pkl'
    if row in G and os.path.exists(path):
        E = pickle.load(open(path, 'rb'))
        i = RECIPES.index(G[row])
        seeds = sorted({sd for sd, _ in E})
        ps = [np.nanmean([v[k][i] for (sd, s), v in E.items() if sd == seed for k in v], axis=0) for seed in seeds]
        m = np.mean(ps, axis=0)
        return ('standard', float(m[1]), float(m[0] * 100), f'adaptive_gc_grid_{name}.pkl (cache of the grid logs)',
                f'recipe {G[row]}')
    return None


# ---------------------------------------------------------------- styles
FONT = 'Arial'
HDR = PatternFill('solid', fgColor='1F3864')
GRP = {'baseline': 'EDEDED', 'positive': 'E2EFDA', 'negative': 'FCE4D6', 'family': 'DDEBF7', 'attention': 'FFF2CC',
       'check': 'FFFFFF', 'log': 'FFFFFF'}
THIN = Border(bottom=Side(style='thin', color='BFBFBF'))


def style_header(ws, row, ncol):
    for c in range(1, ncol + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = Font(name=FONT, bold=True, color='FFFFFF')
        cell.fill = HDR
        cell.alignment = Alignment(wrap_text=True, vertical='center')
    ws.row_dimensions[row].height = 45


def put(ws, r, c, v, fmt=None, bold=False, fill=None, color=None, wrap=False):
    cell = ws.cell(row=r, column=c, value=v)
    cell.font = Font(name=FONT, bold=bold, color=color)
    if fmt:
        cell.number_format = fmt
    if fill:
        cell.fill = PatternFill('solid', fgColor=fill)
    if wrap:
        cell.alignment = Alignment(wrap_text=True, vertical='top')
    return cell


def widths(ws, w):
    for i, x in enumerate(w, 1):
        ws.column_dimensions[get_column_letter(i)].width = x


def nan(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


# ---------------------------------------------------------------- dataset sheets
COLS = ['Group', 'Method / recipe', 'F1 (%)', 'Kendall τ', 'τ std (seeds)', 'Spearman ρ', 'mAP@5 (highlight)',
        'shot AP (top 20%)', 'Δτ vs CTVSUM', 'τ distinct videos', 'p vs CTVSUM (Wilcoxon)', 'better on (share)',
        'log protocol', 'log τ', 'log F1 (%)', 'log matches?', 'log file', 'log line']
ORDER = ['baseline', 'positive', 'negative', 'family', 'attention', 'check']


def dataset_sheet(wb, name):
    ws = wb.create_sheet(TITLE[name])
    out, seeds = aggregate(name)
    grid = grid_rows(name) if name in ('tvsum', 'summe', 'mosu') else {}
    n_distinct = next(iter(out.values()))['n_distinct']
    put(ws, 1, 1, f'{TITLE[name]}: all recomputed recipes ({len(seeds)} seeds x 5 splits; {n_distinct} distinct test '
                  f'videos). No titles. Standard protocol = mean over test videos per split -> mean over splits -> mean '
                  f'over seeds.', bold=True)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=12)
    hr = 3
    for c, h in enumerate(COLS, 1):
        ws.cell(row=hr, column=c, value=h)
    style_header(ws, hr, len(COLS))
    ws.freeze_panes = ws.cell(row=hr + 1, column=3)
    rows = []
    for lb, r in out.items():
        if lb == 'nested selection over 260 recipes' and 'grid: nested selection, no audio (260 recipes)' in grid:
            g = grid['grid: nested selection, no audio (260 recipes)']
            r = dict(r, mean=np.r_[g['mean'][:3], r['mean'][3:]], std=np.r_[g['std'][:3], r['std'][3:]],
                     note='F1/τ/ρ exact from the grid cache; mAP / shot AP from the recompute (τ 0.0001 apart)')
        rows.append((lb, r))
    for lb, g in grid.items():
        if lb == 'grid: nested selection, no audio (260 recipes)':
            continue
        rows.append((lb, {'group': g['group'], 'mean': np.r_[g['mean'], np.nan, np.nan],
                          'std': np.r_[g['std'], np.nan, np.nan], 'distinct': None, 'p_vs_ctvsum': np.nan,
                          'better_vs_ctvsum': np.nan, 'note': 'from the grid cache (F1, τ, ρ only; scores not stored -> no mAP)'}))
    rows.sort(key=lambda x: ORDER.index(x[1]['group']))
    ctv_row = None
    r0 = hr + 1
    for i, (lb, r) in enumerate(rows):
        rr = r0 + i
        if lb == 'CTVSUM visual (trained, paper)':
            ctv_row = rr
    for i, (lb, r) in enumerate(rows):
        rr = r0 + i
        fill = GRP[r['group']]
        m, sd = r['mean'], r['std']
        put(ws, rr, 1, r['group'], fill=fill)
        c = put(ws, rr, 2, lb, fill=fill)
        if r.get('note'):
            c.comment = Comment(r['note'], 'results_table')
        put(ws, rr, 3, nan(m[0] * 100), '0.00')
        put(ws, rr, 4, nan(m[1]), '0.0000', bold=True)
        put(ws, rr, 5, nan(sd[1]), '0.0000')
        put(ws, rr, 6, nan(m[2]), '0.0000')
        put(ws, rr, 7, nan(m[3]) if len(m) > 3 else None, '0.000')
        put(ws, rr, 8, nan(m[4]) if len(m) > 4 else None, '0.000')
        put(ws, rr, 9, f'=IF(D{rr}="","",D{rr}-$D${ctv_row})', '+0.0000;-0.0000;0.0000')
        dist = r.get('distinct')
        put(ws, rr, 10, nan(dist[1]) if dist is not None else None, '0.0000')
        put(ws, rr, 11, nan(r.get('p_vs_ctvsum')), '0.0E+00')
        put(ws, rr, 12, nan(r.get('better_vs_ctvsum')), '0%')
        rf = ref(name, lb)
        if rf is None and lb.startswith('grid check: '):
            core = {'grid check: trained CTVSUM (visual)': 'CTVSUM visual (trained, paper)',
                    'grid check: hybrid + text': 'hybrid + text (pre-specified)'}[lb]
            rf = ref(name, core)
        if rf is None and lb.startswith('grid: nested selection, with audio'):
            for path, lab in (('adaptive_gc_grid_audio_all.log', 'nested, with audio (1040)'),):
                x = find(section(L + path, rf'^== {name}'), lab)
                if x:
                    rf = ('standard', x[0], x[1], path, x[2])
        if rf is None and lb.startswith('grid: ') and name in ('tvsum', 'summe', 'mosu'):
            lab = {'grid: trained CTVSUM + audio LD': 'trained CTVSUM + audio LD',
                   'grid: trained CTVSUM + audio GC': 'trained CTVSUM + audio GC',
                   'grid: hybrid + text + audio LD': 'hybrid + text + audio LD',
                   'grid: hybrid + text + audio GC': 'hybrid + text + audio GC',
                   'grid: untrained LD + audio LD*GC': 'untrained visual LD + audio LD*GC'}.get(lb)
            if lab:
                path = 'adaptive_gc_audio_fusion_mosu.log' if name == 'mosu' else 'adaptive_gc_audio_fusion_tvsum_summe.log'
                x = find(section(L + path, rf'^== {name}'), lab)
                if x:
                    rf = ('standard (weights may differ)', x[0], x[1], path, x[2])
        if rf:
            proto, t, f1, path, line = rf
            put(ws, rr, 13, proto)
            put(ws, rr, 14, t, '0.0000')
            put(ws, rr, 15, f1, '0.00')
            col = 'D' if proto.startswith('standard') else 'J'
            put(ws, rr, 16, f'=IF(ABS({col}{rr}-N{rr})<=0.00055,"yes",IF(ABS({col}{rr}-N{rr})<=0.002,"≈","NO"))')
            put(ws, rr, 17, path)
            put(ws, rr, 18, line)
        else:
            put(ws, rr, 16, 'no log line')
        for cc in range(1, len(COLS) + 1):
            ws.cell(row=rr, column=cc).border = THIN
    last = r0 + len(rows) - 1
    put(ws, last + 2, 1, 'Notes', bold=True)
    notes = [
        'Δτ vs CTVSUM is a formula against the row "CTVSUM visual (trained, paper)".',
        'log matches?: |recomputed − log| ≤ 0.00055 → yes, ≤ 0.002 → ≈, else NO. Compared with column D (standard) or '
        'J (distinct) according to the log protocol. "weights may differ": adaptive_gc_audio_fusion uses other audio '
        'weights than the grid (grid: 0.8/0.2 visual/audio, 0.6/0.2/0.2 with text).',
        'p vs CTVSUM: two-sided Wilcoxon on per-video τ of the distinct test videos (each video once).',
        'mAP@5 and shot AP: see README. Grid rows have no mAP because the grid caches store only F1/τ/ρ.',
        'Known small differences: MoSu rows with text have identical τ but F1 0.1-0.16 points below the grid log '
        '(the final [0, 1] rescale changes knapsack tie-breaking); VideoXum "≈" rows: level_grid dropped 57 videos with '
        'an undefined τ in any cell (3943 vs 4000 videos).',
        'Colours: grey baseline, green positive, orange negative / failed, blue untrained families (level_grid), '
        'yellow attention / AND checks (this session).',
    ]
    for j, t in enumerate(notes):
        put(ws, last + 3 + j, 1, t)
    widths(ws, [10, 52, 8, 9, 9, 9, 10, 9, 10, 10, 11, 9, 13, 9, 9, 10, 32, 60])
    return ws


# ---------------------------------------------------------------- worked-results summary
# (short name, status, {dataset: label in the dataset sheet} or one label for all, comment)
REF_LB = 'CTVSUM visual (trained, paper)'
WORKED = [
    ('Reference', [
        ('CTVSUM (trained, visual)', 'reference', REF_LB, 'paper model, our 5-seed rerun'),
    ]),
    ('Pre-specified (decided before seeing test results)', [
        ('Hybrid + text', 'pre-specified', 'hybrid + text (pre-specified)',
         'raw LD x raw GC x trained UNQ, visual 0.7 + text 0.3'),
        ('Hybrid (visual only)', 'pre-specified', 'hybrid visual (raw LD x raw GC x trained UNQ)', ''),
        ('CTVSUM + text, late fusion', 'pre-specified', 'CTVSUM + text (trained, 0.7/0.3)',
         'separately trained CTVSUM per modality, scores fused'),
        ('VideoXum: nested pick + visual shot GC', 'pre-specified (confirmation run)',
         {'videoxum': 'nested pick + 0.2 visual shot GC'}, 'shot GC was fixed from TVSum / MoSu before running VideoXum'),
    ]),
    ('Nested selection (recipe picked on validation videos only)', [
        ('Nested selection, 260 recipes', 'nested (no test peeking)',
         {'tvsum': 'nested selection over 260 recipes', 'summe': 'nested selection over 260 recipes',
          'mosu': 'nested selection over 260 recipes', 'videoxum': 'nested pick: trained LD x raw GC'},
         'VideoXum: the nested pick is trained LD x raw GC'),
        ('Nested selection incl. audio, 1040 recipes', 'nested (no test peeking)',
         {d: 'grid: nested selection, with audio (1040 recipes)' for d in ('tvsum', 'summe', 'mosu')},
         'grid cache: F1 / τ / ρ only'),
    ]),
    ('Exploratory (best of several, chosen on test videos)', [
        ('+ text shot GC + LLM saliency (no title)', 'exploratory',
         'hybrid + text + 0.2 text shot GC + 0.2 saliency', 'best TVSum row'),
        ('+ text shot GC', 'exploratory', 'hybrid + text + 0.2 text shot GC',
         'MoSu: pre-specified replication FAILED (below hybrid + text)'),
        ('+ LLM saliency (no title)', 'exploratory', 'hybrid + text + 0.2 LLM saliency (no title)', ''),
        ('+ visual shot GC', 'exploratory', 'hybrid + text + 0.2 visual shot GC', 'MoSu best hand-built row'),
        ('+ visual shot LD', 'exploratory', 'hybrid + text + 0.2 visual shot LD', 'SumMe (rarity data)'),
        ('Untrained LD + visual shot LD (rarity, frame+shot)', 'exploratory', 'untrained LD + 0.2 visual shot LD',
         'training-free; best SumMe row'),
        ('Untrained typicality, frame+shot (LD x GC + shot GC)', 'exploratory', 'family V | frame+shot | typicality',
         'training-free'),
        ('VideoXum: visual shot GC alone', 'exploratory', {'videoxum': 'visual shot GC alone'}, 'training-free'),
        ('+ received attention, text (global τ 0.2)', 'exploratory (τ chosen after results)',
         {'tvsum': 'attn V+T typicality + 0.2 received attention T global tau 0.2',
          'summe': 'attn V+T rarity + 0.2 received attention T global tau 0.2',
          'mosu': 'attn V+T typicality + 0.2 received attention T global tau 0.2'},
         'added to the untrained frame+shot family (typicality; SumMe rarity); gain over its own base below'),
        ('+ received attention, visual (global τ 0.2)', 'exploratory (τ chosen after results)',
         {'tvsum': 'attn V+T typicality + 0.2 received attention V global tau 0.2',
          'summe': 'attn V+T rarity + 0.2 received attention V global tau 0.2',
          'mosu': 'attn V+T typicality + 0.2 received attention V global tau 0.2',
          'videoxum': 'attn V typicality + 0.2 received attention V global tau 0.2'}, 'see gain block below'),
        ('+ audio LD (trained CTVSUM)', 'exploratory', {'summe': 'grid: trained CTVSUM + audio LD'}, 'grid cache'),
        ('+ audio GC (trained CTVSUM)', 'exploratory', {'mosu': 'grid: trained CTVSUM + audio GC'}, 'grid cache'),
    ]),
    ('Context: trivial baseline (read before claiming a win)', [
        ('Position: earlier is better', 'baseline', 'position: earlier is better',
         'beats every content method on VideoXum and most on MoSu (gtscore position bias)'),
    ]),
]
ATT_BASE = {'tvsum': 'family V+T | frame+shot | typicality', 'summe': 'family V+T | frame+shot | rarity',
            'mosu': 'family V+T | frame+shot | typicality', 'videoxum': 'family V | frame+shot | typicality'}


def worked_sheet(wb, present):
    known = {ds: {c.value for c in wb[TITLE[ds]]['B']} for ds in present}
    ws = wb.create_sheet('Best results', 1)
    put(ws, 1, 1, 'Best results per dataset (Kendall τ, no titles). Top: the best row overall and the best honest row '
                  '(pre-specified or nested). Below: every method that beat CTVSUM somewhere. All numbers are lookups '
                  'into the dataset tabs; blank = not run / not applicable.', bold=True)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=12)
    put(ws, 2, 1, 'Δτ cell colour: dark green = better than CTVSUM with Wilcoxon p < 0.05 (distinct videos); '
                  'light green = better, not significant; red = worse.')
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=12)
    sub = ['τ', 'Δτ vs CTVSUM', 'p', 'F1 (%)', 'mAP@5']
    src = {'τ': 'D', 'p': 'K', 'F1 (%)': 'C', 'mAP@5': 'G'}
    fmts = {'τ': '0.0000', 'Δτ vs CTVSUM': '+0.0000;-0.0000;0.0000', 'p': '0.0E+00', 'F1 (%)': '0.00',
            'mAP@5': '0.000'}
    h1, h2 = 12, 13
    for c, h in enumerate(['Result', 'Status', 'Note'], 1):
        ws.cell(row=h1, column=c, value=h)
        ws.merge_cells(start_row=h1, start_column=c, end_row=h2, end_column=c)
    col0 = {}
    for j, ds in enumerate(present):
        c0 = 4 + j * len(sub)
        col0[ds] = c0
        ws.cell(row=h1, column=c0, value=TITLE[ds])
        ws.merge_cells(start_row=h1, start_column=c0, end_row=h1, end_column=c0 + len(sub) - 1)
        for k, s in enumerate(sub):
            ws.cell(row=h2, column=c0 + k, value=s)
    ncol = 3 + len(present) * len(sub)
    style_header(ws, h1, ncol)
    style_header(ws, h2, ncol)
    ws.row_dimensions[h2].height = 30
    ws.freeze_panes = ws.cell(row=h2 + 1, column=4)

    def look(ds, col, label):
        sh = TITLE[ds]
        lb = label.replace('"', '""')
        x = f'INDEX({sh}!${col}:${col},MATCH("{lb}",{sh}!$B:$B,0))'
        return f'=IFERROR(IF({x}="","",{x}),"")'

    from openpyxl.formatting.rule import FormulaRule
    r = h2 + 1
    ref_row = r + 1  # reference row comes first, after its group label
    cand, honest = [], []
    for grp, items in WORKED:
        put(ws, r, 1, grp, bold=True, fill='DDEBF7')
        for c in range(2, ncol + 1):
            ws.cell(row=r, column=c).fill = PatternFill('solid', fgColor='DDEBF7')
        r += 1
        for short, status, labels, note in items:
            put(ws, r, 1, short, bold=status == 'reference')
            put(ws, r, 2, status)
            put(ws, r, 3, note, wrap=False)
            if status not in ('reference', 'baseline'):
                cand.append(r)
                if status.startswith(('pre-specified', 'nested')):
                    honest.append(r)
            for ds in present:
                lb = labels if isinstance(labels, str) else labels.get(ds)
                c0 = col0[ds]
                if lb is None or lb not in known[ds]:
                    continue
                for k, s in enumerate(sub):
                    cell = ws.cell(row=r, column=c0 + k)
                    if s == 'Δτ vs CTVSUM':
                        t, rt = get_column_letter(c0) + str(r), get_column_letter(c0) + str(ref_row)
                        v = f'=IF(ISNUMBER({t}),{t}-{rt},"")'
                    else:
                        v = look(ds, src[s], lb)
                    put(ws, r, c0 + k, v, fmts[s], bold=s == 'τ')
            for c in range(1, ncol + 1):
                ws.cell(row=r, column=c).border = THIN
            r += 1
    last = r - 1
    # headline block (rows 4..): per dataset, best overall and best honest row of the table below
    hh = 4
    heads = ['Dataset', 'CTVSUM τ', 'Best τ (any)', 'Method', 'Status', 'Δτ', 'p', 'F1 (%)',
             'Best honest τ (pre-specified / nested)', 'Method', 'Δτ', 'p']
    for c, h in enumerate(heads, 1):
        ws.cell(row=hh, column=c, value=h)
    style_header(ws, hh, len(heads))
    first = h2 + 1
    for j, ds in enumerate(present):
        rr = hh + 1 + j
        c0 = col0[ds]
        T, P, F = (get_column_letter(c0 + k) for k in (0, 2, 3))

        def best(rows, col_out):
            mx = 'MAX(' + ','.join(f'{T}{x}' for x in rows) + ')'
            m = f'MATCH({mx},{T}{first}:{T}{last},0)'
            return mx, (lambda c: f'=IFERROR(INDEX({c}{first}:{c}{last},{m}),"")')
        put(ws, rr, 1, TITLE[ds], bold=True)
        put(ws, rr, 2, f'={T}{ref_row}', '0.0000')
        mx, at = best(cand, None)
        put(ws, rr, 3, f'=IFERROR(1*{mx},"")', '0.0000', bold=True)
        put(ws, rr, 4, at('A'))
        put(ws, rr, 5, at('B'))
        put(ws, rr, 6, f'=IF(ISNUMBER(C{rr}),C{rr}-B{rr},"")', '+0.0000;-0.0000;0.0000')
        put(ws, rr, 7, at(P), '0.0E+00')
        put(ws, rr, 8, at(F), '0.00')
        mx, at = best(honest, None)
        put(ws, rr, 9, f'=IFERROR(1*{mx},"")', '0.0000', bold=True)
        put(ws, rr, 10, at('A'))
        put(ws, rr, 11, f'=IF(ISNUMBER(I{rr}),I{rr}-B{rr},"")', '+0.0000;-0.0000;0.0000')
        put(ws, rr, 12, at(P), '0.0E+00')
    put(ws, hh + 1 + len(present), 1, 'Best "any" includes exploratory rows chosen on test videos (optimistic). The '
        'position baseline is excluded from both columns (VideoXum: position τ beats every content method).')
    ws.merge_cells(start_row=hh + 1 + len(present), start_column=1, end_row=hh + 1 + len(present), end_column=12)
    for ds in present:
        c0 = col0[ds]
        d, p = get_column_letter(c0 + 1), get_column_letter(c0 + 2)
        rng = f'{d}{h2 + 1}:{d}{last}'
        top = f'{d}{h2 + 1}'
        ptop = f'{p}{h2 + 1}'
        ws.conditional_formatting.add(rng, FormulaRule(
            formula=[f'AND(ISNUMBER({top}),{top}>0,ISNUMBER({ptop}),{ptop}<0.05)'],
            fill=PatternFill('solid', fgColor='A9D08E'), stopIfTrue=True))
        ws.conditional_formatting.add(rng, FormulaRule(
            formula=[f'AND(ISNUMBER({top}),{top}>0)'], fill=PatternFill('solid', fgColor='E2EFDA'), stopIfTrue=True))
        ws.conditional_formatting.add(rng, FormulaRule(
            formula=[f'AND(ISNUMBER({top}),{top}<0)'], fill=PatternFill('solid', fgColor='FCE4D6'), stopIfTrue=True))

    # gain of received attention over its own base (the family it was added to)
    r = last + 2
    put(ws, r, 1, 'Received attention: gain over its own base (untrained frame+shot family it was added to)', bold=True)
    r += 1
    for c, h in enumerate(['Term added', 'Base row', ''] + [TITLE[d] + ' Δτ' for d in present], 1):
        ws.cell(row=r, column=c, value=h)
    style_header(ws, r, 3 + len(present))
    ws.row_dimensions[r].height = 30
    r += 1
    att = [x for g, it in WORKED for x in it if x[0].startswith('+ received attention')]
    for short, _, labels, _ in att:
        put(ws, r, 1, short)
        put(ws, r, 2, 'family … | frame+shot | typicality (SumMe: rarity)')
        for j, ds in enumerate(present):
            lb = labels.get(ds)
            if lb and lb in known[ds]:
                a, b = look(ds, 'D', lb)[1:], look(ds, 'D', ATT_BASE[ds])[1:]
                put(ws, r, 4 + j, f'=IFERROR(({a})-({b}),"")', '+0.0000;-0.0000;0.0000')
        r += 1

    r += 1
    for t in [
        'Status: "pre-specified" = recipe fixed before seeing any test result; "nested" = chosen on validation videos '
        'inside each split; "exploratory" = best of several variants looked at on the same test videos, so its gain is '
        'optimistic and needs a pre-specified replication (the MoSu text-shot-GC replication failed).',
        'p: two-sided Wilcoxon on per-video τ of distinct held-out videos vs CTVSUM; empty for grid-cache rows '
        '(no per-video scores stored). mAP@5 as defined in README (0-1 scale).',
        'Main honest claims: hybrid + text beats CTVSUM on TVSum, SumMe and MoSu (significant on MoSu only); nested '
        'selection beats it on all four datasets (significant on SumMe, MoSu, VideoXum); training-free shot terms give '
        'the largest gains but were found exploratorily, except VideoXum shot GC, which was confirmed pre-specified.',
        'Not in this tab (did not work): cross-attention input layer, AND of LD, attention replacing LD / GC, windowed '
        'attention, spike gates, learned fusion; see the dataset tabs (orange rows) and Training runs.',
    ]:
        put(ws, r, 1, t, wrap=True)
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=min(ncol, 18))
        ws.row_dimensions[r].height = 32
        r += 1
    widths(ws, [44, 26, 40, 46, 26, 9, 8, 8, 12, 40, 9, 8] + [8] * (len(present) * len(sub) - 9))
    return ws


# ---------------------------------------------------------------- supervised comparison (supervised_reference.py)
SUP_TRAIN = {'tvsum': 40, 'summe': 20, 'mosu': 800, 'videoxum': 1000}


def supervised_sheet(wb, present):
    import pickle
    from supervised_reference import BASE, CTV, KS
    ws = wb.create_sheet('Supervised comparison', 2)
    put(ws, 1, 1, 'Supervised comparability check. Baseline = OUR unsupervised method (pre-specified recipe); every '
                  'row is compared with it. Same splits, seeds, features and evaluator as the dataset tabs. No titles.',
        bold=True)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=13)
    cols = ['Row', 'labelled training videos', 'F1 (%)', 'Kendall τ', 'τ std (seeds)', 'Spearman ρ', 'mAP@5',
            'shot AP', 'Δτ vs ours', 'supervised better on (share)', 'p vs ours (Wilcoxon)', 'ours as % of row τ',
            'source']
    r = 3
    for name in present:
        path = f'text_exp_logs/supervised_reference_summary_{name}.pkl'
        if not os.path.exists(path):
            continue
        S = pickle.load(open(path, 'rb'))
        put(ws, r, 1, f'{TITLE[name]} — ours = "{BASE[name]}"', bold=True, fill='DDEBF7')
        for c in range(2, len(cols) + 1):
            ws.cell(row=r, column=c).fill = PatternFill('solid', fgColor='DDEBF7')
        r += 1
        for c, h in enumerate(cols, 1):
            ws.cell(row=r, column=c, value=h)
        style_header(ws, r, len(cols))
        r += 1
        order = [(BASE[name], 'ours (baseline, unsupervised)', 0), (CTV, 'CTVSUM (unsupervised, trained)', 0),
                 ('sup V regress', 'supervised, visual, MSE on gtscore', SUP_TRAIN[name]),
                 ('sup V rank', 'supervised, visual, pairwise ranking', SUP_TRAIN[name]),
                 ('sup V+T regress', 'supervised, visual + text, MSE', SUP_TRAIN[name])]
        order += [(f'sup V regress k={k}', f'label curve: supervised visual MSE, k = {k}', k) for k in KS[name]]
        order += [('sup V regress', f'label curve: k = all ({SUP_TRAIN[name]})', SUP_TRAIN[name]),
                  ('human: consensus of other annotators', 'human ceiling: annotator vs mean of the others', None),
                  ('human: single other annotator', 'human agreement: annotator vs one other annotator', None)]
        base_row = r
        for key, lab, k in order:
            if key not in S:
                continue
            x = S[key]
            m, sd = x['mean'], x['std']
            hum = key.startswith('human')
            fill = 'E2EFDA' if key == BASE[name] else ('EDEDED' if hum or key == CTV else None)
            put(ws, r, 1, lab, bold=key == BASE[name], fill=fill)
            put(ws, r, 2, k if k is not None else 'n/a')
            put(ws, r, 3, nan(m[0] * 100), '0.00')
            put(ws, r, 4, nan(m[1]), '0.0000', bold=True)
            put(ws, r, 5, nan(sd[1]), '0.0000')
            put(ws, r, 6, nan(m[2]), '0.0000')
            put(ws, r, 7, nan(m[3]), '0.000')
            put(ws, r, 8, nan(m[4]), '0.000')
            if key != BASE[name]:
                put(ws, r, 9, f'=IF(ISNUMBER(D{r}),D{r}-$D${base_row},"")', '+0.0000;-0.0000;0.0000')
                put(ws, r, 10, nan(x['better']), '0%')
                put(ws, r, 11, nan(x['p']), '0.0E+00')
                put(ws, r, 12, f'=IF(AND(ISNUMBER(D{r}),D{r}>0),$D${base_row}/D{r},"")', '0%')
            put(ws, r, 13, 'results_table pkl' if key in (BASE[name], CTV) else f'supervised_reference.log ({name})')
            for c in range(1, len(cols) + 1):
                ws.cell(row=r, column=c).border = THIN
            r += 1
        if name == 'mosu':
            put(ws, r, 1, 'MoSu: one label per video, so no human ceiling.')
            r += 1
        if name == 'videoxum':
            put(ws, r, 1, 'VideoXum human rows: annotators are compared with annotators, while methods are compared '
                          'with gtscore, so the ceiling is indicative only.')
            r += 1
        r += 1
    for t in [
        'Supervised model: linear 1024→256 + LayerNorm, 2-layer Transformer (4 heads, no positional encoding), trained '
        'on the training split only (supervised_objectives_exp.Scorer). Updates = clip(40 epochs × videos, 800, 10000); '
        'the cap did not handicap the supervised model (MoSu check: τ 0.084 at 10k vs 0.074 at 32k updates).',
        'Label curve: the first k videos of a fixed random permutation of each training split (nested subsets).',
        'Human rows: leave-one-annotator-out on distinct test videos (no seeds). "Consensus" is the per-annotator '
        'upper bound of the same metric our τ uses (TVSum: user_scores; SumMe: user_summary[::15]). "Single '
        'annotator" is the usual human-vs-human agreement (Otani et al., CVPR 2019 style).',
        'Δτ vs ours and "ours as % of row τ" are formulas on column D. p: two-sided Wilcoxon on per-video τ of '
        'distinct held-out videos vs ours; "better on" is the share of videos where the row beats ours.',
        'Human rows: τ is a distinct-video mean, ours (column D) is the standard-protocol mean; they differ by ~0.001.',
    ]:
        put(ws, r, 1, t, wrap=True)
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=13)
        ws.row_dimensions[r].height = 32
        r += 1
    widths(ws, [48, 12, 8, 9, 9, 9, 8, 8, 10, 12, 12, 11, 30])
    return ws


# ---------------------------------------------------------------- log-only sheets
def log_rows():
    """Training runs and other experiments whose numbers exist only in logs: (experiment, dataset, method, F1, tau,
    rho, AP, HIT@1, extra, verdict, file, line)."""
    R = []

    def add(exp, ds, meth, ln, path, verdict, extra=''):
        g = lambda p: (lambda m: float(m.group(1)) if m else None)(re.search(p, ln))
        R.append((exp, ds, meth, g(r'F1 (\d+\.\d+)%'), g(r'tau ' + NUM), g(r'rho ' + NUM), None, None, extra, verdict,
                  path, ln.strip()))

    for ds in ('tvsum', 'summe'):
        for ln in section(L + 'score_fusion_qwen_3seeds.log', rf'^== {ds}: mean', stop=r'^(== |-- )'):
            m = re.match(r'^(visual only|caption only|fused 50% visual|fused 70% visual)\s', ln)
            if m:
                add('Late fusion, separately trained CTVSUM per modality (3 seeds)', TITLE[ds], m.group(1), ln,
                    'score_fusion_qwen_3seeds.log', 'positive (fused 70%)' if '70' in m.group(1) else 'reference')
    for f, cap in (('cross_attn_qwen.log', 'Qwen captions'), ('cross_attn_qwen_short.log', 'Qwen short captions'),
                   ('cross_attn_llava.log', 'LLaVA captions')):
        for ln in open(L + 'archive/' + f).read().splitlines():
            m = re.match(r'^== (tvsum|summe) cross-attention', ln)
            if m:
                add('Early fusion: raw features -> cross-attention -> CTVSUM contrastive training (3 seeds)',
                    TITLE[m.group(1)], f'cross-attention input layer, {cap}', ln, 'archive/' + f,
                    'negative (below late fusion)')
    for ds in ('tvsum', 'summe'):
        for ln in section(L + 'trimodal_fusion_distinct.log', rf'^== {ds}:'):
            m = re.match(r'^(\S+)\s+F1', ln)
            if m:
                meth = m.group(1)
                verdict = 'reference' if meth in ('V', 'T', 'A') else ('positive' if meth == 'late VTA' else 'negative (early fusion)')
                if meth.startswith('late'):
                    verdict = 'positive' if meth == 'late VTA' else 'reference'
                add('3-input fusion (visual/text/audio): early fusion modes vs late fusion (3 seeds)', TITLE[ds], meth,
                    ln, 'trimodal_fusion_distinct.log', verdict, re.sub(r'.*tau [^ ]+ ± [^ ]+\s*', '', ln).strip())
    for ds in ('tvsum', 'summe'):
        for ln in section(L + 'supervised_objectives_distinct.log', rf'^== {ds}:'):
            m = re.match(r'^(classify|regress|rank)\s+' + r'\s+'.join([NUM + r' ± ' + NUM] * 5), ln)
            if m:
                v = [float(m.group(i)) for i in (1, 3, 5, 7, 9, 11)[:5]] if False else None
                nums = [float(x) for x in re.findall(r'(\d+\.\d+) ±', ln)]
                R.append(('Supervised 2-layer transformer: objective comparison (3 seeds)', TITLE[ds], m.group(1),
                          round(nums[0] * 100, 2), nums[1], nums[2], nums[3], nums[4], 'AP = shot AP (top 20%)',
                          'regress best on TVSum; all weak on SumMe', 'supervised_objectives_distinct.log', ln.strip()))
    for ds in ('tvsum', 'summe', 'mosu'):
        for ln in section(L + 'adaptive_gc_learned_fusion.log', rf'^== {ds}:'):
            m = re.match(r'^\s+(fixed hybrid \+ text|nested selection \(audio grid\)|A static \(learned exponents\)|'
                         r'B per-frame modality attention|C per-video recipe attention)\s+tau', ln)
            if m:
                add('Learned fusion on frozen unsupervised terms (cross-fitted, 5 seeds)', TITLE[ds], m.group(1), ln,
                    'adaptive_gc_learned_fusion.log',
                    'B on MoSu = position artefact (see ablation)' if m.group(1).startswith('B') else '')
    for ln in open(L + 'adaptive_gc_learned_fusion_ablation_mosu.log').read().splitlines():
        m = re.match(r'^\s+(A|B|B replicate|B no conv|A context|position|A \+ position)\s+tau', ln)
        if m:
            add('Ablation of learned per-frame fusion on MoSu (5 seeds)', 'MoSu', m.group(1), ln,
                'adaptive_gc_learned_fusion_ablation_mosu.log', 'gain = position prior')
    for ln in open(L + 'mosu_shot_check.log').read().splitlines():
        if re.match(r'^\s+alone \| (step speech presence|shot speech share)', ln):
            add('Trivial baselines on MoSu', 'MoSu', ln.split('|')[1].split('tau')[0].strip(), ln,
                'mosu_shot_check.log', 'baseline')
    for ds in ('summe', 'mosu'):
        path = 'adaptive_gc_audio_fusion_mosu.log' if ds == 'mosu' else 'adaptive_gc_audio_fusion_tvsum_summe.log'
        for ln in section(L + path, rf'^== {ds}:'):
            m = re.match(r'^\s+(untrained visual LD \+ audio LD\*GC|audio LD alone|audio GC alone)\s+tau', ln)
            if m:
                add('Audio terms (PANN / AST), audio_fusion weights', TITLE[ds], m.group(1), ln, path, '')
    return R


def routing_rows():
    """Router / detector results (τ only, distinct videos) parsed from level_grid.log and shot_spike_xattn.log."""
    R = []
    for name in NAMES:
        for ln in section(L + 'level_grid.log', rf'^== {name}'):
            m = re.match(r'^\s+(V\+T|V)\s+(frame\+shot|frame|shot)\s+hand-picked ' + NUM + r' \[(.*?)\]\s+router (.*)$', ln)
            if m:
                ks = dict(re.findall(r'k=(\d+) ' + NUM, m.group(5)))
                R.append(('Few-shot family router (level_grid)', TITLE[name], f'{m.group(1)} {m.group(2)}',
                          float(m.group(3)), m.group(4), *(float(ks[k]) if k in ks else None for k in ('5', '10', '20')),
                          'level_grid.log', ln.strip()))
    S = []
    for name in NAMES:
        for ln in section(L + 'shot_spike_xattn.log', rf'^== {name}'):
            if ln.strip().startswith('best AUC'):
                S.append((TITLE[name], ln.strip()))
    return R, S


# ---------------------------------------------------------------- workbook
def main():
    wb = Workbook()
    ws = wb.active
    ws.title = 'README'
    txt = [
        ('CTVSUM multimodal / training-free study: all results (no titles anywhere)', True),
        ('', False),
        ('Sheets', True),
        ('TVSum, SumMe, MoSu, VideoXum — every cached / training-free recipe recomputed with F1, τ, ρ, mAP@5 and shot AP; '
         'reference value parsed from its log beside it with a match check.', False),
        ('Training runs (logs) — experiments that trained new models (late vs early fusion, cross-attention, GMU, '
         'supervised objectives, learned fusion): numbers copied programmatically from the logs.', False),
        ('Routing & detection — few-shot family router (τ, k labelled videos) and the spike-detection AUC tests.', False),
        ('Best results — best row per dataset (any / honest) and every method that beat CTVSUM.', False),
        ('Supervised comparison — supervised reference models, label-efficiency curve and human ceiling, all '
         'compared with OUR unsupervised method as the baseline (supervised_reference.py).', False),
        ('Highlight comparison — our mAP@5 next to published TVSum highlight-detection numbers.', False),
        ('', False),
        ('Metrics', True),
        ('F1: knapsack 15% summary vs user summaries (CTVSUM evaluator; TVSum / SumMe with CTVSUM\'s dataset transform).', False),
        ('Kendall τ / Spearman ρ: TVSum vs each annotator (averaged), SumMe vs each user summary, MoSu / VideoXum vs gtscore.', False),
        ('mAP@5: highlight-detection protocol used on TVSum by UMT / QD-DETR / UniVTG — 2 s clips (4 steps of 15 frames '
         'for TVSum / SumMe; 2 steps for MoSu / VideoXum ASSUMING 1 step = 1 s), clip gt = mean gtscore, positive = above '
         'the video\'s median clip, AP over the 5 top-ranked clips, mean over videos.', False),
        ('shot AP: KTS shots, positive = top 20% shots by mean gtscore, AP over the full ranking (as supervised_objectives_exp).', False),
        ('', False),
        ('Protocol', True),
        ('Standard (main columns): mean over the test videos of a split -> mean over 5 splits -> mean ± std over seeds '
         '(TVSum / SumMe / MoSu 5 seeds, VideoXum 3 seeds). Untrained rows have std 0.', False),
        ('Distinct: per video mean over every model that held it out, then mean over distinct videos (TVSum 34, SumMe 18, '
         'MoSu 670, VideoXum 3943-4000). Used by level_grid / and_attention / attention_replace logs and for Wilcoxon.', False),
        ('Combination rules: frame terms norm01; visual + text 0.7 / 0.3; each extra term (shot GC / LD, saliency, '
         'received attention) + 0.2 x norm01; final score norm01. Families: typicality = LD x GC (+0.2 shot GC), '
         'rarity = LD (+0.2 shot LD), untrained terms, optional trained UNQ.', False),
        ('Selection caveat: rows marked positive that were picked among several on test videos are exploratory '
         '(TVSum text shot GC, SumMe visual shot LD, MoSu visual shot GC, received attention τ 0.2). Pre-specified: '
         'hybrid + text, MoSu text shot GC (failed), VideoXum shot GC (confirmed), nested selection.', False),
        ('Excluded on purpose: every title-based row (title relevance, title-prompted saliency) — titles leak '
         'annotation information.', False),
        ('', False),
        ('Reproduce', True),
        ('PYTHONPATH=. python experiments/results_table.py; PYTHONPATH=. python experiments/build_results_xlsx.py (unsup_videosumm). Caches: text_exp_logs/results_table_*.pkl, '
         'adaptive_gc_grid*.pkl.', False),
    ]
    for i, (t, b) in enumerate(txt, 1):
        put(ws, i, 1, t, bold=b, wrap=True)
    ws.column_dimensions['A'].width = 140

    for name in NAMES:
        if os.path.exists(f'text_exp_logs/results_table_{name}.pkl'):
            dataset_sheet(wb, name)
    worked_sheet(wb, [n for n in NAMES if os.path.exists(f'text_exp_logs/results_table_{n}.pkl')])
    supervised_sheet(wb, NAMES)

    ws = wb.create_sheet('Training runs (logs)')
    cols = ['Experiment', 'Dataset', 'Method', 'F1 (%)', 'Kendall τ', 'Spearman ρ', 'shot AP', 'HIT@1', 'extra',
            'verdict', 'log file', 'log line']
    for c, h in enumerate(cols, 1):
        ws.cell(row=1, column=c, value=h)
    style_header(ws, 1, len(cols))
    ws.freeze_panes = 'D2'
    for i, r in enumerate(log_rows(), 2):
        for c, v in enumerate(r, 1):
            fmt = {4: '0.00', 5: '0.0000', 6: '0.0000', 7: '0.000', 8: '0.000'}.get(c)
            put(ws, i, c, v, fmt)
    widths(ws, [48, 9, 32, 8, 9, 9, 8, 8, 30, 26, 34, 80])

    ws = wb.create_sheet('Routing & detection')
    cols = ['Experiment', 'Dataset', 'Cell (modalities, level)', 'hand-picked τ (chosen on test)', 'hand-picked option',
            'router k=5 τ', 'router k=10 τ', 'router k=20 τ', 'log file', 'log line']
    for c, h in enumerate(cols, 1):
        ws.cell(row=1, column=c, value=h)
    style_header(ws, 1, len(cols))
    R, S = routing_rows()
    for i, r in enumerate(R, 2):
        for c, v in enumerate(r, 1):
            put(ws, i, c, v, '0.0000' if c in (4, 6, 7, 8) else None)
    j = len(R) + 3
    put(ws, j, 1, 'Spike detection by attention statistics (shot_spike_xattn.log): best statistic per dataset, '
                  'permutation-corrected; "+" direction = spike hypothesis', bold=True)
    for k, (ds, ln) in enumerate(S, j + 1):
        put(ws, k, 1, ds)
        put(ws, k, 2, ln)
    widths(ws, [34, 9, 22, 14, 20, 11, 11, 11, 18, 90])

    ws = wb.create_sheet('Highlight comparison')
    cols = ['Method', 'Training', 'Query / metadata', 'TVSum mAP@5', 'Source']
    for c, h in enumerate(cols, 1):
        ws.cell(row=1, column=c, value=h)
    style_header(ws, 1, len(cols))
    r = 2
    ours = ['CTVSUM visual (trained, paper)', 'untrained LD x GC', 'hybrid + text (pre-specified)',
            'hybrid + text + 0.2 text shot GC + 0.2 saliency', 'attn V+T typicality + 0.2 received attention V global tau 0.2',
            'position: earlier is better']
    if os.path.exists('text_exp_logs/results_table_tvsum.pkl'):
        tv, _ = aggregate('tvsum')
        for lb in ours:
            put(ws, r, 1, f'ours: {lb}')
            put(ws, r, 2, 'unsupervised / training-free')
            put(ws, r, 3, 'none (no titles)')
            put(ws, r, 4, float(tv[lb]['mean'][3] * 100), '0.0')
            put(ws, r, 5, 'results_table_tvsum.pkl (this workbook, TVSum sheet column G x 100)')
            r += 1
    pub = [('UMT (Liu et al., CVPR 2022)', 'supervised, per TVSum category', 'none for TVSum (video + audio)', 83.1,
            'UMT paper per-category TVSum table, average (arXiv 2203.12745) — VERIFY in the PDF'),
           ('UniVTG (Lin et al., ICCV 2023)', 'supervised, per category', 'video TITLE as text query', 81.0,
            'UniVTG paper TVSum table (arXiv 2307.16715) — VERIFY'),
           ('UniVTG + pretraining', 'supervised + large-scale pretraining', 'video TITLE as text query', 84.6,
            'UniVTG paper (arXiv 2307.16715) — VERIFY')]
    for p in pub:
        for c, v in enumerate(p, 1):
            put(ws, r, c, v, '0.0' if c == 4 else None)
        r += 1
    r += 1
    for t in ['Caveats: published numbers come from a web search summary and must be checked in the papers before use.',
              'Those methods are supervised (often trained per category, 4 videos train / 1 test) on 2 s clip features '
              '(I3D / CLIP / SlowFast); UniVTG uses the title as query, which we exclude. Our clips are built from '
              'GoogLeNet steps and our positive rule is "above median clip"; implementations differ in tie handling '
              'and in the positive threshold (UMT counts "Very Good"-rated clips). Treat the comparison as indicative only.',
              'mAP@5 with 50% positives is high even for weak scores (random ≈ 0.5); the position baseline row shows the floor.']:
        put(ws, r, 1, t, wrap=True)
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5)
        ws.row_dimensions[r].height = 45
        r += 1
    widths(ws, [62, 34, 30, 13, 70])

    OUT = '../../slides&reports'
    path = OUT + '/ctvsum_results_all.xlsx'
    wb.save(path)
    print(path)


if __name__ == '__main__':
    main()
