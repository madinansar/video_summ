"""Inputs of the wrong-title control (LLM_wrongtitle_colab.ipynb) -> data/interim/saliency_inputs_wrongtitle.json

Same shots and captions as saliency_inputs.json. Adds, per video, three wrong titles: each condition is a permutation of
the dataset's own titles (every title used once, none by its own video). On TVSum the title must come from another topic
group (categories are blocks of 5 video ids; the two car categories and the two dog categories count as one group), so
that a wrong title is really wrong. Seeds fixed here, before any result was seen. Also stores the old title answers, so
the notebook can check that its model reproduces them.
"""
import json

import numpy as np

SRC, DST = 'data/interim/saliency_inputs.json', 'data/interim/saliency_inputs_wrongtitle.json'
GROUP = [0, 0, 1, 2, 3, 4, 5, 6, 7, 1]                # VT VU GA MS PK PR FM BK BT DS


def group(name, k):
    i = int(k.split('_')[1]) - 1
    return GROUP[i // 5] if name == 'tvsum' else i


I = json.load(open(SRC))
for name, V in I.items():
    ks = sorted(V, key=lambda k: int(k.split('_')[1]))
    old = json.load(open(f'data/interim/saliency/{name}_llm_saliency_title.json'))
    used = {k: {k} for k in ks}
    for c in (1, 2, 3):
        rng = np.random.default_rng(c)
        while True:                                   # random permutation, then swaps until every pair is allowed
            p = list(rng.permutation(ks))
            ok = lambda k, d: group(name, k) != group(name, d) and d not in used[k]
            for _ in range(5000):
                bad = [i for i, k in enumerate(ks) if not ok(k, p[i])]
                if not bad:
                    break
                i, j = bad[0], int(rng.integers(len(ks)))
                p[i], p[j] = p[j], p[i]
            if not bad:
                break
        assert sorted(p) == sorted(ks)
        for k, d in zip(ks, p):
            used[k].add(d)
            V[k][f'wrongtitle{c}'], V[k][f'wrongtitle{c}_from'] = V[d]['title'], d
    for k in ks:
        V[k]['old_title_scores'] = old[k]['scores']
        assert old[k]['shot_ids'] == V[k]['shot_ids']
        assert all(group(name, k) != group(name, V[k][f'wrongtitle{c}_from']) for c in (1, 2, 3))
    for k in ks[:3]:
        print(name, V[k]['title'], '->', [V[k][f'wrongtitle{c}'] for c in (1, 2, 3)])
json.dump(I, open(DST, 'w'))
