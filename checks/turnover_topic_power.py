"""Harder cases for the disease-level test (3 Dec 2026): partial topic changes, other topics, and many random controls.
Same data, samples (250 vs 250) and detectors as turnover_topic_bench.py, 64-dim first embeddings, TransE and TransH... all 5.
  mix p     the window holds a share p of cancer triples, the rest are non-cancer triples of the OTHER disease half
  topic X   cancer replaced by another MONDO branch X: reference without X, window only X
  random    a NEW random matrix in every draw (the single matrix of the first bench can be lucky or unlucky)
"""
import pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import turnover_topic_bench as b
from turnover_topic_bench import fb, N, ALPHA
TOPICS = {'cancer': 'MONDO:0004992', 'nervous system': 'MONDO:0005071', 'cardiovascular': 'MONDO:0004995', 'infectious': 'MONDO:0005550',
          'immune': 'MONDO:0005046', 'metabolic': 'MONDO:0005066'}
DRAWS = 100

def work(model):
    _, _, stream = fb.load_full()
    E = pickle.loads((b.EMBS['d64'] / f"{'TransE' if model == 'random' else model}__seed42__state.pkl").read_bytes())
    s = stream[fb.scorable(stream, E)].reset_index(drop=True); V = np.asarray(E['entity_matrix'], float)
    dis = s['object'].astype(str).map(E['entity_index']).to_numpy(); rows = []
    F = np.asarray(fb.features(s, E, 'hadamard'), float)
    for topic, root in TOPICS.items():
        fb.CANCER = root; y = s['object'].map(fb.cancer_labeller()).to_numpy(bool)
        non, can = np.flatnonzero(~y), np.flatnonzero(y); nd = np.unique(dis[non])
        if len(can) < N: rows.append({'model': model, 'topic': topic, 'p': np.nan, 'n_topic_triples': len(can)}); continue
        for d in range(DRAWS):
            rng = np.random.default_rng(5000 + d)
            if model == 'random': V = rng.normal(size=V.shape)
            half = np.isin(dis[non], rng.permutation(nd)[:len(nd) // 2]); a, c = non[half], non[~half]
            ref = rng.choice(a, N, replace=False)
            for p in ((0, .1, .2, .3, .5, 1) if topic == 'cancer' else (0, 1)):
                k = int(round(p * N)); w = np.r_[rng.choice(can, k, replace=False), rng.choice(c, N - k, replace=False)]
                r = {'model': model, 'topic': topic, 'p': p, 'n_topic_triples': len(can), 'n_topic_diseases': len(np.unique(dis[can])),
                     'mmd_entity_n': b.mmd_entity(dis[ref], dis[w], V, rng, False) <= ALPHA, 'mmd_entity_u': b.mmd_entity(dis[ref], dis[w], V, rng, True) <= ALPHA}
                if model != 'random': r['svm_share hada'] = b.svm_share(F[ref], F[w])
                rows.append(r)
    return rows

if __name__ == '__main__':
    with ProcessPoolExecutor(3) as ex: t = pd.DataFrame(sum(ex.map(work, fb.MODELS + ['random']), []))
    t.to_csv(b.OUT / 'power_draws.csv', index=False)
    for c in ('mmd_entity_n', 'mmd_entity_u', 'svm_share hada'): t[c] = t[c].astype(float)
    g = t.groupby(['topic', 'p', 'model'])[['mmd_entity_n', 'mmd_entity_u', 'svm_share hada']].mean().unstack('model').round(2); g.to_csv(b.OUT / 'power_rates.csv')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); print(g.to_string()); print(t.groupby('topic')[['n_topic_triples','n_topic_diseases']].max())
