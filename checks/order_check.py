"""Is the order inside one date an artefact? (3 Dec 2026) Full and CASE streams: how many triples share a date, how topics cluster in
the file order, and the entity test (alpha 0.001) after shuffling triples inside the same date / same year."""
import pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import entity_stream as es, turnover_topic_bench as b
from turnover_topic_bench import fb
def go(j):
    n, e, V = j; return n, es.replay(e, V, .001)
if __name__ == '__main__':
    _, _, st = fb.load_full(); jobs = []
    for m in ('ComplEx', 'TransE', 'TransH'):
        E = pickle.loads((b.EMBS['d64'] / f'{m}__seed42__state.pkl').read_bytes()); s = st[fb.scorable(st, E)].reset_index(drop=True)
        u, e = np.unique(s.object.map(E['entity_index']).to_numpy(), return_inverse=True); V = np.asarray(E['entity_matrix'], float)[u]
        if m == 'ComplEx':
            print('full: triples', len(s), 'distinct timestamps', s.timestamp.nunique(), 'on 1 January', round(((s.month == 1) & (s.day == 1)).mean(), 3))
            print(s.groupby('event_year').agg(n=('object', 'size'), dates=('timestamp', 'nunique'), biggest_date=('timestamp', lambda x: x.value_counts().iloc[0])).T.to_string())
            print('neighbouring triples with the same disease: file order', round((e[1:] == e[:-1]).mean(), 3), '| shuffled inside the date', round(np.mean([(lambda q: (q[1:] == q[:-1]).mean())(e[np.lexsort((np.random.default_rng(i).random(len(s)), s.timestamp))]) for i in range(5)]), 3))
        for i in range(3):
            r = np.random.default_rng(i).random(len(s))
            for nm, key in (('file order', None), ('shuffled inside date', s.timestamp), ('shuffled inside year', s.event_year)):
                if key is None and i: continue
                o = np.arange(len(s)) if key is None else np.lexsort((r, key)); jobs.append(((m, nm), e[o], V))
    with ProcessPoolExecutor(5) as ex: R = list(ex.map(go, jobs))
    t = pd.DataFrame([(k[0], k[1], len(p)) for k, p in R], columns=['model', 'order', 'alarms']); print(t.groupby(['order', 'model']).alarms.mean().unstack().round(1))
    import configs, drift_sphere as ds
    for c in ('case1', 'case2'):
        d = configs.DATASETS[c]; x = ds.build_initial_knowledge_graph(ds.load_temporal_triples(b.ROOT / 'data' / d['file']), d['cutoff_year'], d['target_type'])[2]
        print(c, x.groupby('event_year').agg(n=('object', 'size'), dates=('timestamp', 'nunique'), biggest_date=('timestamp', lambda x: x.value_counts().iloc[0])).T.to_string())
