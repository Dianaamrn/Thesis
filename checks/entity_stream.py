"""Stream replay of the disease-level test next to the pipeline's SVM share (3 Dec 2026), vectors fixed (no re-embedding).

Window = last 250 triples, one test per batch of 20, after an alarm keep 25 and refill 225 untested, the new reference = those
250 (as the pipeline). entity = mmd_entity_u of turnover_topic_bench.py (every distinct disease counts once; the null shuffles
which vector belongs to which disease). svm = OCSVM share, 80/20 interleaved baseline, pooled Z-test, Hadamard features.
  full   shuffled s1-3 (no change); 2,000 triples of one half of the non-cancer diseases and then 750: 'same' half, the other
         half ('turnover'), or cancer ('topic'), 20 seeds; the real time order
  case1/case2   time order (reference = last 250 triples up to the cutoff); shuffled s1-5 (stream + reference pooled)
         vectors: starting graph + disease hierarchy; random (a new matrix per seed, 20 seeds in time order)
    python checks/entity_stream.py full|case1|case2
"""
import pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import turnover_topic_bench as b
from turnover_topic_bench import fb
import batch_baseline_bench as bb
import configs, drift_sphere as ds
W, KEEP, B = 250, 25, 20
HE = Path(r'C:\Users\diana\experiments\hierarchy_embeddings_2026-12-03')
ALPHAS = (0.025, 0.001)

def entity_pvalue(ea, eb, V, rng, perms):
    b.PERMS = perms; return b.mmd_entity(ea, eb, V, rng, True)

def replay(e, V, alpha, seed=0):
    """e = disease ids, the first 250 are the reference. -> alarm positions after the reference (1-based)."""
    rng = np.random.default_rng(seed); end, out = W, []; perms = 399 if alpha > .01 else 1999
    while end < len(e):
        ref = e[end - W:end]; hit = None
        for pos in range(end + B, len(e) + 1, B):
            p = entity_pvalue(ref, e[pos - W:pos], V, rng, 399)
            if p <= max(alpha, .01) and perms > 399: p = entity_pvalue(ref, e[pos - W:pos], V, rng, perms)
            if p <= alpha: hit = pos; break
        if hit is None: break
        out.append(hit - W); end = hit + W - KEEP
    return out

def one(job):
    meta, e, V, X, change = job; rows = []
    for a in ALPHAS: rows.append({**meta, 'detector': f'entity a={a}', 'pos': replay(e, V, a)})
    if X is not None: rows.append({**meta, 'detector': 'svm', 'pos': [x - W for x in bb.replay(X, W, 'i80p', B)]})
    for r in rows:
        r['alarms'] = len(r['pos'])
        if change is not None:
            aft = [x - change for x in r['pos'] if x > change]; r['before'] = sum(x <= change for x in r['pos'])
            r['delay'] = min(aft) if aft else np.nan; r['hit250'] = bool(aft) and min(aft) <= 250
        r['pos'] = ' '.join(map(str, r['pos']))
    return rows

def full_jobs():
    _, _, st = fb.load_full(); isc = fb.cancer_labeller()
    for m in fb.MODELS + ['random']:
        E = pickle.loads((b.EMBS['d64'] / f"{'TransE' if m == 'random' else m}__seed42__state.pkl").read_bytes())
        s = st[fb.scorable(st, E)].reset_index(drop=True); V = np.asarray(E['entity_matrix'], float); k = np.random.default_rng(77)
        if m == 'random': E['entity_matrix'] = V = k.normal(size=V.shape)
        dis = s['object'].astype(str).map(E['entity_index']).to_numpy(); u, e = np.unique(dis, return_inverse=True); Vd = V[u]
        X = np.asarray(fb.features(s, E, 'hadamard'), np.float32); y = s['object'].map(isc).to_numpy(bool); n = len(s)
        def job(scen, o, ch): return ({'data': 'full', 'model': m, 'scenario': scen}, e[o], Vd, X[o], ch)
        yield job('time order', np.arange(n), None)
        for i in (1, 2, 3): yield job('shuffled', np.random.default_rng(i).permutation(n), None)
        nd = np.unique(e[~y])
        for i in range(20):
            r = np.random.default_rng(9000 + i); h = np.isin(e, r.permutation(nd)[:len(nd) // 2])
            A = r.permutation(np.flatnonzero(h & ~y)); C = r.permutation(np.flatnonzero(~h & ~y))[:750]; T = r.permutation(np.flatnonzero(y))[:750]
            if len(A) < 2750: A = np.r_[A, r.choice(A, 2750 - len(A))]
            for nm, q in (('same', A[2000:2750]), ('turnover', C), ('topic', T)): yield job(nm, np.r_[A[:2000], q], 2000 - W)

def case_jobs(c):
    d = configs.DATASETS[c]; t = ds.load_temporal_triples(b.ROOT / 'data' / d['file'])
    _, init, st, _ = ds.build_initial_knowledge_graph(t, d['cutoff_year'], d['target_type'])
    al = pd.concat([init.iloc[-W:], st], ignore_index=True); ch = int((st.event_year < d['switch_year']).sum())
    for m in configs.MODELS + ['random']:
        f = HE / f'{c}_hierarchy' / f"{'TransE' if m == 'random' else m}.pkl"
        if not f.exists(): print('missing', f); continue
        E = pickle.loads(f.read_bytes()); ix = al['object'].astype(str).map(E['entity_index']).to_numpy(); u, e = np.unique(ix, return_inverse=True); Vd = np.asarray(E['entity_matrix'], float)[u]
        X = np.asarray(fb.features(al, E, 'hadamard'), np.float32) if m != 'random' and c == 'case2' else None
        for i in range(20 if m == 'random' else 1):
            if m == 'random': Vd = np.random.default_rng(300 + i).normal(size=Vd.shape)
            yield ({'data': c, 'model': m, 'scenario': 'time order'}, e, Vd, X, ch)
        for i in range(1, 6):
            o = np.random.default_rng(i).permutation(len(al)); yield ({'data': c, 'model': m, 'scenario': 'shuffled'}, e[o], Vd, None if X is None else X[o], None)

if __name__ == '__main__':
    c = sys.argv[1]; js = list(full_jobs() if c == 'full' else case_jobs(c)); print(len(js), 'replays', flush=True)
    with ProcessPoolExecutor(5) as ex: t = pd.DataFrame(sum(ex.map(one, js), []))
    t.to_csv(b.OUT / f'stream_{c}.csv', index=False); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 110)
    cols = [x for x in ('alarms', 'before', 'delay', 'hit250') if x in t]; t['hit250'] = t['hit250'].astype(float)
    t['group'] = np.where(t.model.eq('random'), 'random', 'real models')
    print(t.groupby(['scenario', 'detector', 'group'])[cols].mean().round(2).to_string()); print(t.groupby(['scenario', 'detector', 'model'])[cols].mean().round(2).to_string())
    if c != 'full': print(t[t.scenario.eq('time order') & t.model.ne('random')][['model', 'detector', 'pos']].to_string())
