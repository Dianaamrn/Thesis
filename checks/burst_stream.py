"""Bursts (3 Dec 2026): triples arrive in groups with the same date (one paper / one batch, one topic). The disease-level test alone
alarms on every burst. Second condition, 'date': MMD on the diseases (each disease once per date), the null deals whole DATES out
to the two samples again. 'both' = alarm only if the disease-shuffle test AND the date-shuffle test are <= alpha.
Streams, full data (64-dim first embeddings): real order; whole dates in random order (bursts kept, no lasting change: every alarm is
false); inside-year shuffle; and, with whole dates in random order, 2,000 non-cancer triples and then 750 non-cancer ('continue') or
cancer ('topic'), 10 seeds. CASE1/CASE2 with the disease hierarchy: real order; whole dates of reference + stream in random order.
    python checks/burst_stream.py full|case1|case2
"""
import pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import entity_stream as es, turnover_topic_bench as b
from turnover_topic_bench import fb
W, KEEP, B = es.W, es.KEEP, es.B

def date_p(ea, da, eb, db, V, rng, perms):
    ids = np.unique(np.r_[ea, eb]); C = []
    for e, d in ((ea, da), (eb, db)):
        u, g = np.unique(d, return_inverse=True); M = np.zeros((len(u), len(ids))); M[g, np.searchsorted(ids, e)] = 1; C.append(M)
    na = len(C[0]); M = np.vstack(C); n = len(M)
    if na < 4 or n - na < 4: return 1.0
    lab = np.zeros((perms + 1, n)); lab[0, na:] = 1
    for i in range(1, perms + 1): lab[i, rng.permutation(n)[na:]] = 1
    w1, w0 = lab @ M, (1 - lab) @ M
    s = b.quad(b.rbf(V[ids]), w1 / w1.sum(1, keepdims=True) - w0 / w0.sum(1, keepdims=True))
    return (s >= s[0] - 1e-12).mean()

def replay(e, d, V, alpha, mode):
    rng = np.random.default_rng(0); end, out = W, []; big = 1999 if alpha < .01 else 399
    def test(f):
        p = f(399)
        return (p if big == 399 or p > .01 else f(big)) <= alpha
    while end < len(e):
        r = slice(end - W, end); hit = None
        for pos in range(end + B, len(e) + 1, B):
            w = slice(pos - W, pos); ok = True
            if mode != 'date': ok = test(lambda k: es.entity_pvalue(e[r], e[w], V, rng, k))
            if ok and mode != 'entity': ok = test(lambda k: date_p(e[r], d[r], e[w], d[w], V, rng, k))
            if ok: hit = pos; break
        if hit is None: break
        out.append(hit - W); end = hit + W - KEEP
    return out

def go(j):
    meta, e, d, V, ch = j; rows = []
    for a in (.025, .001):
        for mode in ('entity', 'date', 'both'):
            p = replay(e, d, V, a, mode); r = {**meta, 'alpha': a, 'test': mode, 'alarms': len(p), 'pos': ' '.join(map(str, p))}
            if ch is not None:
                q = [x - ch for x in p if x > ch]; r.update(before=sum(x <= ch for x in p), delay=min(q) if q else np.nan, hit250=float(bool(q) and min(q) <= 250), hit500=float(bool(q) and min(q) <= 500))
            rows.append(r)
    return rows

def dates(d, rng):                         # whole dates in random order
    u, g = np.unique(d, return_inverse=True); return np.lexsort((np.arange(len(d)), rng.permutation(len(u))[g]))

def jobs(c):
    if c == 'full':
        _, _, st = fb.load_full(); isc = fb.cancer_labeller()
        for m in fb.MODELS + ['random']:
            E = pickle.loads((b.EMBS['d64'] / f"{'TransE' if m == 'random' else m}__seed42__state.pkl").read_bytes()); s = st[fb.scorable(st, E)].reset_index(drop=True)
            u, e = np.unique(s.object.map(E['entity_index']).to_numpy(), return_inverse=True); V = np.asarray(E['entity_matrix'], float)[u]; y = s.object.map(isc).to_numpy(bool); d = s.timestamp.to_numpy()
            if m == 'random': V = np.random.default_rng(5).normal(size=V.shape)
            J = lambda n, o, ch=None: ({'data': c, 'model': m, 'scenario': n}, e[o], d[o], V, ch)
            yield J('real order', np.arange(len(s)))
            for i in range(5): yield J('dates shuffled', dates(d, np.random.default_rng(i)))
            for i in range(3): yield J('shuffled inside year', np.lexsort((np.random.default_rng(i).random(len(s)), s.event_year)))
            N_, T_ = np.flatnonzero(~y), np.flatnonzero(y)
            for i in range(10):
                r = np.random.default_rng(40 + i); n = N_[dates(d[N_], r)]; k = T_[dates(d[T_], r)][:750]
                yield J('continue', n[:2750], 2000 - W); yield J('topic', np.r_[n[:2000], k], 2000 - W)
    else:
        d_ = es.configs.DATASETS[c]; t = es.ds.load_temporal_triples(b.ROOT / 'data' / d_['file']); _, init, st, _ = es.ds.build_initial_knowledge_graph(t, d_['cutoff_year'], d_['target_type'])
        al = pd.concat([init.iloc[-W:], st], ignore_index=True); ch = int((st.event_year < d_['switch_year']).sum()); d = al.timestamp.fillna(0).to_numpy()
        for m in fb.MODELS + ['random']:
            E = pickle.loads((es.HE / f'{c}_hierarchy' / f"{'TransE' if m == 'random' else m}.pkl").read_bytes()); u, e = np.unique(al.object.map(E['entity_index']).to_numpy(), return_inverse=True); V = np.asarray(E['entity_matrix'], float)[u]
            for i in range(20 if m == 'random' else 1):
                if m == 'random': V = np.random.default_rng(300 + i).normal(size=V.shape)
                yield ({'data': c, 'model': m, 'scenario': 'real order'}, e, d, V, ch)
            for i in range(5): o = dates(d, np.random.default_rng(i)); yield ({'data': c, 'model': m, 'scenario': 'dates shuffled'}, e[o], d[o], V, None)

if __name__ == '__main__':
    c = sys.argv[1]; J = list(jobs(c))
    with ProcessPoolExecutor(6) as ex: t = pd.DataFrame(sum(ex.map(go, J), []))
    t.to_csv(b.OUT / f'burst_{c}.csv', index=False); t['group'] = np.where(t.model.eq('random'), 'random', 'real'); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
    cols = [x for x in ('alarms', 'before', 'delay', 'hit250', 'hit500') if x in t]
    print(t.groupby(['scenario', 'alpha', 'test', 'group'])[cols].mean().round(2).to_string())
    if c != 'full': print(t[t.scenario.eq('real order') & t.model.ne('random')][['model', 'alpha', 'test', 'pos']].to_string())
