"""Random-vector control for the SVM share in entity_stream.py (3 Dec 2026): CASE2 real order, Hadamard, 80/20 baseline, 20 random matrices (64 dims)."""
import numpy as np, pandas as pd
import entity_stream as es, turnover_topic_bench as b, batch_baseline_bench as bb
d = es.configs.DATASETS['case2']; t = es.ds.load_temporal_triples(b.ROOT / 'data' / d['file']); _, init, st, _ = es.ds.build_initial_knowledge_graph(t, d['cutoff_year'], d['target_type'])
al = pd.concat([init.iloc[-250:], st], ignore_index=True); ch = int((st.event_year < 2022).sum()); s, o = (pd.factorize(al[c])[0] for c in ('subject', 'object')); R = []
for i in range(20):
    r = np.random.default_rng(600 + i); u = lambda n: (lambda m: m / np.linalg.norm(m, axis=1, keepdims=True))(r.normal(size=(n, 64)))
    S, O, P = u(s.max() + 1), u(o.max() + 1), u(1)
    for c, X in (('hadamard', S[s] * P * O[o]), ('concatenation', np.hstack([S[s], np.repeat(P, len(s), 0), O[o]]))):
        p = [x - 250 for x in bb.replay(X.astype(np.float32), 250, 'i80p', 20)]; q = [x - ch for x in p if x > ch]
        R.append({'features': c, 'seed': i, 'alarms': len(p), 'before': sum(x <= ch for x in p), 'delay': min(q) if q else np.nan, 'hit250': float(bool(q) and min(q) <= 250)})
t = pd.DataFrame(R); t.to_csv(b.OUT / 'svm_random_control_case2.csv', index=False); print(t.groupby('features')[['alarms', 'before', 'delay', 'hit250']].mean().round(2))
