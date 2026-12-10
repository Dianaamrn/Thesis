"""Turnover or topic? (3 Dec 2026) Which detector reacts to a change of topic and NOT to new entities alone?

Pairs of samples of 250 full-data stream triples (reference, window), vectors = first embeddings at the 2010 cutoff
(they saw no stream triple). Per draw:
  same      both samples from the same non-cancer triples                                     (nothing changes)
  turnover  non-cancer diseases are split at random in two halves, one sample from each half  (new diseases, same topic mix)
  topic     reference as in turnover, window = cancer triples                                 (new diseases, new topic)
Good detector: alarm rate near alpha (0.025) in 'same' AND 'turnover', high in 'topic'. Random vectors carry no topic:
a detector that alarms on them in 'topic' is reacting to entity identity.

Detectors
  svm_share     the pipeline: StandardScaler + OCSVM (nu 0.1, gamma scale), 80/20 interleaved baseline, pooled Z-test
  mmd_triple    MMD (RBF, median distance) on the triples' features, permuting triples between the samples
  mmd_entity    MMD on the disease vectors; the null shuffles which vector belongs to which disease, and keeps how often
                every disease occurs in each sample (as the 'taxa shuffle' null models of ecology). _n = diseases weighted
                by their triples, _u = every distinct disease counts once
    python checks/turnover_topic_bench.py --draws 200
"""
import argparse, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'checks')); sys.path.insert(0, str(ROOT / 'phase1'))
import full_bench_check as fb
from batch_baseline_bench import fit, flag, alarm_line
OUT = ROOT / 'checks' / 'turnover_topic_bench'
EMBS = {'d64': Path(r'C:\Users\diana\experiments\server_backup_2026-11-27\Thesis\final_pipeline\output\full\first_embedding'),
        'd16': Path(r'C:\Users\diana\experiments\first_embeddings_2026-12-03\full_d16_real')}
N, ALPHA, PERMS = 250, 0.025, 399


def rbf(X):
    X = X - X.mean(0); X = X / np.where(X.std(0) > 0, X.std(0), 1)
    g = (X ** 2).sum(1); D = np.maximum(g[:, None] + g[None] - 2 * X @ X.T, 0)
    return np.exp(-D / np.median(D[np.triu_indices(len(X), 1)]))


def quad(K, V):                       # v'Kv per row of V
    return np.einsum('ij,ij->i', V @ K, V)


def mmd_triple(A, B, rng):
    K = rbf(np.vstack([A, B])); v = np.r_[-np.ones(len(A)) / len(A), np.ones(len(B)) / len(B)]
    s = quad(K, np.vstack([v] + [rng.permutation(v) for _ in range(PERMS)]))
    return (s >= s[0] - 1e-12).mean()


def mmd_entity(ea, eb, vec, rng, unique):
    """ea, eb: entity ids of the two samples; vec: entity id -> vector."""
    ids = np.unique(np.r_[ea, eb]); pos = {e: i for i, e in enumerate(ids)}
    c = np.zeros((2, len(ids)))
    for k, e in enumerate((ea, eb)):
        np.add.at(c[k], [pos[x] for x in e], 1)
    if unique:
        c = (c > 0).astype(float)
    c /= c.sum(1, keepdims=True); w = c[1] - c[0]
    s = quad(rbf(vec[ids]), np.vstack([w] + [rng.permutation(w) for _ in range(PERMS)]))
    return (s >= s[0] - 1e-12).mean()


def svm_share(A, B):
    tr = np.arange(len(A)) % 5 != 4; m = fit(A[tr]); b = flag(m, A[~tr]).mean(); p = flag(m, B).mean()
    return bool(abs(p - b) > alarm_line(b, int((~tr).sum()), p, len(B), True))


def work(job):
    emb, model, draws = job
    start, _, stream = fb.load_full(); is_c = fb.cancer_labeller()
    folder = EMBS['d16' if '16' in emb else 'd64']
    E = pickle.loads((folder / f"{'TransE' if model == 'random' else model}__seed42__state.pkl").read_bytes())
    if model == 'random':
        r = np.random.default_rng(7).normal(size=E['entity_matrix'].shape); E['entity_matrix'] = r / np.linalg.norm(r, axis=1, keepdims=True)
    s = stream[fb.scorable(stream, E)].reset_index(drop=True); canc = s['object'].map(is_c).to_numpy(bool)
    F = {c: np.asarray(fb.features(s, E, c), float) for c in ('hadamard', 'concatenation')}
    dis = s['object'].astype(str).map(E['entity_index']).to_numpy(); V = np.asarray(E['entity_matrix'], float)
    non, can = np.flatnonzero(~canc), np.flatnonzero(canc); nd = np.unique(dis[non]); rows = []
    for d in range(draws):
        rng = np.random.default_rng(1000 + d)
        half = np.isin(dis[non], rng.permutation(nd)[:len(nd) // 2]); a, b = non[half], non[~half]
        x = rng.choice(non, 2 * N, replace=False); ref = rng.choice(a, N, replace=False)
        for scen, i, j in (('same', x[:N], x[N:]), ('turnover', ref, rng.choice(b, N, replace=False)), ('topic', ref, rng.choice(can, N, replace=False))):
            r = {'emb': emb, 'model': model, 'draw': d, 'scenario': scen}
            for c in F:
                r[f'svm_share {c[:4]}'] = svm_share(F[c][i], F[c][j]); r[f'mmd_triple {c[:4]}'] = mmd_triple(F[c][i], F[c][j], rng) <= ALPHA
            r['mmd_entity_n'] = mmd_entity(dis[i], dis[j], V, rng, False) <= ALPHA
            r['mmd_entity_u'] = mmd_entity(dis[i], dis[j], V, rng, True) <= ALPHA
            rows.append(r)
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--draws', type=int, default=200); ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    OUT.mkdir(exist_ok=True); t0 = time.time()
    jobs = [(e, m, a.draws) for e in EMBS for m in fb.MODELS + ['random']]; rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for j, r in zip(jobs, ex.map(work, jobs)):
            rows += r; print(j, f'{(time.time()-t0)/60:.1f} min', flush=True); pd.DataFrame(rows).to_csv(OUT / 'draws.csv', index=False)
    t = pd.DataFrame(rows); g = t.drop(columns='draw').groupby(['emb', 'model', 'scenario']).mean().round(3); g.to_csv(OUT / 'alarm_rates.csv')
    pd.set_option('display.width', 250); print(g.to_string())
