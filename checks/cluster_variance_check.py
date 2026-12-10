"""Clustered arrival and the Z-test (10 Dec 2026).

The pipeline's two-sample Z-test treats the outlier flags of the triples as independent. Triples of one date mostly come
from one publication, so their flags are correlated. This bench measures what that does, with fixed vectors (full data,
first embeddings at the 2010 cutoff, 16 dimensions; no re-embedding, no stream loop):

  sampling 'triples' : reference and window = 250 triples drawn at random from the pool (dates mixed)
  sampling 'dates'   : reference and window = whole dates drawn at random, filled up to 250 triples (as in the stream)
  scenario 'same'    : both samples from the non-cancer triples (no change: every alarm is false)
  scenario 'cancer'  : reference non-cancer, window cancer (a change of topic)

Per draw: OCSVM (StandardScaler, nu 0.1, gamma scale) fitted on the reference without its held-out dates (about 20%,
whole dates as in the pipeline's d80p), baseline share = held-out part, window share = window. Two tests at alpha 0.025:
  pooled    : the pipeline's pooled two-sample Z-test (independent triples)
  clustered : the same Z statistic, but each share's variance estimated with the dates as clusters
              (cluster-robust variance of a proportion, as for cluster samples; Rao and Scott 1992)
Baselines: 'held20' = the pipeline's d80p (OCSVM on ~80%, baseline = the ~20% held-out dates);
           'grouped5' = 5-fold cross-fitting by dates (every reference triple flagged by an OCSVM fitted without its
           date; the window is scored by the OCSVM fitted on the whole reference), so the baseline uses all 250 triples
Output: checks/cluster_variance/draws.csv and summary.csv
    python checks/cluster_variance_check.py --draws 300 [--n 250] [--baselines held20,grouped5]
"""
import argparse, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as st
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'checks')); sys.path.insert(0, str(ROOT / 'phase1'))
import full_bench_check as fb
from batch_baseline_bench import flag
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
GAMMA = 1.0      # factor on gamma 'scale' (1 = the pipeline's setting)


def fit(X):
    sc = StandardScaler().fit(X); Z = sc.transform(X)
    return sc, OneClassSVM(kernel='rbf', nu=0.1, gamma=GAMMA / (Z.shape[1] * Z.var())).fit(Z)
OUT = ROOT / 'checks' / 'cluster_variance'
EMB = Path(r'C:\Users\diana\experiments\first_embeddings_2026-12-03\full_d16_real')
N, ALPHA = 250, 0.025
ZC = st.norm().ppf(1 - ALPHA / 2)


def by_dates(idx, day, rng):
    """Whole dates of idx in random order, filled up to N triples (the last date is cut)."""
    u = rng.permutation(np.unique(day[idx])); out = []
    for d in u:
        out += list(idx[day[idx] == d])
        if len(out) >= N:
            break
    return np.array(out[:N])


def held_dates(day):
    """d80p: dates in arrival order, one held out while the held share stays under 20% (pipeline rule)."""
    u, g = np.unique(day, return_inverse=True); first = np.full(len(u), len(day)); np.minimum.at(first, g, np.arange(len(day)))
    size = np.bincount(g); held = np.zeros(len(u), bool); h = seen = 0
    for k in np.argsort(first):
        if h + size[k] / 2 < 0.2 * (seen + size[k]):
            held[k] = True; h += size[k]
        seen += size[k]
    if len(u) >= 2 and not held.any():
        held[np.argmin(size)] = True
    return held[g] if len(u) >= 2 else (np.arange(len(day)) % 5 == 4)


def cluster_var(f, day):
    """Variance of the share of f with the dates as clusters (falls back to the binomial variance with one date)."""
    n = len(f); p = f.mean(); u, g = np.unique(day, return_inverse=True); C = len(u)
    if C < 2:
        return p * (1 - p) / n
    y = np.bincount(g, weights=f.astype(float)); m = np.bincount(g)
    return C / (C - 1) * ((y - p * m) ** 2).sum() / n ** 2


def work(job):
    global N, GAMMA
    model, draws, N, bases, GAMMA = job
    start, init, stream = fb.load_full(); is_c = fb.cancer_labeller()
    E = pickle.loads((EMB / f"{'TransE' if model == 'random' else model}__seed42__state.pkl").read_bytes())
    if model == 'random':
        r = np.random.default_rng(7).normal(size=E['entity_matrix'].shape); E['entity_matrix'] = r / np.linalg.norm(r, axis=1, keepdims=True)
    s = stream[fb.scorable(stream, E)].reset_index(drop=True)
    X = np.asarray(fb.features(s, E, 'hadamard'), float)
    day = s['timestamp'].astype(str).to_numpy(); canc = s['object'].map(is_c).to_numpy(bool)
    non, can = np.flatnonzero(~canc), np.flatnonzero(canc); rows = []
    for d in range(draws):
        rng = np.random.default_rng(5000 + d)
        for sampling in ('triples', 'dates'):
            if sampling == 'triples':
                x = rng.choice(non, 2 * N, replace=False); ref, same = x[:N], x[N:]
                cw = rng.choice(can, N, replace=False)
            else:
                ref = by_dates(non, day, rng); rest = non[~np.isin(day[non], np.unique(day[ref]))]
                same = by_dates(rest, day, rng); cw = by_dates(can, day, rng)
            for base in bases:
                if base == 'held20':
                    ho = held_dates(day[ref]); m = fit(X[ref[~ho]]); fb_ = flag(m, X[ref[ho]]); bday = day[ref[ho]]
                else:
                    u, g = np.unique(day[ref], return_inverse=True); fold = rng.permutation(len(u)) % 5; fold = fold[g]
                    fb_ = np.zeros(len(ref), bool)
                    for k in range(5):
                        te = fold == k
                        if te.any() and (~te).sum() > 1:
                            fb_[te] = flag(fit(X[ref[~te]]), X[ref[te]])
                    m = fit(X[ref]); bday = day[ref]
                b = fb_.mean(); vb = cluster_var(fb_, bday)
                for scen, w in (('same', same), ('cancer', cw)):
                    fw = flag(m, X[w]); p = fw.mean(); nb, nw = len(fb_), len(fw)
                    pool = (fb_.sum() + fw.sum()) / (nb + nw); se = np.sqrt(pool * (1 - pool) * (1 / nb + 1 / nw))
                    se_c = np.sqrt(vb + cluster_var(fw, day[w]))
                    rows.append({'n': N, 'gamma_factor': GAMMA, 'model': model, 'draw': d, 'sampling': sampling, 'baseline': base, 'scenario': scen, 'baseline_share': b,
                                 'window_share': p, 'window_dates': len(np.unique(day[w])), 'baseline_dates': len(np.unique(bday)), 'baseline_n': nb,
                                 'pooled': bool(se > 0 and abs(p - b) / se > ZC), 'clustered': bool(se_c > 0 and abs(p - b) / se_c > ZC)})
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--draws', type=int, default=300); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--n', type=int, default=250); ap.add_argument('--baselines', default='held20,grouped5')
    ap.add_argument('--gamma', type=float, default=1.0, help="factor on gamma 'scale' (1 = pipeline)")
    a = ap.parse_args(); OUT.mkdir(exist_ok=True); t0 = time.time()
    jobs = [(m, a.draws, a.n, a.baselines.split(','), a.gamma) for m in fb.MODELS + ['random']]; rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for j, r in zip(jobs, ex.map(work, jobs)):
            rows += r; print(j[0], f'{(time.time() - t0) / 60:.1f} min', flush=True)
    t = pd.DataFrame(rows); tag = ('' if a.n == 250 else f'_n{a.n}') + ('' if a.gamma == 1 else f'_g{a.gamma:g}'); t.to_csv(OUT / f'draws{tag}.csv', index=False)
    g = t.groupby(['sampling', 'baseline', 'scenario', 'model']).agg(draws=('pooled', 'size'), pooled=('pooled', 'mean'), clustered=('clustered', 'mean'),
                                                          window_share_sd=('window_share', 'std'), window_dates=('window_dates', 'mean'),
                                                          baseline_dates=('baseline_dates', 'mean'), baseline_n=('baseline_n', 'mean')).round(3)
    g.to_csv(OUT / f'summary{tag}.csv'); pd.set_option('display.width', 250); print(g.to_string())
