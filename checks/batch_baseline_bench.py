"""E0 (1 Dec 2026): which baseline, and testing every triple or every batch of 20? A bench with fixed vectors.

Question (professor's ideas of 1 Dec): (1) measure the baseline outlier rate on triples the SVM was not fitted on,
at every refit, e.g. 80/20 inside the window with an interleaved split (every 5th triple to the test part);
(2) let the stream arrive in batches of about 20 triples, one test per batch.

What is fixed (no training, nothing of the pipeline changes): saved vectors, so re-embedding plays no part.
  full   the five first embeddings of the final pipeline (server backup 27 Nov), the 8,755 stream triples they can
         score (as checks/full_bench_check.py), cancer = MONDO descendant of cancer
  case2  the best-case vectors of checks/case2_bench (one embedding of everything), reference 226 + stream 3,829
  random random unit vectors (control: no meaning)
SVM as the pipeline: StandardScaler + OneClassSVM (RBF, nu 0.1, gamma 'scale'). Window 250, alpha 0.025, after an
alarm keep the newest 25 and refill 225 untested, then refit on those 250 (as the pipeline and full_refill_replay.py).

Baseline modes (how the baseline outlier rate is measured at every (re)fit on the reference of 250):
  in_sample  fit on all 250, baseline = flags of the same 250 (ADAZOR, the pipeline)
  half       fit on a random half, baseline on the other half (the pipeline's held-out option)
  i80        fit on the triples i % 5 != 4 (200), baseline on i % 5 == 4 (50); ADAZOR's test
  i80p       the same split, two-sample pooled Z-test (the adazor package's BiomedicalTwoSample test: allows a
             baseline of 50 next to a window of 250)
  cv5        cross-fit: fold = i % 5; each fold is flagged by an SVM fitted on the other 4 folds, so all 250
             reference triples get an out-of-sample flag (baseline of 250); the window is scored by the SVM fitted
             on all 250
In half / i80 / i80p the triples the SVM was fitted on are left out of the window's share until they slide out
(as the pipeline's held-out option). In cv5 the reference triples enter the window with their out-of-fold flags.

Step: 1 = a test after every triple (the pipeline); 20 = a test after every batch of 20 triples.

Scenarios
  full  shuffled s1-s3      the scorable stream in random order: no drift, every alarm is false
  full  time order          the real order (descriptive)
  full  switch / continue   per seed: 2,000 random non-cancer triples, then 750 cancer (switch) or 750 more
                            non-cancer (continue); the first 2,000 are identical within a seed (as full_refill_replay.py)
  case2 time order          reference 226, then the real stream (change at stream triple 1,021)
  case2 shuffled s1-s3      reference 226, then the stream in random order

    python checks/batch_baseline_bench.py --workers 10
Output: checks/batch_baseline_bench/runs.csv (one row per replay) and summary tables.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'checks' / 'batch_baseline_bench'
EMB = Path(r'C:\Users\diana\experiments\server_backup_2026-11-27\Thesis\final_pipeline\output\full\first_embedding')
CASE2_FEATS = ROOT / 'checks' / 'case2_bench'
W, KEEP = 250, 25
Z = NormalDist().inv_cdf(1 - 0.025 / 2)
MODES = ['in_sample', 'half', 'i80', 'i80p', 'cv5']
STEPS = [1, 20]
MODELS = ['TransE', 'TransH', 'DistMult', 'ComplEx', 'RotatE']
COMPS = ['hadamard', 'concatenation']
N_SWITCH_SEEDS = 20


def fit(X):
    sc = StandardScaler().fit(X)
    return sc, OneClassSVM(kernel='rbf', nu=0.1, gamma='scale').fit(sc.transform(X))


def flag(model, X):
    sc, svm = model
    return svm.predict(sc.transform(X)) == -1


def setup(ref, mode, resets):
    """-> scoring model, baseline flags, window flags of the reference rows, which reference rows count in the window."""
    n = len(ref); idx = np.arange(n); eligible = np.ones(n, dtype=bool)
    if mode == 'in_sample':
        m = fit(ref); f = flag(m, ref)
        return m, f, f, eligible
    if mode == 'cv5':
        oof = np.zeros(n, dtype=bool)
        for k in range(5):
            te = idx % 5 == k
            oof[te] = flag(fit(ref[~te]), ref[te])
        return fit(ref), oof, oof, eligible
    if mode == 'half':
        perm = np.random.default_rng(42 + resets).permutation(n)
        tr = np.zeros(n, dtype=bool); tr[perm[: n // 2]] = True
    else:   # i80, i80p
        tr = idx % 5 != 4
    m = fit(ref[tr])
    f_all = flag(m, ref)
    return m, f_all[~tr], f_all, ~tr


def alarm_line(base, n_base, share, count, pooled):
    if not pooled:
        return Z / np.sqrt(2 * count)
    p = (base * n_base + share * count) / (n_base + count)
    se = np.sqrt(np.maximum(p * (1 - p), 0) * (1 / n_base + 1 / count))
    return np.where(se > 0, Z * se, np.inf)


def replay(x, n0, mode, step):
    """Alarm positions (1-based arrival index into x, counting the n0 initial reference rows)."""
    end, resets, events = n0, 0, []
    pooled = mode == 'i80p'
    while end < len(x):
        ref = x[end - (n0 if resets == 0 else W):end]
        model, base_flags, win_flags, eligible = setup(ref, mode, resets)
        base, n_base = base_flags.mean(), len(base_flags)
        window, mask = win_flags[-W:], eligible[-W:]
        fired = False
        for pos in range(end, len(x), 1024):
            arr = flag(model, x[pos:pos + 1024])
            scores = np.concatenate((window, arr)); m = np.concatenate((mask, np.ones(len(arr), dtype=bool)))
            L = len(window)
            sums = np.concatenate(([0], np.cumsum(scores & m))); sizes = np.concatenate(([0], np.cumsum(m)))
            j = np.arange(len(arr))                               # arrival j of this chunk ends at position L + j
            lo = np.maximum(L + j + 1 - W, 0); hi = L + j + 1
            count = sizes[hi] - sizes[lo]; share = (sums[hi] - sums[lo]) / np.maximum(count, 1)
            since = pos - end + j + 1                             # arrivals since the refit
            test = (since % step == 0) & (count > 0)
            hits = np.flatnonzero(test & (np.abs(share - base) > alarm_line(base, n_base, share, np.maximum(count, 1), pooled)))
            if len(hits):
                a = pos + int(hits[0]) + 1
                events.append(a); end = a + (W - KEEP); resets += 1; fired = True
                break
            window, mask = scores[-W:], m[-W:]
        if not fired:
            break
    return events


# ---------------------------------------------------------------- data
def load_full():
    sys.path.insert(0, str(ROOT / 'checks')); sys.path.insert(0, str(ROOT / 'phase1'))
    import full_bench_check as fb
    fb.EMB_DIR = EMB                       # the saved first embeddings are in the server backup of 27 Nov
    start, _, stream = fb.load_full()
    return fb, start, stream


def full_jobs(fb, start, stream, embedder, model):
    emb = fb.load_embedding(model, embedder, start)
    s = stream[fb.scorable(stream, emb)].reset_index(drop=True)
    cancer = s['object'].map(fb.cancer_labeller()).to_numpy(dtype=bool)
    feats = {c: fb.features(s, emb, c).astype(np.float32) for c in COMPS}
    return feats, cancer


def full_orders(cancer):
    n = len(cancer); out = []
    for seed in (1, 2, 3):
        out.append(('full', f'shuffled_s{seed}', np.random.default_rng(seed).permutation(n), 250, None))
    out.append(('full', 'time_order', np.arange(n), 250, None))
    for seed in range(N_SWITCH_SEEDS):
        rng = np.random.default_rng(13000 + seed)
        non = rng.permutation(np.flatnonzero(~cancer)); sw = rng.permutation(np.flatnonzero(cancer))[:750]
        out.append(('full', f'continue_s{seed}', non[:2750], 250, 2000))
        out.append(('full', f'switch_s{seed}', np.r_[non[:2000], sw], 250, 2000))
    return out


def work(job):
    label, model, comp, scen, x, n0, change = job
    t0 = time.time(); rows = []
    for mode in MODES:
        for step in STEPS:
            ev = replay(x, n0, mode, step)
            ev_s = [e - n0 for e in ev]                           # stream positions (1-based)
            r = {'source': label, 'model': model, 'composition': comp, 'scenario': scen, 'mode': mode, 'step': step,
                 'stream_len': len(x) - n0, 'alarms': len(ev), 'positions': ' '.join(map(str, ev_s))}
            if change is not None:
                after = [e - change for e in ev_s if e > change]
                r.update({'change_at': change, 'alarms_before': sum(e <= change for e in ev_s), 'alarms_after': len(after),
                          'first_delay': min(after) if after else np.nan,
                          'alarm_within_250': any(d <= 250 for d in after), 'alarm_within_500': any(d <= 500 for d in after)})
            rows.append(r)
    return rows, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--only', default=None, help='full or case2')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    if a.only in (None, 'case2'):
        change = 1020                      # CASE2: stream triples before the first 2022 triple (switch at 1,021)
        for label, folder in (('case2', CASE2_FEATS / 'features'), ('case2_random', CASE2_FEATS / 'control_random' / 'features')):
            for model in (MODELS if label == 'case2' else ['TransE']):
                for comp in COMPS:
                    f = np.load(folder / f'{model}__{comp}.npz')
                    ref, st = f['reference'].astype(np.float32), f['stream'].astype(np.float32)
                    mname = model if label == 'case2' else 'random'
                    jobs.append((label, mname, comp, 'time_order', np.vstack([ref, st]), len(ref), change))
                    for seed in (1, 2, 3):
                        jobs.append((label, mname, comp, f'shuffled_s{seed}',
                                     np.vstack([ref, st[np.random.default_rng(seed).permutation(len(st))]]), len(ref), None))
    if a.only in (None, 'full'):
        fb, start, stream = load_full()
        for embedder, models in (('saved', MODELS), ('random', ['TransE'])):
            for model in models:
                feats, cancer = full_jobs(fb, start, stream, embedder, model)
                label, mname = ('full', model) if embedder == 'saved' else ('full_random', 'random')
                for comp in COMPS:
                    for _, scen, order, n0, change in full_orders(cancer):
                        jobs.append((label, mname, comp, scen, feats[comp][order], n0, change))
                print(time.strftime('%H:%M:%S'), f'{label} {mname}: {len(feats["hadamard"])} scorable triples, jobs so far {len(jobs)}', flush=True)
    print(time.strftime('%H:%M:%S'), f'{len(jobs)} replay jobs x {len(MODES) * len(STEPS)} settings, {a.workers} workers', flush=True)
    rows, done, t0 = [], 0, time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r, secs in ex.map(work, jobs, chunksize=1):
            rows += r; done += 1
            if done % 25 == 0 or done == len(jobs):
                print(time.strftime('%H:%M:%S'), f'{done}/{len(jobs)} jobs ({(time.time() - t0) / 60:.1f} min)', flush=True)
                pd.DataFrame(rows).to_csv(OUT / f'runs{"_" + a.only if a.only else ""}.csv', index=False)
    pd.DataFrame(rows).to_csv(OUT / f'runs{"_" + a.only if a.only else ""}.csv', index=False)
    print('saved', OUT)


if __name__ == '__main__':
    main()
