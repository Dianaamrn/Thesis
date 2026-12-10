"""Separability check: is the topic change visible in the embeddings at all?

Question. The drift detector looks for the change (CASE1: cancer -> infectious disease in 2005; CASE2: infectious
disease -> cancer in 2022) through the feature vectors of the monitored triples. If the triples before and after the
change cannot be told apart from their feature vectors, no detector working on these vectors can find the change.

Method: a classifier two-sample test (Lopez-Paz & Oquab 2016). A classifier is trained to tell two groups of
triples apart from their feature vectors alone; its ROC AUC on triples it has not seen measures how different the two
groups are (0.5 = indistinguishable, 1.0 = perfectly separated).

Setup (nothing of the drift pipeline is changed; this script only reads the data and trains embeddings):
  - Graph: the starting graph (every triple up to the cutoff, undated triples included) plus every monitored stream
    triple, embedded ONCE with the Phase 1 settings (64 real dimensions, learning rate and epochs from
    configs.TRAINING). Every stream triple therefore has a fully trained vector: this is the best case for the
    signal (no re-embedding, no new-entity vectors with little training).
  - Features: Hadamard and concatenation, as in the pipeline; StandardScaler inside the classifier.
  - Classifiers: logistic regression (linear) and a random forest (non-linear).
  - Validation: 5-fold cross-validation in which every test triple has a disease AND a gene/miRNA that no training
    triple has (folds drawn by disease; training triples sharing a gene/miRNA with the test fold are dropped). The
    diseases before and after the change are disjoint, and in CASE1 the genes almost are, so without this the classifier
    could recognise the entities themselves: in the smoke test, random vectors reached AUC 0.96 with folds by disease
    only. With unseen entities, random vectors give about 0.5.
  - Control: random unit vectors (no meaning) are always run first, with the same folds. Their AUC is the level
    reached without any information in the vectors.

Three comparisons, each on the monitored stream triples (after the cutoff):
  A  change    stream triples before the change year vs from the change year on      (the drift we want to detect)
  B  time      first half vs second half of the triples before the change year      (no topic change, only time)
  C  shuffled  comparison A with the labels randomly shuffled                         (chance level)

Reading the result: if A is about as low as C, the change is not in the vectors. If A is clearly above B and C, the
change is in the vectors and the one-class SVM is what fails to see it. If A is high but B is equally high, the
vectors separate any two periods (time or novelty), not the topic.

Run (server, inside tmux, from the repository root):
    cd ~/Thesis && source ~/drift/.venv/bin/activate
    python checks/separability_check.py --dataset case2
Smoke test with random stand-in vectors (no training; every AUC must come out near 0.5):
    python checks/separability_check.py --dataset case1 --embedder random --models TransE
Output: checks/separability/<dataset>__table.csv (and printed).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'phase1'))
import configs  # noqa: E402
import drift_sphere as ds  # noqa: E402

SEED = 42
FOLDS = 5


def load(dataset):
    d = configs.DATASETS[dataset]
    triples = ds.load_temporal_triples(ROOT / 'data' / d['file'])
    initial_kg, _, stream, _ = ds.build_initial_knowledge_graph(triples, d['cutoff_year'], d['target_type'])
    return initial_kg, stream, d['switch_year']


def training_cfg(dataset, model, embedder, device, warm=None):
    cfg = {**configs.training_settings('phase1', dataset, model), 'model': model, 'embedder': embedder, 'device': device,
           'embed_update': 'scratch' if warm is None else 'warm'}
    if warm is not None:
        cfg.update(warm)
    return cfg


def warm_settings(dataset, model, composition):
    """The warm-update epochs and learning rate the v3 runs used (warm_check/<dataset>__chosen.csv)."""
    for folder in (ROOT / 'phase1' / 'warm_check', ROOT / 'results' / '2026-11-22_server-final' / 'warm_check'):
        f = folder / f'{dataset}__chosen.csv'
        if f.exists():
            t = pd.read_csv(f)
            r = t[t['model'].eq(model) & t['composition'].eq(composition)].iloc[0]
            return {'warm_epochs': int(r['warm_epochs']), 'warm_learning_rate': float(r['warm_learning_rate'])}
    raise FileNotFoundError(f'no warm_check/{dataset}__chosen.csv found')


def best_case_features(initial_kg, stream, dataset, model, embedder, device):
    """One embedding of the starting graph plus every stream triple (every triple fully trained)."""
    graph = ds.KnowledgeGraph(initial_kg)
    rows = stream.to_dict('records')
    for row in rows:
        graph.add(row)
    state = ds.generate_embeddings_from_kg(graph, training_cfg(dataset, model, embedder, device))
    return {'best case (one embedding of everything)': {c: ds.rows_to_features(rows, state, c) for c in configs.COMPOSITIONS}}


def stream_features(initial_kg, stream, dataset, model, embedder, device):
    """The vectors as the stream makes them (pipeline v3, warm start): first embedding of the starting graph only;
    at every stream triple with a new entity, a warm update of the whole graph with the v3 epochs and learning rate
    (per composition). Re-embeds after alarms are not included (there is no detector here).
    Returns each triple's feature vector at arrival (what the detector sees) and at the end of the stream."""
    rows = stream.to_dict('records')
    first = None
    out = {'stream: at arrival': {}, 'stream: end of stream': {}}
    for comp in configs.COMPOSITIONS:
        warm = warm_settings(dataset, model, comp) if embedder == 'pykeen' else {'warm_epochs': 1, 'warm_learning_rate': 0.001}
        cfg = training_cfg(dataset, model, embedder, device, warm)
        if first is None:
            t0 = time.time()
            first = ds.generate_embeddings_from_kg(ds.KnowledgeGraph(initial_kg), cfg)
            print(f'  first embedding (starting graph only) in {time.time() - t0:.0f} s', flush=True)
        kg, lookup, state = ds.KnowledgeGraph(initial_kg), ds.build_lookup_sets(initial_kg), first
        arrival, n_upd, t0 = [], 0, time.time()
        for row in rows:
            new = ds.triple_has_unseen_elements(row, lookup)
            kg, lookup = ds.update_knowledge_graph(kg, row, lookup)
            if new:
                state = ds.generate_embeddings_from_kg(kg, cfg, previous=state); n_upd += 1
                if n_upd % 20 == 0:
                    print(f'  {comp}: {n_upd} warm updates ({warm["warm_epochs"]} epochs, lr {warm["warm_learning_rate"]:g}), '
                          f'{(time.time() - t0) / 60:.0f} min', flush=True)
            arrival.append(ds.rows_to_features([row], state, comp)[0])
        out['stream: at arrival'][comp] = np.asarray(arrival)
        out['stream: end of stream'][comp] = ds.rows_to_features(rows, state, comp)
        print(f'  {comp}: {n_upd} warm updates done in {(time.time() - t0) / 60:.0f} min', flush=True)
    return out


def comparisons(stream, switch_year):
    """Indices (into the stream) and 0/1 labels of the three comparisons."""
    after = (stream['event_year'] >= switch_year).to_numpy().astype(int)
    before_idx = np.flatnonzero(after == 0)
    half = len(before_idx) // 2
    time_label = np.zeros(len(before_idx), dtype=int); time_label[half:] = 1
    shuffled = np.random.default_rng(SEED).permutation(after)
    every = np.arange(len(after))
    return {
        'A change (before vs after the change year)': (every, after),
        'B time (1st vs 2nd half before the change)': (before_idx, time_label),
        'C shuffled labels (chance level)': (every, shuffled),
    }


def unseen_folds(rows, y):
    """Folds whose test triples have a disease AND a gene/miRNA that no training triple has.

    Folds are drawn by disease; then every training triple that shares its gene/miRNA with a test triple is dropped.
    Without this the classifier can recognise an entity it saw in training (even with random vectors) instead of
    learning where the two groups lie in the vector space."""
    diseases = np.array([str(r['object']) for r in rows]); genes = np.array([str(r['subject']) for r in rows])
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for train, test in cv.split(np.zeros(len(y)), y, groups=diseases):
        train = train[~np.isin(genes[train], genes[test])]
        if len(set(y[train])) == 2 and len(set(y[test])) == 2:
            yield train, test


def auc(X, y, rows, classifier):
    clf = {'logistic regression': LogisticRegression(max_iter=2000),
           'random forest': RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=2, random_state=SEED)}[classifier]
    scores, n_train = [], []
    for train, test in unseen_folds(rows, y):
        model = make_pipeline(StandardScaler(), clf).fit(X[train], y[train])
        scores.append(roc_auc_score(y[test], model.predict_proba(X[test])[:, 1])); n_train.append(len(train))
    if not scores:
        return np.nan, np.nan, 0, 0
    return float(np.mean(scores)), float(np.std(scores)), len(scores), int(np.mean(n_train))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dataset', default='case2', choices=['case1', 'case2'])
    ap.add_argument('--models', nargs='+', default=configs.MODELS)
    ap.add_argument('--embedder', default='pykeen', choices=['pykeen', 'random'])
    ap.add_argument('--vectors', default='best', choices=['best', 'stream'],
                    help='best = one embedding of everything; stream = the vectors as the warm-start stream makes them')
    ap.add_argument('--device', default=None)
    a = ap.parse_args(argv)
    if a.device is None:
        try:
            import torch
            a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        except ImportError:
            a.device = 'cpu'

    initial_kg, stream, switch_year = load(a.dataset)
    all_rows = stream.to_dict('records')
    comps = comparisons(stream, switch_year)
    print(f'{a.dataset}: starting graph {len(initial_kg):,} triples, stream {len(stream):,} monitored triples, '
          f'change year {switch_year}, vectors: {a.vectors}', flush=True)
    for name, (idx, y) in comps.items():
        print(f'  {name}: {len(y):,} triples, {int((y == 0).sum()):,} vs {int((y == 1).sum()):,}, '
              f'{len({all_rows[i]["object"] for i in idx}):,} diseases', flush=True)

    make = best_case_features if a.vectors == 'best' else stream_features
    out_rows = []
    # Random unit vectors first: the control. They carry no meaning, so every AUC should be about 0.5.
    runs = [('random vectors (control)', 'random')] + ([(m, 'pykeen') for m in a.models] if a.embedder == 'pykeen' else [])
    for model, embedder in runs:
        t0 = time.time()
        print(f'{model}:', flush=True)
        feats = make(initial_kg, stream, a.dataset, 'TransE' if embedder == 'random' else model, embedder, a.device)
        print(f'{model}: vectors ready in {(time.time() - t0) / 60:.1f} min', flush=True)
        for vectors, by_comp in feats.items():
            for comp, X_all in by_comp.items():
                for name, (idx, y) in comps.items():
                    X, rows = X_all[idx], [all_rows[i] for i in idx]
                    for classifier in ('logistic regression', 'random forest'):
                        mean, sd, folds, n_train = auc(X, y, rows, classifier)
                        out_rows.append({'dataset': a.dataset, 'vectors': vectors, 'model': model, 'composition': comp,
                                         'comparison': name, 'classifier': classifier, 'auc_mean': round(mean, 3),
                                         'auc_sd': round(sd, 3), 'folds': folds, 'mean_train_triples': n_train, 'n': len(y)})
                        print(f'  {vectors:22s} {comp:13s} {name[:8]:8s} {classifier:19s} AUC {mean:.3f} +- {sd:.3f} '
                              f'({folds} folds, ~{n_train} training triples)', flush=True)

    table = pd.DataFrame(out_rows)
    out = ROOT / 'checks' / 'separability'
    out.mkdir(parents=True, exist_ok=True)
    name = (f'{a.dataset}__table' + ('' if a.vectors == 'best' else '__stream')
            + ('' if a.embedder == 'pykeen' else f'__{a.embedder}') + '.csv')
    table.to_csv(out / name, index=False)
    print('\n' + table.pivot_table(index=['vectors', 'model', 'composition', 'classifier'], columns='comparison',
                                   values='auc_mean').round(3).to_string())
    print(f'\nsaved {out / name}')


if __name__ == '__main__':
    main()
