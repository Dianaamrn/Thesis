"""Does the notebook's detector give the same answers as the code that produced the results of 3 December?
(checks/burst_stream.py, checks/turnover_topic_bench.py). Uses the CASE1/CASE2 embeddings trained for that report.

1. The p-values of both tests on random pairs of samples, with the same random numbers: must be identical.
2. The alarm positions on the real order: the notebook draws its random numbers in another order, so a position may move.

    python detector_pipeline/check_against_bench.py
"""
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'checks'), str(ROOT / 'phase1')]
import burst_stream as bs  # noqa: E402
import entity_stream as es  # noqa: E402
import turnover_topic_bench as b  # noqa: E402

nb = json.loads((ROOT / 'detector_pipeline' / 'detector_pipeline.ipynb').read_text(encoding='utf-8'))
cells = [c['source'] for c in nb['cells'] if c['cell_type'] == 'code']
N = {'np': np, 'pd': pd, 'time': __import__('time'), 'math': __import__('math'),
     'S': {'window': 250, 'keep': 25, 'batch': 20, 'alpha': 0.001, 'perms': 1999, 'perms_first': 399}}
for start in ('def load_triples', 'def split_graph', 'def rbf_kernel', 'def run_stream'):
    exec(next(c for c in cells if c.startswith(start)), N)

worst = 0.0
for case in ('case1', 'case2'):
    d = es.configs.DATASETS[case]
    start, before, stream, _ = N['split_graph'](N['load_triples'](ROOT / 'data' / d['file']), d['cutoff_year'], d['target_type'])
    rows = pd.concat([before.iloc[-250:], stream], ignore_index=True)
    old = pd.read_csv(b.OUT / f'burst_{case}.csv')
    old = old[old.scenario.eq('real order') & old.alpha.eq(0.001) & old.test.eq('both')].set_index('model')
    for model in es.configs.MODELS:
        E = pickle.loads((es.HE / f'{case}_hierarchy' / f'{model}.pkl').read_bytes())
        ids, names = pd.factorize(rows['object'].astype(str), sort=True)
        V = np.asarray(E['entity_matrix'])[[E['entity_index'][n] for n in names]]; ts = rows['timestamp'].to_numpy()
        for k in range(10):
            r = np.random.default_rng(k); i, j = r.integers(0, len(rows) - 250, 2); A, B = slice(i, i + 250), slice(j, j + 250)
            g = lambda: np.random.default_rng(99 + k)
            b.PERMS = 399
            worst = max(worst, abs(b.mmd_entity(ids[A], ids[B], V, g(), True) - N['p_disease'](ids[A], ids[B], V, g(), 399)),
                        abs(bs.date_p(ids[A], ts[A], ids[B], ts[B], V, g(), 399) - N['p_date'](ids[A], ts[A], ids[B], ts[B], V, g(), 399)))
        new = N['run_stream'](rows, SimpleNamespace(**E))['alarms']
        was = old.loc[model, 'pos']; was = [] if pd.isna(was) else [int(float(x)) for x in str(was).split()]
        print(f'{case} {model:9s} bench {was}   notebook {new}')
print('largest difference between the p-values (same random numbers):', worst)
