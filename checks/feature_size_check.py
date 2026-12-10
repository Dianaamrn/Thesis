"""How big are the Hadamard feature numbers before and after standardization? (full data, TransE, Antoine's embedding
settings, the 22,936 reference triples). Prints means, not medians.

    python checks/feature_size_check.py
"""
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'phase1'))
sys.path.insert(0, str(ROOT / 'checks'))
os.environ.setdefault('PYSTOW_HOME', str(ROOT / 'phase1' / '.pystow'))
import drift_sphere as ds  # noqa: E402
from rebuild_movement_check import make_cfg  # noqa: E402

cfg = make_cfg('full', 'TransE')
t = ds.load_temporal_triples(ROOT / 'data' / cfg['data_file'])
kg0, stream0, _, _ = ds.build_initial_knowledge_graph(t, cfg['cutoff_year'], cfg['target_type'])
del t
E = ds.generate_embeddings_from_kg(ds.KnowledgeGraph(kg0), cfg)
rows = stream0.to_dict('records')[:-250]
s = E.entity_matrix[[E.entity_index[str(r['subject'])] for r in rows]]
X = ds.rows_to_features(rows, E, 'hadamard')
Z = StandardScaler().fit_transform(X)
rng = np.random.default_rng(0)
idx = rng.choice(len(X), 1000, replace=False)


def describe(name, M):
    d = euclidean_distances(M[idx])[np.triu_indices(1000, 1)]
    print(f'{name}: mean |value| {np.abs(M).mean():.5f} | smallest {M.min():.4f} | largest {M.max():.4f} | '
          f'mean of each column ~ {np.abs(M.mean(0)).mean():.5f} | mean st. dev. of a column {M.std(0).mean():.5f} | '
          f'mean distance between two triples {d.mean():.4f}')
    return d


print(f'{len(rows)} reference triples, 32 numbers each')
print(f'one gene vector (length 1): mean |value| {np.abs(s).mean():.4f}, largest {np.abs(s).max():.4f}')
d1 = describe('Hadamard features, raw (Antoine)', X)
d2 = describe('after standardization (ours)', Z)
for name, d, g in (('Antoine: raw, gamma 0.5', d1, 0.5), ('ours: standardized, gamma 1/32', d2, 1 / 32)):
    k = np.exp(-g * d ** 2)
    print(f'{name}: mean kernel value between two triples {k.mean():.4f} (1 = identical); smallest {k.min():.4f}')

# Signed range of the gene vectors, and the same measurements for concatenation features [s, p, o]
print(f'gene vectors: smallest value {s.min():.4f}, largest {s.max():.4f}, mean |value| {np.abs(s).mean():.4f}')
C = ds.rows_to_features(rows, E, 'concatenation')
dc = describe('Concatenation features, raw (Antoine)', C)
Cs = StandardScaler().fit_transform(C)
dcs = describe('Concatenation after standardization (ours)', Cs)
g_scale = 1 / (Cs.shape[1] * Cs.var())   # sklearn gamma='scale'
print(f'constant columns (relation block): {(C.std(0) == 0).sum()} of {C.shape[1]}; gamma scale = 1/{1 / g_scale:.1f}')
for name, d, g in (('Concatenation, Antoine: raw, gamma 0.5', dc, 0.5), ('Concatenation, ours: standardized, gamma scale', dcs, g_scale)):
    k = np.exp(-g * d ** 2)
    print(f'{name}: mean kernel value {k.mean():.4f}; smallest {k.min():.4f}; largest {k.max():.4f}')
