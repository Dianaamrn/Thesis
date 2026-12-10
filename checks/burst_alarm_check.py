"""Do the alarms of the no-change streams fall on windows dominated by a few dates? (10 Dec)

Rebuilds the inserted streams exactly as final_pipeline.ipynb does (its cells up to the data cell are executed with
NB_INSERT set), then for every test of every run measures the window (the 250 stream triples up to the test):
number of distinct dates and share of the largest date. Compares tests with and without an alarm.
Usage: python checks/burst_alarm_check.py <output dir with ins_* folders> <unit: date|triple> <out csv>
       python checks/burst_alarm_check.py <output dir with case1_real / case2_real> case <out csv>   (real order, before the change)
"""
import json, os, sys, glob
import numpy as np, pandas as pd

OUT, UNIT, CSV = sys.argv[1], sys.argv[2], sys.argv[3]
NB = json.load(open('final_pipeline/final_pipeline.ipynb', encoding='utf-8'))
code = [''.join(c['source']) for c in NB['cells'] if c['cell_type'] == 'code']
upto = next(k for k, s in enumerate(code) if 'if INSERT:' in s)
rows = []
SWITCHES = {'case1_real': 567, 'case2_real': 1021}
for cfg in sorted(glob.glob(os.path.join(OUT, 'case*_real' if UNIT == 'case' else 'ins_*'))):
    name = os.path.basename(cfg)
    if 'randomvec' in name or not glob.glob(os.path.join(cfg, 'runs', '*', 'history.tsv.gz')):
        continue
    if UNIT == 'case':
        ramp, ds = 'case', name.split('_')[0]
        os.environ.pop('NB_INSERT', None)
        os.environ.update({'NB_DATASET': ds, 'NB_DIM': '64' if ds == 'case1' else '16'})
    else:
        ramp, rep = name.split('_')[1], name.split('_')[2][1:]
        os.environ.update({'NB_DATASET': 'full', 'NB_DIM': '16', 'NB_INSERT': f'{ramp}:{rep}'})
    os.environ.update({'NB_INSERT_UNIT': 'date' if UNIT == 'case' else UNIT,
                       'NB_EMBEDDER': 'random', 'NB_MODELS': 'TransE', 'NB_OUT': os.path.join(os.environ.get('TMP', '.'), 'burst_tmp'),
                       'NB_BATCH': '20', 'NB_BASELINE': 'd80p'})
    g = {}
    for s in code[:upto + 1]:
        exec(s, g)
    st = g['DATA']['stream'] if 'DATA' in g else g['data']['stream']
    day = pd.to_datetime(st['timestamp'].astype(float), unit='s').dt.date.astype(str).to_numpy()
    rown = st['row_number'].to_numpy() if 'row_number' in st else None
    for h in glob.glob(os.path.join(cfg, 'runs', '*', 'history.tsv.gz')):
        t = pd.read_csv(h, sep='\t')
        if rown is not None:   # the rebuilt stream must give the same triple at each test
            ok = (rown[t['stream_index'].to_numpy() - 1] == t['row_number'].to_numpy()).mean()
            assert ok == 1.0, (name, h, ok)
        for _, r in t.iterrows():
            i = int(r['stream_index']); w = day[max(0, i - 250):i]
            _, c = np.unique(w, return_counts=True)
            rows.append({'config': name, 'run': os.path.basename(os.path.dirname(h)), 'stream_index': i, 'alarm': bool(r['alarm']),
                         'dates': len(c), 'top_date_share': c.max() / len(w), 'top2_share': np.sort(c)[-2:].sum() / len(w),
                         'after_change': (i > SWITCHES[name]) if ramp == 'case' else (ramp != 'none' and i > 2000)})
pd.DataFrame(rows).to_csv(CSV, index=False)
print('saved', CSV, len(rows))
