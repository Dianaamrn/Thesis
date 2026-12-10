"""Summary of the E3/E4 stream runs of 1 Dec 2026 (final_pipeline/output/e3/<config>/runs/<run>/).

Per run: alarms, alarms before / from the change (CASE2: stream triple 1,021; real order only), delay of the first
alarm from the change, tested batches, re-embeds, mean window outlier share before / from the change.
Per configuration (mean over the 10 model x composition runs): the same, and for random orders the alarms per run
(every one is a false alarm).

    python checks/e3_summary.py <folder with the config folders> [--switch 1021]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--switch', type=int, default=1021)
    a = ap.parse_args()
    rows = []
    for s in sorted(a.root.glob('*/runs/*/summary.json')):
        d = s.parent; cfg = d.parent.parent.name
        j = json.loads(s.read_text())
        read = lambda k: pd.read_csv(d / f'{k}.tsv.gz', sep='\t') if (d / f'{k}.tsv.gz').stat().st_size > 30 else pd.DataFrame()
        al, h = read('alarms'), read('history')
        idx = list(al['stream_index']) if len(al) else []
        shuffled = j.get('shuffle_stream_seed') is not None
        r = {'config': cfg, 'order': 'random' if shuffled else 'real', 'model': j['model'], 'composition': j['composition'],
             'rule': j['rule'], 'alarms': j['alarms'], 'tests': j['tested'], 'reembeds': j['reembeds'], 'minutes': j['minutes']}
        if not shuffled and a.switch:
            r['alarms_before'] = sum(i < a.switch for i in idx)
            r['alarms_after'] = sum(i >= a.switch for i in idx)
            after = [i - a.switch for i in idx if i >= a.switch]
            r['delay'] = min(after) if after else np.nan
            if len(h):
                pre = h['stream_index'] < a.switch
                r['share_before'] = round(float(h.loc[pre, 'window_outlier_share'].mean()), 3)
                r['share_after'] = round(float(h.loc[~pre, 'window_outlier_share'].mean()), 3)
                r['baseline_mean'] = round(float(h['baseline_outlier_rate'].mean()), 3)
        rows.append(r)
    t = pd.DataFrame(rows)
    out = a.root / 'e3_runs.csv'; t.to_csv(out, index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
    t['group'] = t['config'].str.replace(r'_(real|s\d)$', '', regex=True)
    real = t[t.order.eq('real')]
    if len(real):
        cols = [c for c in ['alarms', 'alarms_before', 'alarms_after', 'delay', 'share_before', 'share_after', 'baseline_mean', 'reembeds', 'minutes'] if c in real]
        print('== real order, mean over runs'); print(real.groupby('group')[cols].mean().round(2).to_string())
    rnd = t[t.order.eq('random')]
    if len(rnd):
        print('\n== random orders (every alarm is false): mean alarms per run, runs')
        print(rnd.groupby('group')['alarms'].agg(['mean', 'min', 'max', 'size']).round(2).to_string())
    print('\nsaved', out)


if __name__ == '__main__':
    main()
