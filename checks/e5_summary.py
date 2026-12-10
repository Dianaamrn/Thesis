"""Summary of the 7 Dec runs (final_pipeline/output_e5/<config>/runs/<run>/): counting baseline and inserted drift.

    python checks/e5_summary.py <folder with the config folders>
Per run: scorer, dataset/insert, order, alarms, alarm positions, the change (switch) and the delay of the first alarm after it.
"""
import json
import sys
from pathlib import Path

import pandas as pd

SWITCH = {'case1': 567, 'case2': 1021}


def main():
    root = Path(sys.argv[1]); rows = []
    for s in sorted(root.glob('*/runs/*/summary.json')):
        j = json.loads(s.read_text()); cfg = s.parent.parent.parent.name
        f = s.parent / 'alarms.tsv.gz'
        try:
            a = list(pd.read_csv(f, sep='	')['stream_index'])
        except pd.errors.EmptyDataError:
            a = []
        shuffled = j.get('shuffle_stream_seed') is not None
        sw = j.get('switch') if j.get('insert') else (None if shuffled else SWITCH.get(cfg.split('_')[0]))
        after = [x - sw for x in a if sw and x >= sw]
        rows.append({'config': cfg, 'scorer': j.get('scorer', 'svm'), 'insert': j.get('insert'), 'order': 'random' if shuffled else 'real',
                     'model': j['model'], 'composition': j['composition'], 'alarms': j['alarms'], 'tested': j['tested'],
                     'switch': sw, 'before': sum(x < sw for x in a) if sw else None, 'found': bool(after) if sw else None,
                     'delay': min(after) if after else None, 'positions': ' '.join(map(str, a)), 'minutes': j['minutes']})
    t = pd.DataFrame(rows); t.to_csv(root / 'e5_runs.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 400, 'display.max_colwidth', 80)
    print(t.drop(columns=['minutes']).to_string())


if __name__ == '__main__':
    main()
