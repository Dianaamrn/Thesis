"""Where do the 40 full-data runs of the final pipeline alarm, and which rows / dates are shared by many runs?

Input: results/2026-11-25_full_final_alarms/<run>/alarms.tsv.gz (copied from the server, 25 Nov), the full data file
and data/mondo.obo (disease names). Output: results/2026-11-25_full_final_alarms/full_alarms.xlsx with sheets
  dates         one row per date with an alarm: runs alarming on it, triples on that date, a rough chance level, diseases
  rows          one row per stream triple with an alarm: runs alarming exactly there, file row, date, gene, disease
  triples_top   every stream triple of the 30 dates shared by the most runs (to look them up)
  alarms        every alarm of every run
  runs          alarms per run

"Expected by chance" (rough): if a run's alarms fell on stream triples uniformly at random, the number of the 40 runs
expected to have at least one alarm on a date with n triples is 40 * (1 - (1 - n / N)^k), with N stream triples and k
the mean number of alarms per run. It ignores the alarm rhythm (226+ triples between alarms), so it is a guide only.

    python checks/full_alarm_dates.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'phase1'))
import configs  # noqa: E402
import drift_sphere as ds  # noqa: E402

IN = ROOT / 'results' / '2026-11-25_full_final_alarms'


def mondo_names():
    names, cur = {}, None
    for line in (ROOT / 'data' / 'mondo.obo').read_text(encoding='utf-8', errors='ignore').splitlines():
        if line.startswith('id: MONDO:'):
            cur = line[4:].strip()
        elif line.startswith('name: ') and cur:
            names[cur] = line[6:].strip(); cur = None
    return names


def main():
    names = mondo_names()
    disease = lambda iri: names.get('MONDO:' + m.group(1), iri) if (m := re.search(r'MONDO_(\d+)', str(iri))) else str(iri).rsplit('/', 1)[-1]
    short = lambda iri: str(iri).rsplit('/', 1)[-1]

    d = configs.DATASETS['full']
    t = ds.load_temporal_triples(ROOT / 'data' / d['file'])
    _, _, st, _ = ds.build_initial_knowledge_graph(t, d['cutoff_year'], d['target_type'])
    st = st.reset_index(drop=True)
    st['stream_index'] = st.index + 1
    st['date'] = pd.to_datetime(pd.to_numeric(st['timestamp'], errors='coerce'), unit='s').dt.date
    st['gene'] = st['subject'].map(short)
    st['disease'] = st['object'].map(disease)

    parts = []
    for f in sorted(IN.glob('*/alarms.tsv.gz')):
        a = pd.read_csv(f, sep='\t')
        model, comp, rule = f.parent.name.split('__')
        parts.append(a.assign(run=f.parent.name, model=model, composition=comp, rule=rule))
    A = pd.concat(parts, ignore_index=True)
    A = A.merge(st[['stream_index', 'date', 'gene', 'disease']], on='stream_index', how='left')

    n, runs_total, k = len(st), A['run'].nunique(), A.groupby('run').size().mean()
    size = st.groupby('date').size()
    dz = st.groupby('date')['disease'].agg(lambda s: '; '.join(f'{x} ({c})' for x, c in s.value_counts().head(5).items()))
    dates = A.groupby('date').agg(runs_with_alarm=('run', 'nunique'), alarm_rows=('stream_index', 'nunique'),
                                  first_stream_triple=('stream_index', 'min'), last_stream_triple=('stream_index', 'max')).reset_index()
    dates['triples_on_date'] = dates['date'].map(size)
    dates['genes_on_date'] = dates['date'].map(st.groupby('date')['gene'].nunique())
    dates['expected_by_chance'] = (runs_total * (1 - (1 - dates['triples_on_date'] / n) ** k)).round(1)
    dates['times_chance'] = (dates['runs_with_alarm'] / dates['expected_by_chance']).round(2)
    dates['main_diseases_that_day'] = dates['date'].map(dz)
    dates = dates.sort_values(['runs_with_alarm', 'times_chance'], ascending=False)

    rows = A.groupby(['stream_index', 'row_number', 'date', 'gene', 'disease']).agg(
        runs=('run', 'nunique'), rules=('rule', lambda s: ', '.join(sorted(set(s)))),
        models=('model', lambda s: ', '.join(sorted(set(s))))).reset_index().sort_values('runs', ascending=False)

    top = dates.head(30)['date']
    triples_top = st[st['date'].isin(top)][['date', 'stream_index', 'row_number', 'gene', 'subject', 'disease', 'object']]
    triples_top = triples_top.assign(runs_with_alarm_on_date=triples_top['date'].map(dates.set_index('date')['runs_with_alarm']))
    triples_top = triples_top.sort_values(['runs_with_alarm_on_date', 'stream_index'], ascending=[False, True])

    per_run = A.groupby(['run', 'model', 'composition', 'rule']).size().rename('alarms').reset_index()
    alarms = A[['run', 'model', 'composition', 'rule', 'stream_index', 'row_number', 'date', 'gene', 'disease',
                'window_outlier_share', 'baseline_outlier_rate', 'reembedded', 'refitted']]

    out = IN / 'full_alarms.xlsx'
    with pd.ExcelWriter(out) as w:
        dates.to_excel(w, sheet_name='dates', index=False); rows.to_excel(w, sheet_name='rows', index=False)
        triples_top.to_excel(w, sheet_name='triples_top', index=False); alarms.to_excel(w, sheet_name='alarms', index=False)
        per_run.to_excel(w, sheet_name='runs', index=False)
    print(f'{runs_total} runs, {len(A)} alarms (mean {k:.1f} per run); {A.stream_index.nunique()} different stream triples; '
          f'{A.date.nunique()} different dates')
    print('\nstream triples shared by the most runs:\n' + rows.head(10).to_string(index=False))
    print('\ndates shared by the most runs:\n' + dates.head(15).drop(columns=['main_diseases_that_day']).to_string(index=False))
    print('\nwrote', out)


if __name__ == '__main__':
    main()
