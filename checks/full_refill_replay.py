"""Replay the post-alarm phase with fixed full-data TransE vectors.

Run on the experiment server from the project root:
    python checks/full_refill_replay.py > refill_replay.csv

Modes reproduce the original and held-out baseline policies. In the third mode
the SVM fit, scored rows, and calibration sample size match the held-out mode
at a common reset, but its baseline uses the training half. After different
alarm times the policies naturally have different training histories.
"""
import csv
import sys
from statistics import NormalDist

import numpy as np

import full_bench_check as bench


W = 250
REFILL = 225
Z = NormalDist().inv_cdf(1 - 0.025 / 2)
MODES = ("original", "held_out", "matched_training")


def alarms(x, mode):
    end = W
    resets = 0
    events = []
    while end < len(x):
        ref = x[end - W:end]
        eligible = np.ones(W, dtype=bool)
        if mode == "original":
            train = ref
            baseline_rows = ref
        else:
            split = np.random.default_rng(42 + resets).permutation(W)
            fit, cal = np.split(split, 2)
            train = ref[fit]
            baseline_rows = ref[cal] if mode == "held_out" else train
            eligible[fit] = False

        _, scaler, svm = bench.fit_ocsvm(train)

        def flags(rows):
            return svm.predict(scaler.transform(rows)) == -1

        base = flags(baseline_rows).mean()
        window = flags(ref) & eligible
        fired = False
        for pos in range(end, len(x), 512):
            arrivals = flags(x[pos:pos + 512])
            scores = np.concatenate((window, arrivals))
            mask = np.concatenate((eligible, np.ones(len(arrivals), dtype=bool)))
            sums = np.concatenate(([0], np.cumsum(scores)))
            sizes = np.concatenate(([0], np.cumsum(mask)))
            counts = sizes[W + 1:] - sizes[1:-W]
            shares = (sums[W + 1:] - sums[1:-W]) / counts
            hits = np.flatnonzero(abs(shares - base) > Z / np.sqrt(2 * counts))
            if len(hits):
                alarm_pos = pos + int(hits[0]) + 1
                events.append(alarm_pos)
                # ref at the next iteration = last 25 before/at alarm + 225 new.
                end = alarm_pos + REFILL
                resets += 1
                fired = True
                break
            window = scores[-W:]
            eligible = mask[-W:]
        if not fired:
            break
    return events


def main():
    start, _, stream = bench.load_full()
    emb = bench.load_embedding("TransE", "saved", start)
    stream = stream[bench.scorable(stream, emb)].reset_index(drop=True)
    cancer = stream["object"].map(bench.cancer_labeller()).to_numpy(dtype=bool)
    assert (len(stream), cancer.sum()) == (8755, 2813)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["composition", "mode", "scenario", "seed", "stream_rows",
                     "prefix_rows", "alarms", "alarms_first_250_after_prefix",
                     "first_delay_after_prefix", "alarm_positions"])
    for comp in bench.COMPOSITIONS:
        features = bench.features(stream, emb, comp)

        def run(order, scenario, seed, prefix):
            for mode in MODES:
                events = alarms(features[order], mode)
                delays = [t - prefix for t in events if t > prefix] if prefix else []
                writer.writerow([comp, mode, scenario, seed, len(order), prefix, len(events),
                                 sum(d <= W for d in delays) if prefix else "",
                                 min(delays, default=""), " ".join(map(str, events))])

        for seed in (1, 2, 3):
            order = np.random.default_rng(seed).permutation(len(features))
            run(order, "shuffled_full_pool", seed, 0)
        # At the same stream position, compare switching to cancer with continuing
        # non-cancer. Both streams share their first 2,000 rows exactly within seed.
        for seed in range(30):
            rng = np.random.default_rng(13000 + seed)
            noncancer = rng.permutation(np.flatnonzero(~cancer))
            switch = rng.permutation(np.flatnonzero(cancer))[:750]
            run(noncancer[:2750], "continue_noncancer", seed, 2000)
            run(np.r_[noncancer[:2000], switch], "switch_to_cancer", seed, 2000)


if __name__ == "__main__":
    main()

