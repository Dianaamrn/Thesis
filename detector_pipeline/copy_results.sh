#!/usr/bin/env bash
# copy the results of 3 Dec from the server's memory-backed folder to results/2026-12-03_detector_pipeline (not the embeddings)
[ -f "$(dirname "$0")/../.server.env" ] && . "$(dirname "$0")/../.server.env"   # THESIS_SERVER, THESIS_WORK (local, not in git)
H=${THESIS_SERVER:?set THESIS_SERVER in .server.env}; R=${THESIS_WORK:?set THESIS_WORK in .server.env}
cd "$(dirname "$0")/.." && mkdir -p results/2026-12-03_detector_pipeline && cd results/2026-12-03_detector_pipeline
ssh -o BatchMode=yes $H "cd $R && tar czf - --exclude='*state.pkl' new.log old_case1.log \$(ls hier.log extra.log clones.log 2>/dev/null) detector_pipeline/output \$(ls -d detector_pipeline/executed 2>/dev/null) final_pipeline/output \$(ls -d final_pipeline/output_hierarchy 2>/dev/null)" | tar xzf -
