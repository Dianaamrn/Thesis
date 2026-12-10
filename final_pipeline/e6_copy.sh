#!/usr/bin/env bash
# copy the 8 Dec results (no embeddings) from the server's memory-backed folder to results/2026-12-08_e6
[ -f "$(dirname "$0")/../.server.env" ] && . "$(dirname "$0")/../.server.env"   # THESIS_SERVER, THESIS_WORK (local, not in git)
H=${THESIS_SERVER:?set THESIS_SERVER in .server.env}; R=${THESIS_WORK:?set THESIS_WORK in .server.env}
cd "$(dirname "$0")/.." && mkdir -p results/2026-12-08_e6 && cd results/2026-12-08_e6
ssh -o BatchMode=yes $H "cd $R && tar czf - --exclude='*state.pkl' --exclude='_nb' \$(ls e6.log) final_pipeline/output_e6" | tar xzf -
