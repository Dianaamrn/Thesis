#!/usr/bin/env bash
# copy the 11 Dec results (no embeddings) from the server's memory-backed folder to results/2026-12-11_e13
[ -f "$(dirname "$0")/../.server.env" ] && . "$(dirname "$0")/../.server.env"   # THESIS_SERVER, THESIS_WORK (local, not in git)
H=${THESIS_SERVER:?set THESIS_SERVER in .server.env}; R=${THESIS_WORK:?set THESIS_WORK in .server.env}
cd "$(dirname "$0")/.." && mkdir -p results/2026-12-11_e13 && cd results/2026-12-11_e13
ssh -o BatchMode=yes $H "cd $R && tar czf - --exclude='*state.pkl' --exclude='_nb' \$(ls e13.log) final_pipeline/output_e13" | tar xzf -
