#!/usr/bin/env bash
# Three R1 (sphere k = 1) runs with Antoine's settings (unscaled), on Diana's PC CPU, in parallel.
# Same command as antoine_settings_grid.ipynb builds; results go to antoine_grid/runs/ and are copied to the server.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
for m in TransH DistMult RotatE; do
  name="full__${m}__hadamard__R1_sphere__antoine_unscaled"
  mkdir -p "antoine_grid/runs/$name"
  python phase1/drift_sphere.py --dataset full --model "$m" --composition hadamard --preset antoine --version v1 \
    --retrain-policy sphere --sphere-k 1.0 --device cpu --out-dir antoine_grid/runs --run-name "$name" \
    --no-drift-windows --standardize no --gamma 0.5 > "antoine_grid/runs/$name/run.log" 2>&1 &
done
wait
echo PC_R1_DONE
