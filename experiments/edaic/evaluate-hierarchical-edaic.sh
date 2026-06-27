#!/bin/bash
set -e
cd "$(dirname "$0")/../.."

python evaluate.py \
  --eval_config configs/eval_configs/eval_edaic_val_config.yaml \
  --output_dir hierarchical-edaic \
  --checkpoint_kind best \
  --name edaic-hierarchical-epochs5 \
  --group hierarchical-edaic \
  --env reading-between-the-frames \
  --n_temporal_windows 1 \
  --seconds_per_window 6 \
  --batch_size 6
