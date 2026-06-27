$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")

python main.py `
  --config_file configs/train_configs/hierarchical_eatd_config.yaml `
  --name eatd-hierarchical-epochs5 `
  --group hierarchical-eatd `
  --mode dryrun `
  --env reading-between-the-frames `
  --epochs 5 `
  --scheduler_args.end_epoch 5

