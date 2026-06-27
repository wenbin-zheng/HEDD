# From Transient Emotion to Stable Traits: A Hierarchical Evidence-Based Framework for Multimodal Depression Detection

This repository implements hierarchical multimodal depression detection with transient emotion snapshots (TES), stable depressive traits (SDT), and evidence-based reasoning (EBR).

## Requirements

All experiments are implemented with PyTorch and tested on one NVIDIA GeForce RTX 4090 Ti GPU. We recommend the following package versions:

- Python=3.12.7
- PyTorch=2.2.2
- Transformers=4.41.2

Install the remaining packages with:

```bash
pip install -r requirements.txt
```

## Dataset

The EATD and E-DAIC-WOZ depression datasets are used in this project.

EATD-Corpus does not currently provide a separate application-form URL. Contact its maintainers through the official project page when authorization is required.

The E-DAIC depression datasets was utilized in this thesis. Here is the official link, where you can send a request and receive your own username and password to access the database.
Set the dataset paths in `configs/env_config.yaml`. Datasets and pretrained BERT weights are not included in this repository.

## Training

- **EATD**

```bash
cd experiments/
bash ./eatd/train-hierarchical-eatd.sh
```

- **E-DAIC-WOZ**

```bash
cd experiments/
bash ./edaic/train-hierarchical-edaic.sh
```

## Evaluation

Validation is performed automatically after every training epoch. Standalone E-DAIC-WOZ evaluation can be run with:

```bash
cd experiments/
bash ./edaic/evaluate-hierarchical-edaic.sh
```

## License

See [LICENSE](LICENSE) before publicly distributing this modified research code.
