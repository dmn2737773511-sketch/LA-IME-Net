# PeriECG-RiskNet

Upload-ready research code package for a reduced-lead perioperative ECG risk-stratification framework based on **LA-IME-Net** (**Lead-Aware Inception-Mamba Expert Network**).

## Core model
LA-IME-Net integrates lead-aware representation weighting, heterogeneous multi-expert ECG encoding, expert-gating fusion, calibrated 13-class risk output and entropy-based uncertainty estimation.

## Input
Default 7-lead ECG input: `I, II, III, aVR, aVL, aVF, V1`. Expected NPZ input shape: `(N, 7, T)`.

## Rhythm classes
`NORM, AFIB, AFLT, BIGU, PACE, PSVT, SARRH, SBRAD, SR, STACH, SVARR, SVTAC, TRIGU`

## Install
```bash
pip install -r requirements.txt
```

## Quick test
```bash
python examples/quickstart_inference.py
```

## Train demo
```bash
python scripts/train.py --train_npz data/sample/sample_input.npz --val_npz data/sample/sample_input.npz --epochs 1
```

## External inference
```bash
python scripts/infer_external.py --input_npz data/sample/sample_input.npz --checkpoint outputs/demo_checkpoint.pth --out_npz outputs/external_predictions.npz --out_xlsx outputs/external_predictions.xlsx
```

## Clinical-use note
This repository is for research and decision-support development only. It is not a standalone diagnostic device and should not be used for autonomous clinical decision-making.
