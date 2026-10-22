# Model Weights

This directory is where the TargetCompass model checkpoints should be placed after downloading. 
There are two versions are TargetCompass that can be downloaded - a version trained on soft-label data, and a version separately trained on hard-label data (strongest performance on the test set).

## Download

Model weights and training data are hosted on **PNNL DataHub**:

> **URL:** https://data.pnnl.gov (TODO: update with exact dataset URL once published)

Download `target-compass-hard-label.ckpt` and place it in this directory:

```bash
# From the repository root:
mkdir -p weights/
# Download from PNNL DataHub and move here:
mv ~/Downloads/target-compass-hard-label.ckpt weights/
```

## Checkpoint Format

The checkpoint is a PyTorch dict with key `model_state_dict` containing the full
`SeqSMILESWrapper` state dict (ESM-2 + LoRA + ChemBERTa + cross-attention + MLP head).

- **File size:** ~3.3 GB
- **Architecture:** ESM-2 650M (LoRA r=8, α=32) + ChemBERTa-zinc-base + TransformerDecoder

## Usage

```bash
python inference/inference.py --checkpoint weights/target-compass-hard-label.ckpt --input data.csv
```

If no `--checkpoint` is specified, the inference script looks for `weights/target-compass-hard-label.ckpt` by default.
