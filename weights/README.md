# Model Weights

This directory is where PISA model checkpoints should be placed after downloading.

## Download

Model weights and training data are hosted on **PNNL DataHub**:

> **URL:** https://data.pnnl.gov (TODO: update with exact dataset URL once published)

Download `best_model.ckpt` and place it in this directory:

```bash
# From the repository root:
mkdir -p weights/
# Download from PNNL DataHub and move here:
mv ~/Downloads/best_model.ckpt weights/
```

## Checkpoint Format

The checkpoint is a PyTorch dict with key `model_state_dict` containing the full
`SeqSMILESWrapper` state dict (ESM-2 + LoRA + ChemBERTa + cross-attention + MLP head).

- **File size:** ~3.3 GB
- **Training run:** MLflow run ID `9876cfb8e53440b3a8e8eed193379a33`
- **Epoch:** 9 (validation loss 0.1100)
- **Architecture:** ESM-2 650M (LoRA r=8, α=32) + ChemBERTa-zinc-base + TransformerDecoder

## Usage

```bash
python inference/inference.py --checkpoint weights/best_model.ckpt --input data.csv
```

If no `--checkpoint` is specified, the inference script looks for `weights/best_model.ckpt` by default.
