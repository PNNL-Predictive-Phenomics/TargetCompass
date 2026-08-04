# BioSNAP Benchmark

Utilities for evaluating PISA on the [BioSNAP](https://snap.stanford.edu/biodata/) protein–compound interaction benchmark.

## Data Source

Download the BioSNAP DTI dataset from:
- https://github.com/kexinhuang12345/MolTrans (processed splits)
- https://snap.stanford.edu/biodata/ (original)

Expected files: `train.csv`, `test.csv`, `val.csv` with columns: `SMILES`, `Protein`, `Y`

## Workflow

```bash
# 1. Convert BioSNAP CSVs to PISA Parquet format
python biosnap/convert_to_parquet.py convert \
    --input-dir biosnap/original \
    --output-dir biosnap/converted

# 2. (Optional) Relabel the data_src column after filtering
python biosnap/convert_to_parquet.py relabel \
    --input-dir biosnap/converted \
    --output-dir biosnap/relabeled \
    --new-value BioSNAP

# 3. Train/evaluate PISA on BioSNAP
torchrun --nproc_per_node=<N_GPUS> pisa/train/train_ddp.py \
    --data_dir biosnap/converted \
    --batch_size 8 --lr 5.5e-5 --epochs 10 --max_seq_len 1024
```
