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
python biosnap/convert_to_parquet.py \
    --input-dir biosnap/original \
    --output-dir biosnap/converted

# 2. (Optional) Relabel data_src column after filtering
python biosnap/update_data_src.py \
    --input-dir biosnap/converted \
    --output-dir biosnap/relabeled \
    --new-value bioSNAP

# 3. Train/evaluate PISA on BioSNAP
sbatch src/train_biosnap.sh
```
