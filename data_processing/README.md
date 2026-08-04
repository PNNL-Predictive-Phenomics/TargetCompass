# Data Processing Pipeline

This directory contains the scripts used to prepare training data for the PISA model.
The pipeline transforms raw protein–compound interaction data from multiple public
databases into the final train/val/test Parquet splits consumed by the model.

## Pipeline Overview

```
Raw Sources (STITCH, TTD, DUD-E, MUV, Docking negatives)
    │
    ▼
┌────────────────────────────────┐
│ 1. canonicalize_smiles.py      │  RDKit canonical SMILES
└────────────────────────────────┘
    │
    ▼
┌────────────────────────────────┐
│ 2. build_training_set.py       │  Harmonize → Dedup → Split → Filter
└────────────────────────────────┘
    │
    ▼
  train.parquet / valid.parquet / test.parquet
    │
    ▼ (optional, for stringent evaluation)
┌────────────────────────────────┐
│ 3. make_coldstart_test.py      │  Double anti-join (zero entity overlap)
└────────────────────────────────┘
    │
    ▼
  test_coldstart.parquet
```

## Scripts

### 1. `canonicalize_smiles.py`

Standardizes SMILES representations across heterogeneous data sources using RDKit.

- **Method:** `Chem.MolFromSmiles` → `Chem.MolToSmiles(mol, canonical=True)`
- **Handles:** Unparseable SMILES (dropped or saved separately via `--failed`)
- **Dependency:** `rdkit`

```bash
python data_processing/canonicalize_smiles.py \
    --input data/raw/stitch_direct.parquet \
    --output data/processed/stitch_canonical.parquet \
    --smiles-col smiles
```

### 2. `build_training_set.py`

End-to-end assembly of the training set from canonicalized sources.

**Stages:**
1. **Harmonize** — Load multiple source files via a YAML manifest (or a single
   pre-concatenated file), rename columns to the standard schema
   (`smiles`, `sequence`, `data_src`, `target_type`).
2. **Deduplicate** — Remove duplicate `(smiles, sequence)` pairs.
3. **Cold-start split** — Alternating grouped sampling of unique entities
   (proteins, then compounds) to produce train/val/test splits with minimal
   entity overlap between partitions (seed: `39201212014`).
4. **Length filter** — Remove sequences > 1024 amino acids and SMILES > 512
   ChemBERTa tokens.

```bash
# Using a manifest file
python data_processing/build_training_set.py \
    --manifest data/manifest.yaml \
    --output-dir data/splits/

# Using a pre-concatenated file
python data_processing/build_training_set.py \
    --input data/all_pairs_canonical.parquet \
    --output-dir data/splits/ \
    --seed 39201212014
```

**Manifest format** (YAML):
```yaml
sources:
  - path: data/processed/stitch_direct_canonical.parquet
    data_src: "STITCH (Direct)"
    target_type: Positive
  - path: data/processed/dude_canonical.csv
    data_src: DUD-E
    target_type: Negative
    smiles_col: SMILES          # optional column rename
    sequence_col: "PDB sequence" # optional column rename
```

### 3. `make_coldstart_test.py`

Post-hoc stringency filter that removes any test pairs whose protein **or**
compound appears in the training set (double anti-join). Produces the
"cold-start" evaluation set where the model must generalize to completely
unseen entities.

```bash
python data_processing/make_coldstart_test.py \
    --train data/splits/train.parquet \
    --test  data/splits/test.parquet \
    --output data/splits/test_coldstart.parquet
```

### 4. `dataset_stats.py`

Utility for computing summary statistics on the processed splits (entity counts,
overlap analysis, class balance).

## Expected Output Schema

All output Parquet files contain:

| Column | Type | Description |
|--------|------|-------------|
| `smiles` | String | RDKit canonical SMILES |
| `sequence` | String | Protein amino acid sequence |
| `data_src` | String | Source database identifier |
| `target_type` | String | "Positive" or "Negative" |

## Key Parameters (matching manuscript)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Random seed | `39201212014` | Reproducibility |
| Max sequence length | 1024 aa | ESM-2 context window |
| Max SMILES tokens | 512 | ChemBERTa tokenizer limit |
| Test proportion | 10% | Standard ML practice |
| Split method | Grouped cold-start (Scheme 2) | Minimize entity leakage |

## Dependencies

- `polars` — DataFrame operations
- `rdkit` — SMILES canonicalization (Step 1)
- `transformers` — ChemBERTa tokenizer for token-length filtering (Step 2)
- `pyyaml` — Manifest loading (Step 2, optional)
