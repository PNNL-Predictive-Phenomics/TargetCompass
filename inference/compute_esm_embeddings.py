#!/usr/bin/env python
"""
Compute ESM-2 CLS-token embeddings for all unique proteins in the PISA
train/valid/test splits.

Design
------
The training splits contain millions of protein-compound *pairs*, but only tens
of thousands of *unique* protein sequences (the same protein appears in many
pairs). To avoid redundant compute, this script:

  1. Reads train/valid/test parquet files with Polars.
  2. Collects the UNION of unique sequences across all three splits.
  3. Truncates sequences to `--max_seq_len` (matching the model / dataloader).
  4. Runs the BASE pretrained ESM-2 encoder (no LoRA) in eval mode.
  5. Extracts the CLS-token embedding (last_hidden_state[:, 0, :]) -> 1280-d.
  6. Saves a deduplicated embedding matrix plus an index that maps each row
     back to its sequence, so any split can be reconstructed with a join on
     the `sequence` column.

Outputs (in --output_dir)
-------------------------
  embeddings.npy      float32 array, shape [N_unique, hidden_dim]
  sequences.parquet   columns: row_idx, sequence, seq_len  (row_idx aligns
                      with the rows of embeddings.npy)
  meta.json           run metadata (model, pooling, max_seq_len, weights, ...)

Usage
-----
  # Full run (cluster / local)
  python inference/compute_esm_embeddings.py \
      --data_dir data/processed/training/scheme2_2025-07-16 \
      --output_dir data/processed/embeddings/esm2_t33_650M_cls \
      --batch_size 32 --max_seq_len 1024

  # Quick local smoke test on a handful of sequences
  python inference/compute_esm_embeddings.py --limit 16 --batch_size 4
"""

import argparse
import json
import logging
import os
from datetime import datetime

import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, EsmModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(
        description="Compute ESM-2 CLS-token embeddings for unique PISA proteins."
    )
    p.add_argument(
        "--data_dir",
        default="data/processed/training/scheme2_2025-07-16",
        help="Directory containing train.parquet, valid.parquet, test.parquet.",
    )
    p.add_argument(
        "--output_dir",
        default="data/processed/embeddings/esm2_t33_650M_cls",
        help="Directory to write embeddings.npy, sequences.parquet, meta.json.",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid", "test"],
        help="Split basenames (without .parquet) to pull unique sequences from.",
    )
    p.add_argument(
        "--model_name",
        default="facebook/esm2_t33_650M_UR50D",
        help="HuggingFace ESM-2 model id (base pretrained weights).",
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument(
        "--max_seq_len",
        type=int,
        default=1024,
        help="Truncate sequences longer than this many residues.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="If set, only embed the first N unique sequences (for smoke tests).",
    )
    p.add_argument(
        "--device",
        default=None,
        help="Force device: 'cuda', 'mps', or 'cpu'. Default: auto-detect.",
    )
    return p.parse_args()


def select_device(requested: str | None) -> torch.device:
    if requested is not None:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collect_unique_sequences(data_dir, splits, max_seq_len):
    """Return a sorted list of unique sequences (truncated) across all splits."""
    seqs = set()
    for split in splits:
        path = os.path.join(data_dir, f"{split}.parquet")
        if not os.path.exists(path):
            logger.warning("Split file not found, skipping: %s", path)
            continue
        df = pl.read_parquet(path, columns=["sequence"])
        n_rows = df.shape[0]
        split_seqs = df["sequence"].unique().to_list()
        logger.info(
            "%-6s rows=%d unique_sequences=%d", split, n_rows, len(split_seqs)
        )
        seqs.update(split_seqs)

    # Truncate to max length, then re-dedupe (two seqs may collapse after truncation)
    truncated = {s[:max_seq_len] for s in seqs if s is not None}
    # Deterministic ordering; sort by length so batches are padding-efficient
    ordered = sorted(truncated, key=lambda s: (len(s), s))
    logger.info(
        "Total unique sequences across splits (post-truncation): %d", len(ordered)
    )
    return ordered


@torch.no_grad()
def embed_sequences(sequences, model, tokenizer, device, batch_size, max_seq_len):
    """Run ESM-2 and return a float32 array of CLS embeddings [N, hidden_dim]."""
    all_embeddings = []
    n = len(sequences)
    for start in range(0, n, batch_size):
        batch = sequences[start : start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len + 2,  # +2 for <cls> and <eos> special tokens
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        outputs = model(**inputs)
        # CLS token is the first position of the last hidden state.
        cls = outputs.last_hidden_state[:, 0, :]
        all_embeddings.append(cls.float().cpu().numpy())

        done = min(start + batch_size, n)
        if start % (batch_size * 20) == 0 or done == n:
            logger.info("Embedded %d / %d sequences", done, n)

    return np.concatenate(all_embeddings, axis=0)


def main():
    args = parse_args()
    device = select_device(args.device)
    logger.info("Using device: %s", device)

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Gather unique sequences
    sequences = collect_unique_sequences(args.data_dir, args.splits, args.max_seq_len)
    if args.limit is not None:
        sequences = sequences[: args.limit]
        logger.info("Limiting to first %d sequences (smoke test).", len(sequences))

    if not sequences:
        raise RuntimeError("No sequences found. Check --data_dir and --splits.")

    # 2. Load base pretrained ESM-2 (no LoRA), eval mode
    logger.info("Loading model: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = EsmModel.from_pretrained(args.model_name)
    model.to(device)
    model.eval()
    hidden_dim = model.config.hidden_size
    logger.info("Model loaded. hidden_size=%d", hidden_dim)

    # 3. Compute embeddings
    embeddings = embed_sequences(
        sequences, model, tokenizer, device, args.batch_size, args.max_seq_len
    )
    assert embeddings.shape[0] == len(sequences)
    logger.info("Final embedding matrix shape: %s", embeddings.shape)

    # 4. Save outputs
    emb_path = os.path.join(args.output_dir, "embeddings.npy")
    np.save(emb_path, embeddings.astype(np.float32))
    logger.info("Saved embeddings -> %s", emb_path)

    index_df = pl.DataFrame(
        {
            "row_idx": list(range(len(sequences))),
            "sequence": sequences,
            "seq_len": [len(s) for s in sequences],
        }
    )
    index_path = os.path.join(args.output_dir, "sequences.parquet")
    index_df.write_parquet(index_path)
    logger.info("Saved sequence index -> %s", index_path)

    meta = {
        "model_name": args.model_name,
        "weights": "base_pretrained",
        "pooling": "cls",
        "hidden_dim": int(hidden_dim),
        "max_seq_len": args.max_seq_len,
        "n_sequences": len(sequences),
        "splits": args.splits,
        "data_dir": args.data_dir,
        "batch_size": args.batch_size,
        "device": str(device),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path = os.path.join(args.output_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info("Saved metadata -> %s", meta_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
