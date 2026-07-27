#!/usr/bin/env python
"""
Compute ChemBERTa CLS-token embeddings for all unique compounds (SMILES) in the
PISA train/valid/test splits.

Design
------
The training splits contain millions of protein-compound *pairs*, but far fewer
*unique* SMILES strings (the same compound appears in many pairs). To avoid
redundant compute, this script:

  1. Reads train/valid/test parquet files with Polars.
  2. Collects the UNION of unique SMILES across all three splits.
  3. Runs the BASE pretrained ChemBERTa *encoder* (RoBERTa body, no MLM head,
     no fine-tuning) in eval mode.
  4. Extracts the CLS-token embedding (last_hidden_state[:, 0, :]) -> 768-d.
     NOTE: this uses the encoder hidden state (a compact semantic representation
     of the molecule), NOT the MLM-head logits that live in vocabulary space.
     This mirrors the ESM-2 CLS embedding recipe for a clean, comparable
     cross-modality feature set.
  5. Saves a deduplicated embedding matrix plus an index that maps each row back
     to its SMILES string, so any split can be reconstructed with a join on the
     `smiles` column.

Outputs (in --output_dir)
-------------------------
  embeddings.npy   float32 array, shape [N_unique, hidden_dim]
  smiles.parquet   columns: row_idx, smiles, n_tokens  (row_idx aligns with the
                   rows of embeddings.npy)
  meta.json        run metadata (model, pooling, weights, ...)

Usage
-----
  # Full run (cluster / local)
  python inference/compute_chemberta_embeddings.py \
      --data_dir data/processed/training/scheme2_2025-07-16 \
      --output_dir data/processed/embeddings/chemberta_zinc_base_cls \
      --batch_size 64 --max_length 512

  # Quick local smoke test on a handful of SMILES
  python inference/compute_chemberta_embeddings.py --limit 16 --batch_size 4
"""

import argparse
import json
import logging
import os
from datetime import datetime

import numpy as np
import polars as pl
import torch
from transformers import AutoModel, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(
        description="Compute ChemBERTa CLS-token embeddings for unique PISA compounds."
    )
    p.add_argument(
        "--data_dir",
        default="data/processed/training/scheme2_2025-07-16",
        help="Directory containing train.parquet, valid.parquet, test.parquet.",
    )
    p.add_argument(
        "--output_dir",
        default="data/processed/embeddings/chemberta_zinc_base_cls",
        help="Directory to write embeddings.npy, smiles.parquet, meta.json.",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid", "test"],
        help="Split basenames (without .parquet) to pull unique SMILES from.",
    )
    p.add_argument(
        "--model_name",
        default="seyonec/ChemBERTa-zinc-base-v1",
        help="HuggingFace ChemBERTa model id (base pretrained weights).",
    )
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Max token length for SMILES (ChemBERTa RoBERTa max is 512).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="If set, only embed the first N unique SMILES (for smoke tests).",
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


def collect_unique_smiles(data_dir, splits):
    """Return a sorted list of unique SMILES strings across all splits."""
    smiles = set()
    for split in splits:
        path = os.path.join(data_dir, f"{split}.parquet")
        if not os.path.exists(path):
            logger.warning("Split file not found, skipping: %s", path)
            continue
        df = pl.read_parquet(path, columns=["smiles"])
        n_rows = df.shape[0]
        split_smiles = df["smiles"].unique().to_list()
        logger.info("%-6s rows=%d unique_smiles=%d", split, n_rows, len(split_smiles))
        smiles.update(s for s in split_smiles if s is not None)

    # Deterministic ordering; sort by length so batches are padding-efficient
    ordered = sorted(smiles, key=lambda s: (len(s), s))
    logger.info("Total unique SMILES across splits: %d", len(ordered))
    return ordered


@torch.no_grad()
def embed_smiles(smiles, model, tokenizer, device, batch_size, max_length):
    """Run ChemBERTa and return a float32 array of CLS embeddings [N, hidden_dim]
    plus a list of per-SMILES token counts (excluding padding)."""
    all_embeddings = []
    all_n_tokens = []
    n = len(smiles)
    for start in range(0, n, batch_size):
        batch = smiles[start : start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        # Real (non-padding) token counts before moving to device
        all_n_tokens.extend(inputs["attention_mask"].sum(dim=1).tolist())

        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        # CLS token is the first position of the encoder's last hidden state.
        cls = outputs.last_hidden_state[:, 0, :]
        all_embeddings.append(cls.float().cpu().numpy())

        done = min(start + batch_size, n)
        if start % (batch_size * 20) == 0 or done == n:
            logger.info("Embedded %d / %d SMILES", done, n)

    return np.concatenate(all_embeddings, axis=0), all_n_tokens


def main():
    args = parse_args()
    device = select_device(args.device)
    logger.info("Using device: %s", device)

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Gather unique SMILES
    smiles = collect_unique_smiles(args.data_dir, args.splits)
    if args.limit is not None:
        smiles = smiles[: args.limit]
        logger.info("Limiting to first %d SMILES (smoke test).", len(smiles))

    if not smiles:
        raise RuntimeError("No SMILES found. Check --data_dir and --splits.")

    # 2. Load base pretrained ChemBERTa encoder (no MLM head, no fine-tuning)
    logger.info("Loading model: %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name)
    model.to(device)
    model.eval()
    hidden_dim = model.config.hidden_size
    logger.info("Model loaded. hidden_size=%d", hidden_dim)

    # 3. Compute embeddings
    embeddings, n_tokens = embed_smiles(
        smiles, model, tokenizer, device, args.batch_size, args.max_length
    )
    assert embeddings.shape[0] == len(smiles)
    logger.info("Final embedding matrix shape: %s", embeddings.shape)

    # 4. Save outputs
    emb_path = os.path.join(args.output_dir, "embeddings.npy")
    np.save(emb_path, embeddings.astype(np.float32))
    logger.info("Saved embeddings -> %s", emb_path)

    index_df = pl.DataFrame(
        {
            "row_idx": list(range(len(smiles))),
            "smiles": smiles,
            "n_tokens": n_tokens,
        }
    )
    index_path = os.path.join(args.output_dir, "smiles.parquet")
    index_df.write_parquet(index_path)
    logger.info("Saved SMILES index -> %s", index_path)

    meta = {
        "model_name": args.model_name,
        "weights": "base_pretrained",
        "pooling": "cls",
        "representation": "encoder_last_hidden_state",
        "hidden_dim": int(hidden_dim),
        "max_length": args.max_length,
        "n_smiles": len(smiles),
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
