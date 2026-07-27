#!/usr/bin/env python
"""
PISA HPC Inference Script
==========================
Run protein-small molecule interaction predictions on HPC (H100 GPU).
Standalone — no MLflow dependency. Takes a direct checkpoint path.

Usage:
    python inference_hpc.py \
        --input /path/to/data.parquet \
        --output /path/to/results.parquet \
        --checkpoint /path/to/best_model.ckpt \
        --batch_size 32

Environment:
    conda activate pisa_test

Author: PISA Team
"""

import re
import os
import sys
import argparse
import time
from pathlib import Path

# ─── Path Setup ──────────────────────────────────────────────────────────────
# If running from the inference/ directory, resolve pisa package from parent
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_PISA_PKG_DIR = str(_PROJECT_ROOT / "pisa")
if _PISA_PKG_DIR not in sys.path:
    sys.path.insert(0, _PISA_PKG_DIR)

# Also check PYTHONPATH-based resolution (HPC sets PYTHONPATH=/qfs/projects/pisa/pisa)
# This ensures it works in both local and HPC contexts.

# Suppress noisy HuggingFace warnings
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("pisa.modeling.sequence_model").setLevel(logging.WARNING)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from pisa.modeling.sequence_model import load_sequence_model
from pisa.modeling.chem_model import load_smiles_model
from pisa.modeling.combination import SeqSMILESWrapper

from peft import get_peft_model, LoraConfig

from tqdm import tqdm
import polars as pl


# ─── Dataset ─────────────────────────────────────────────────────────────────

class InferenceDataset(Dataset):
    """Simple dataset that serves SMILES and sequences by index."""

    def __init__(self, smiles_list, sequence_list):
        assert len(smiles_list) == len(sequence_list)
        self.smiles_list = smiles_list
        self.sequence_list = sequence_list

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        return {
            "smiles": self.smiles_list[idx],
            "sequence": self.sequence_list[idx],
        }


# ─── Model Loading ───────────────────────────────────────────────────────────

def load_model(checkpoint_path, device):
    """Load PISA model from a direct checkpoint path."""
    print(f"\n{'─'*70}")
    print(f"  Loading PISA model")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Device: {device}")
    print(f"{'─'*70}\n")

    print("  [1/5] Loading ESM-2 protein language model...")
    protein_model, protein_tokenizer = load_sequence_model("esm2_t33_650M_UR50D")

    print("  [2/5] Loading ChemBERTa compound model...")
    chem_model, chem_tokenizer = load_smiles_model()

    print("  [3/5] Applying LoRA adapters...")
    peft_config = LoraConfig(
        target_modules='all-linear',
        inference_mode=True,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
    )
    protein_model = get_peft_model(protein_model, peft_config)

    print("  [4/5] Building PISA architecture...")
    full_model = SeqSMILESWrapper(
        smiles_model=chem_model,
        sequence_model=protein_model,
        classification_dim=2,
        sequence_emb_dim=1280,
        smiles_emb_dim=767,
        shared_dim=768,
    )

    print("  [5/5] Loading trained weights...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_state_dict = {
        re.sub(r"^module\.", "", key): value
        for key, value in ckpt["model_state_dict"].items()
    }
    full_model.load_state_dict(model_state_dict)

    # Merge LoRA for faster inference
    full_model.sequence_model = full_model.sequence_model.merge_and_unload()

    full_model.to(device)
    full_model.eval()

    print(f"\n  ✓ Model loaded successfully!\n")
    return full_model, chem_tokenizer, protein_tokenizer


# ─── Inference ────────────────────────────────────────────────────────────────

def run_inference(model, chem_tokenizer, protein_tokenizer, smiles_list, sequence_list, device, batch_size=32):
    """Run batched inference, return list of interaction probabilities."""
    dataset = InferenceDataset(smiles_list, sequence_list)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    all_probs = []
    pbar = tqdm(dataloader, desc="  Inference", unit="batch", total=len(dataloader))

    for batch in pbar:
        smiles_inputs = chem_tokenizer(batch["smiles"], return_tensors="pt", padding=True).to(device)
        sequence_inputs = protein_tokenizer(
            batch["sequence"], return_tensors="pt", padding=True, truncation=True, max_length=1024
        ).to(device)
        sequence_inputs = {k: v for k, v in sequence_inputs.items() if k in ["input_ids", "attention_mask"]}

        with torch.inference_mode():
            out = model(smiles_inputs, sequence_inputs)

        probs = nn.functional.softmax(out["logits"], dim=-1)
        all_probs.extend(probs[:, 1].detach().cpu().tolist())

        del probs, out
        torch.cuda.empty_cache()

    return all_probs


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="PISA HPC Inference: Score protein-compound pairs on GPU.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python inference_hpc.py \\
      --input /qfs/projects/pisa/pisa/data/processed/proteomes/ohsu_compounds_human_proteome_minimal_with_probs.parquet \\
      --output /vast/projects/pisa/results/ohsu_inference_results.parquet \\
      --checkpoint /vast/projects/pisa/pisa/mlruns/214146516122887767/1bb2006e85a2470b8b000ce40e743f04/artifacts/best_ckpt/best_model.ckpt \\
      --batch_size 32
        """,
    )

    parser.add_argument("--input", type=str, required=True,
                        help="Path to input parquet file (must have 'smiles' and 'sequence' columns)")
    parser.add_argument("--output", type=str, required=True,
                        help="Path for output file (parquet or csv, determined by extension)")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.ckpt)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size (default: 32, increase for H100)")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"],
                        help="Force device (default: auto-detect)")

    args = parser.parse_args()

    # ── Validate inputs ──
    if not os.path.exists(args.input):
        print(f"✗ Input file not found: {args.input}")
        sys.exit(1)
    if not os.path.exists(args.checkpoint):
        print(f"✗ Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    # ── Device ──
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  ✓ Using GPU: {gpu_name} ({gpu_mem:.0f} GB)")
    else:
        device = torch.device("cpu")
        print(f"  ⚠ No GPU detected, using CPU")

    # ── Load data ──
    print(f"\n  Reading input: {args.input}")
    df = pl.read_parquet(args.input)
    print(f"  Rows: {df.shape[0]:,}  |  Columns: {df.columns}")

    # Validate required columns
    if "smiles" not in df.columns:
        print(f"✗ Input file missing required column: 'smiles'")
        sys.exit(1)
    if "sequence" not in df.columns:
        print(f"✗ Input file missing required column: 'sequence'")
        sys.exit(1)

    smiles_list = df["smiles"].to_list()
    sequence_list = df["sequence"].to_list()

    # ── Load model ──
    model, chem_tokenizer, protein_tokenizer = load_model(args.checkpoint, device)

    # ── Run inference ──
    print(f"  Running inference on {len(smiles_list):,} pairs (batch_size={args.batch_size})")
    start_time = time.time()

    scores = run_inference(
        model, chem_tokenizer, protein_tokenizer,
        smiles_list, sequence_list,
        device, batch_size=args.batch_size,
    )

    elapsed = time.time() - start_time
    pairs_per_sec = len(scores) / elapsed

    print(f"\n  ✓ Inference complete!")
    print(f"    Time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"    Throughput: {pairs_per_sec:.1f} pairs/sec")

    # ── Save results ──
    # Add pisa_score column (preserves all original columns including any existing 'probs')
    df = df.with_columns(
        pl.Series(name="pisa_score", values=[round(s, 4) for s in scores]),
        pl.Series(name="pisa_prediction", values=["INTERACTS" if s >= 0.5 else "NO INTERACTION" for s in scores]),
    )

    output_ext = os.path.splitext(args.output)[1].lower()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    if output_ext == ".csv":
        df.write_csv(args.output)
    else:
        df.write_parquet(args.output)

    print(f"  ✓ Results saved to: {args.output}")
    print(f"    Total pairs: {len(scores):,}")
    print(f"    Predicted interactions: {sum(1 for s in scores if s >= 0.5):,}")
    print(f"    Predicted non-interactions: {sum(1 for s in scores if s < 0.5):,}")
    print()


if __name__ == "__main__":
    main()
