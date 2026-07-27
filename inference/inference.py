#!/usr/bin/env python
"""
PISA Local Inference Script
============================
Run protein-small molecule interaction predictions locally on Apple Silicon (M-series) Macs.

Usage:
    Single pair:
        python inference.py --smiles "CCO" --sequence "MKTLLILAVL..."

    Batch (parquet or CSV input → CSV output):
        python inference.py --input examples/example_batch.csv --output predictions.csv

    With specific checkpoint:
        python inference.py --smiles "CCO" --sequence "MKTL..." --checkpoint soft_label_09

Environment:
    conda activate pisa

Author: PISA Team
"""

import re
import os
import argparse
import sys
from pathlib import Path

# ─── Path Setup ──────────────────────────────────────────────────────────────
# Resolve the project root (one level up from this script's directory)
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent

# Add the pisa package directory to Python path so imports resolve correctly
_PISA_PKG_DIR = str(_PROJECT_ROOT / "pisa")
if _PISA_PKG_DIR not in sys.path:
    sys.path.insert(0, _PISA_PKG_DIR)

# Suppress noisy HuggingFace warnings about unused weights (expected behavior)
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

# Optional imports for data handling
try:
    import polars as pl
except ImportError:
    pl = None

try:
    import pandas as pd
except ImportError:
    pd = None


# ─── Checkpoint Resolution ───────────────────────────────────────────────────

# Map shorthand names to checkpoint paths relative to project root
CHECKPOINT_ALIASES = {
    "hard_label": "model_checkpoints/hard_label/best_model.ckpt",
    "soft_label_09": "model_checkpoints/soft_label_09/best_model.ckpt",
}

DEFAULT_CHECKPOINT = "hard_label"


def resolve_checkpoint(checkpoint_arg):
    """Resolve a checkpoint argument to an absolute path.
    
    Accepts:
        - Alias names: "hard_label", "soft_label_09"
        - Relative paths (resolved from project root)
        - Absolute paths
    """
    # Check if it's an alias
    if checkpoint_arg in CHECKPOINT_ALIASES:
        return str(_PROJECT_ROOT / CHECKPOINT_ALIASES[checkpoint_arg])
    
    # Check if it's an absolute path
    if os.path.isabs(checkpoint_arg):
        return checkpoint_arg
    
    # Treat as relative to project root
    return str(_PROJECT_ROOT / checkpoint_arg)


# ─── Device Selection ────────────────────────────────────────────────────────

def get_device():
    """Select best available device: MPS (Apple Silicon) → CUDA → CPU."""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"✓ Using Apple Silicon GPU (MPS)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ Using CUDA GPU")
    else:
        device = torch.device("cpu")
        print(f"⚠ Using CPU (this will be slow for large batches)")
    return device


# ─── Simple Dataset for Batch Inference ──────────────────────────────────────

class InferenceDataset(Dataset):
    """Simple dataset for inference — just holds SMILES and sequences."""

    def __init__(self, smiles_list, sequence_list):
        assert len(smiles_list) == len(sequence_list), "SMILES and sequence lists must be same length"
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
    """
    Load the PISA model from a local checkpoint file.

    Args:
        checkpoint_path: Path to .ckpt file
        device: torch device to load onto

    Returns:
        tuple: (model, chem_tokenizer, protein_tokenizer)
    """
    print(f"\n{'─'*60}")
    print(f"Loading PISA model...")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Device: {device}")
    print(f"{'─'*60}\n")

    # 1. Load base models
    print("  [1/5] Loading ESM-2 protein language model...")
    protein_model, protein_tokenizer = load_sequence_model("esm2_t33_650M_UR50D")

    print("  [2/5] Loading ChemBERTa compound model...")
    chem_model, chem_tokenizer = load_smiles_model()

    # 2. Apply LoRA configuration (must match training config)
    print("  [3/5] Applying LoRA adapters...")
    peft_config = LoraConfig(
        target_modules='all-linear',
        inference_mode=True,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
    )
    protein_model = get_peft_model(protein_model, peft_config)

    # 3. Build full model wrapper
    print("  [4/5] Building PISA architecture...")
    full_model = SeqSMILESWrapper(
        smiles_model=chem_model,
        sequence_model=protein_model,
        classification_dim=2,
        sequence_emb_dim=1280,
        smiles_emb_dim=767,
        shared_dim=768,
    )

    # 4. Load checkpoint weights
    print("  [5/5] Loading trained weights from checkpoint...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_state_dict = {
        re.sub(r"^module\.", "", key): value
        for key, value in ckpt["model_state_dict"].items()
    }
    full_model.load_state_dict(model_state_dict)

    # Merge LoRA weights for faster inference
    full_model.sequence_model = full_model.sequence_model.merge_and_unload()

    # Move to device and set to eval mode
    full_model.to(device)
    full_model.eval()

    print(f"\n✓ Model loaded successfully!\n")
    return full_model, chem_tokenizer, protein_tokenizer


# ─── Inference Functions ─────────────────────────────────────────────────────

def predict_single(model, chem_tokenizer, protein_tokenizer, smiles, sequence, device):
    """
    Predict interaction probability for a single protein-compound pair.

    Args:
        model: Loaded PISA model
        chem_tokenizer: ChemBERTa tokenizer
        protein_tokenizer: ESM-2 tokenizer
        smiles: SMILES string for the compound
        sequence: Amino acid sequence for the protein
        device: torch device

    Returns:
        float: Probability of interaction (0 to 1)
    """
    smiles_inputs = chem_tokenizer(smiles, return_tensors="pt", padding=True).to(device)
    sequence_inputs = protein_tokenizer(
        sequence, return_tensors="pt", padding=True, truncation=True, max_length=1024
    ).to(device)
    sequence_inputs = {k: v for k, v in sequence_inputs.items() if k in ["input_ids", "attention_mask"]}

    with torch.inference_mode():
        out = model(smiles_inputs, sequence_inputs)

    probs = nn.functional.softmax(out["logits"], dim=-1)
    interaction_prob = probs[0, 1].item()

    return interaction_prob


def predict_batch(model, chem_tokenizer, protein_tokenizer, smiles_list, sequence_list, device, batch_size=4):
    """
    Predict interaction probabilities for a batch of protein-compound pairs.

    Args:
        model: Loaded PISA model
        chem_tokenizer: ChemBERTa tokenizer
        protein_tokenizer: ESM-2 tokenizer
        smiles_list: List of SMILES strings
        sequence_list: List of amino acid sequences
        device: torch device
        batch_size: Number of pairs per batch

    Returns:
        list[float]: Interaction probabilities
    """
    dataset = InferenceDataset(smiles_list, sequence_list)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_probs = []

    pbar = tqdm(dataloader, desc="Running inference", unit="batch", total=len(dataloader))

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
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return all_probs


# ─── I/O Helpers ─────────────────────────────────────────────────────────────

def read_input_file(filepath):
    """Read input file (parquet or CSV) and return smiles and sequence lists."""
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".parquet":
        if pl is None:
            raise ImportError("polars is required to read parquet files. Install with: pip install polars")
        df = pl.read_parquet(filepath)
        smiles_list = df["smiles"].to_list()
        sequence_list = df["sequence"].to_list()
        # Convert to pandas for CSV output later
        df_out = df.to_pandas() if pd is not None else None
    elif ext == ".csv":
        if pd is None:
            raise ImportError("pandas is required to read CSV files. Install with: pip install pandas")
        df_out = pd.read_csv(filepath)
        smiles_list = df_out["smiles"].tolist()
        sequence_list = df_out["sequence"].tolist()
    else:
        raise ValueError(f"Unsupported input format: {ext}. Use .parquet or .csv")

    return smiles_list, sequence_list, df_out


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="PISA: Predict protein-small molecule interactions locally.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single prediction (Aspirin + COX-2 fragment)
  python inference.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --sequence "MKTLLIFLAG..."

  # Batch prediction from CSV
  python inference.py --input examples/example_batch.csv --output predictions.csv

  # Use soft-label model instead of default hard-label
  python inference.py --input examples/example_batch.csv --output results.csv --checkpoint soft_label_09

  # Use a specific checkpoint file path
  python inference.py --input data.csv --checkpoint /path/to/my_model.ckpt
        """,
    )

    # Input modes (mutually exclusive groups)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--smiles", type=str, help="SMILES string for a single compound")
    input_group.add_argument("--input", type=str, help="Path to input file (parquet or CSV) with 'smiles' and 'sequence' columns")

    # Required for single-pair mode
    parser.add_argument("--sequence", type=str, help="Protein amino acid sequence (required for single-pair mode)")

    # Output
    parser.add_argument("--output", type=str, default=None, help="Path for output CSV file (default: predictions.csv for batch mode)")

    # Model options
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help=f"Model checkpoint: alias ({', '.join(CHECKPOINT_ALIASES.keys())}) or path to .ckpt file (default: {DEFAULT_CHECKPOINT})",
    )

    # Inference options
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for inference (default: 4)")
    parser.add_argument("--device", type=str, default=None, choices=["mps", "cuda", "cpu"], help="Force a specific device")

    args = parser.parse_args()

    # Validate arguments
    if args.smiles and not args.sequence:
        parser.error("--sequence is required when using --smiles (single-pair mode)")

    # Device selection
    if args.device:
        device = torch.device(args.device)
        print(f"✓ Using device: {args.device} (manually specified)")
    else:
        device = get_device()

    # Resolve checkpoint path
    checkpoint_path = resolve_checkpoint(args.checkpoint)

    if not os.path.exists(checkpoint_path):
        print(f"\n✗ Checkpoint not found: {checkpoint_path}")
        print(f"\n  Available checkpoint aliases:")
        for alias, rel_path in CHECKPOINT_ALIASES.items():
            full_path = _PROJECT_ROOT / rel_path
            status = "✓" if full_path.exists() else "✗"
            print(f"    {status} --checkpoint {alias}  →  {full_path}")
        sys.exit(1)

    # Load model
    model, chem_tokenizer, protein_tokenizer = load_model(checkpoint_path, device)

    # ── Single-pair mode ──
    if args.smiles:
        score = predict_single(model, chem_tokenizer, protein_tokenizer, args.smiles, args.sequence, device)

        print(f"\n{'═'*60}")
        print(f"  PISA Interaction Prediction")
        print(f"{'═'*60}")
        print(f"  Compound (SMILES): {args.smiles[:80]}{'...' if len(args.smiles) > 80 else ''}")
        print(f"  Protein (sequence): {args.sequence[:50]}{'...' if len(args.sequence) > 50 else ''}")
        print(f"  Sequence length:    {len(args.sequence)} amino acids")
        print(f"{'─'*60}")
        print(f"  Interaction Score:  {score:.4f}")
        print(f"  Prediction:         {'INTERACTS' if score >= 0.5 else 'NO INTERACTION'}")
        print(f"{'═'*60}\n")

        # Optionally save single result to CSV
        if args.output:
            if pd is None:
                import csv
                with open(args.output, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["smiles", "sequence", "pisa_score", "prediction"])
                    writer.writerow([args.smiles, args.sequence, f"{score:.4f}", "INTERACTS" if score >= 0.5 else "NO INTERACTION"])
            else:
                result_df = pd.DataFrame([{
                    "smiles": args.smiles,
                    "sequence": args.sequence,
                    "pisa_score": round(score, 4),
                    "prediction": "INTERACTS" if score >= 0.5 else "NO INTERACTION",
                }])
                result_df.to_csv(args.output, index=False)
            print(f"  Result saved to: {args.output}\n")

    # ── Batch mode ──
    else:
        input_path = args.input
        if not os.path.exists(input_path):
            print(f"\n✗ Input file not found: {input_path}")
            sys.exit(1)

        output_path = args.output if args.output else "predictions.csv"

        print(f"  Input:  {input_path}")
        print(f"  Output: {output_path}")
        print()

        # Read input data
        smiles_list, sequence_list, df = read_input_file(input_path)
        print(f"  Loaded {len(smiles_list)} pairs for prediction\n")

        # Run inference
        scores = predict_batch(
            model, chem_tokenizer, protein_tokenizer,
            smiles_list, sequence_list,
            device, batch_size=args.batch_size,
        )

        # Write output
        if df is not None:
            df["pisa_score"] = [round(s, 4) for s in scores]
            df["prediction"] = ["INTERACTS" if s >= 0.5 else "NO INTERACTION" for s in scores]
            df.to_csv(output_path, index=False)
        else:
            # Fallback if pandas not available
            import csv
            with open(output_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["smiles", "sequence", "pisa_score", "prediction"])
                for smi, seq, score in zip(smiles_list, sequence_list, scores):
                    writer.writerow([smi, seq, f"{score:.4f}", "INTERACTS" if score >= 0.5 else "NO INTERACTION"])

        print(f"\n✓ Predictions saved to: {output_path}")
        print(f"  Total pairs: {len(scores)}")
        print(f"  Predicted interactions: {sum(1 for s in scores if s >= 0.5)}")
        print(f"  Predicted non-interactions: {sum(1 for s in scores if s < 0.5)}")
        print()


if __name__ == "__main__":
    main()
