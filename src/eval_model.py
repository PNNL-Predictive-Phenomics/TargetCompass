"""
Evaluate a model logged as an mlflow artifact given a run id.  Log the test performance of the model in that run.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pisa.modeling.sequence_model import load_sequence_model
from pisa.modeling.chem_model import load_smiles_model
from pisa.train.dataloader import BinaryLoader
from pisa.modeling.combination import SeqSMILESWrapper

from peft import get_peft_model, LoraConfig

import pickle
from tqdm import tqdm
import re
import os
import argparse
import mlflow
import tempfile

from sklearn.metrics import roc_auc_score
# os.environ['CUDA_VISIBLE_DEVICES'] = "0"

def main(args):
    protein_model, protein_tokenizer = load_sequence_model("esm2_t33_650M_UR50D")
    chem_model, chem_tokenizer = load_smiles_model()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    peft_config = LoraConfig(
        target_modules='all-linear',
        inference_mode=False, 
        r=8, 
        lora_alpha=32, 
        lora_dropout=0.1
    )

    protein_model = get_peft_model(protein_model, peft_config)

    full_model = SeqSMILESWrapper(
        smiles_model  = chem_model,
        sequence_model = protein_model,
        classification_dim = 2,
        sequence_emb_dim=1280,
        smiles_emb_dim=767,
        shared_dim=768
    )

    full_model.to(device)

    with mlflow.start_run(run_id=args.run_id) as run:
        ckpt_path = run.info.artifact_uri.replace("file://", "")

        if args.ckpt_name is None:
            ckpt_path = os.path.join(ckpt_path, "best_ckpt", "best_model.ckpt")
        else:
            ckpt_path = os.path.join(ckpt_path, "checkpoints", args.ckpt_name)

        ckpt = torch.load(ckpt_path, map_location=device)
        model_state_dict = {re.sub("^module.", "", key): value for key, value in ckpt['model_state_dict'].items()}

        full_model.load_state_dict(model_state_dict)
        full_model.sequence_model = full_model.sequence_model.merge_and_unload()

        test_dataset = BinaryLoader(args.test_path, labels=not args.inference, max_seq_len=args.max_seq_len)
        test_dataloader = DataLoader(test_dataset, batch_size = args.batch_size)

        # in order, we aint shuffling
        prob_pos = []
        targets = []

        pbar = tqdm(test_dataloader, desc="Evaluating", unit="batch", total=len(test_dataloader))

        for batch in pbar:
            smiles_inputs = chem_tokenizer(batch['smiles'], return_tensors="pt", padding=True).to(device)

            sequence_inputs = protein_tokenizer(batch['sequence'], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            sequence_inputs = {k:v for k,v in sequence_inputs.items() if k in ["input_ids", "attention_mask"]}

            with torch.inference_mode():
                out = full_model(smiles_inputs, sequence_inputs)

            probs = nn.functional.softmax(out['logits'], dim = -1)

            prob_pos.extend(probs[:,1].detach().cpu().numpy())

            if not args.inference:
                targets.extend(batch['target_type'])

            del probs
            torch.cuda.empty_cache()

        if not args.inference:
            targets = [1 if el == 'Positive' else 0 for el in targets]
            auc_score =  roc_auc_score(targets, prob_pos)

        test_file_name = os.path.splitext(os.path.basename(args.test_path))[0]

        # Save predictions FIRST (before logging metrics, in case of errors)
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "prob_pos_test.pkl"), "wb") as f:
                pickle.dump(prob_pos, f)
            mlflow.log_artifact(os.path.join(tmpdir, "prob_pos_test.pkl"), artifact_path=f"test_performance/{test_file_name}")

        # Log metric AFTER saving predictions (use underscore instead of colon for filesystem compatibility)
        if not args.inference:
            mlflow.log_metric(f"test_auc_{test_file_name}", auc_score)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate model on test set.")
    parser.add_argument(
        "--run_id",
        type=str,
        required=True,
        help="MLflow run ID to search for the model checkpoint and store results"
    )
    parser.add_argument(
        "--ckpt_name",
        type=str,
        default=None,
        help="Name of model checkpoint to be searched in mlflow run (.ckpt).  Defaults to None, in which case the 'best' checkpoint as measured by validation loss is used."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for evaluation"
    )
    parser.add_argument(
        "--test_path",
        type=str,
        default="/qfs/projects/pisa/pisa/data/processed/training/scheme2_2025-05-28/test_unique.parquet",
        help="Path to test parquet file"
    )
    parser.add_argument(
        "--max_seq_len", 
        type = int, 
        default=None, 
        help="Maximum sequence length for protein sequences. If not set, all sequences are kept (tokenizer handles truncation)."
    )

    parser.add_argument(
        "--inference",
        action='store_true',
        help="For when performing inference on a dataset with no known labels"
    )

    args = parser.parse_args()
    main(args)

#####################
#### MANUAL TEST ####
#####################

# import numpy as np
# from sklearn.metrics import roc_auc_score
# import pickle
# import polars as pl

# perf_path = '/vast/projects/pisa/pisa/mlruns/214146516122887767/9876cfb8e53440b3a8e8eed193379a33/artifacts/test_performance/test/prob_pos_test.pkl'
# test_path = '/vast/projects/pisa/pisa/data/processed/training/scheme2_2025-07-16/test.parquet'

# with open(perf_path, "rb") as f:
#     prob_pos = pickle.load(f)

# test_df = pl.read_parquet(test_path)
# train_df = pl.read_parquet("/vast/projects/pisa/pisa/data/processed/training/scheme2_2025-07-16/train.parquet")

# # filter to ones with max 1024 length if necessary
# test_df = (
#     test_df
#     .with_columns(
#         pl.col("sequence").str.len_chars().alias('len')
#     )
#     .filter(pl.col('len') <= 1024)
# )

# target = [1 if el == 'Positive' else 0 for el in test_df['target_type']]

# test_df = test_df.with_columns(
#     pl.Series(name = 'target', values=target),
#     pl.Series(name = 'probs', values=prob_pos)    
# )

# roc_auc_score(target, prob_pos)

# # strict

# test_df_strict = (
#     test_df
#     .join(
#         train_df,
#         on='sequence',
#         how = 'anti'
#     )
#     .join(
#         train_df,
#         on='smiles',
#         how = 'anti'
#     )
# )

# roc_auc_score(test_df_strict['target'], test_df_strict['probs'])
