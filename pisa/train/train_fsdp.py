"""
FSDP Training Script for Large Protein Language Models (EVO-2)

This script uses Fully Sharded Data Parallel (FSDP) to train large models
like EVO-2 7B that don't fit on a single GPU.

Usage:
    torchrun --nproc_per_node=8 train_fsdp.py --seq_model_name evo-2-7b

Key differences from train_ddp.py:
    - Uses FSDP instead of DDP for model sharding
    - Supports models that don't fit on a single GPU
    - Uses bfloat16 mixed precision by default
    - Proper FSDP checkpointing for sharded models
"""

# modeling
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingWarmRestarts, SequentialLR
from pisa.modeling.sequence_model import load_sequence_model, get_seq_embed_dim
from pisa.modeling.chem_model import load_smiles_model
from pisa.train.dataloader import BinaryLoader
from pisa.modeling.combination import SeqSMILESWrapper
from torch.utils.data import DataLoader, Subset
from peft import get_peft_model, LoraConfig

# FSDP imports
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    CPUOffload,
)
from torch.distributed.fsdp.wrap import (
    transformer_auto_wrap_policy,
    size_based_auto_wrap_policy,
    enable_wrap,
    wrap,
)
from torch.distributed.fsdp.fully_sharded_data_parallel import (
    FullStateDictConfig,
    StateDictType,
)
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.elastic.multiprocessing.errors import record

# utility
import mlflow
import functools
import json
import os
import argparse
import datetime
import tempfile
import numpy as np
import pickle
from typing import Optional
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

import logging
logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO
)
logger = logging.getLogger(__name__)


def setup_distributed():
    """Initialize distributed training environment."""
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))


def cleanup():
    """Clean up distributed training."""
    dist.destroy_process_group()


def get_fsdp_wrap_policy(model_name: str):
    """
    Get the appropriate FSDP wrapping policy for the model.
    
    Different models have different layer structures that should be wrapped.
    """
    if model_name.startswith("evo"):
        # EVO models use StripedHyena with Mamba blocks
        # We need to wrap at the block level for efficient sharding
        def evo_wrap_policy(module, recurse, nonwrapped_numel):
            # Wrap modules with >100M parameters
            if nonwrapped_numel >= 100_000_000:
                return True
            # Also wrap specific layer types
            layer_names = ['Block', 'MambaBlock', 'HyenaBlock', 'StripedHyenaBlock']
            return any(name in module.__class__.__name__ for name in layer_names)
        
        return functools.partial(
            size_based_auto_wrap_policy,
            min_num_params=100_000_000
        )
    
    elif model_name.startswith("esm"):
        # ESM models use standard transformer layers
        from transformers.models.esm.modeling_esm import EsmLayer
        return functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={EsmLayer}
        )
    
    else:
        # Default: wrap based on parameter count
        return functools.partial(
            size_based_auto_wrap_policy,
            min_num_params=100_000_000
        )


def get_mixed_precision_policy(dtype: str = "bf16"):
    """Get FSDP mixed precision policy."""
    if dtype == "bf16":
        return MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
    elif dtype == "fp16":
        return MixedPrecision(
            param_dtype=torch.float16,
            reduce_dtype=torch.float16,
            buffer_dtype=torch.float16,
        )
    else:
        return None  # Full precision


class FSDPTrainer:
    """
    Trainer class for FSDP-based training of large protein-drug interaction models.
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        sequence_tokenizer,
        smiles_tokenizer,
        train_dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        epochs: int = 10,
        valid_dataloader: DataLoader = None,
        local_rank: int = 0,
        global_rank: int = 0,
        world_size: int = 1,
        do_logging: bool = True,
        logging_frequency: int = 50,
        scheduler=None,
        use_scheduler: bool = False,
        smoke_test: bool = False,
        output_hidden_states: bool = False,
    ):
        self.model = model
        self.sequence_tokenizer = sequence_tokenizer
        self.smiles_tokenizer = smiles_tokenizer
        self.train_dataloader = train_dataloader
        self.valid_dataloader = valid_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.use_scheduler = use_scheduler
        self.epochs = epochs
        self.local_rank = local_rank
        self.global_rank = global_rank
        self.world_size = world_size
        self.do_logging = do_logging
        self.logging_frequency = logging_frequency
        self.smoke_test = smoke_test
        self.output_hidden_states = output_hidden_states
        self.best_valid_loss = float('inf')
        
    def run_epoch(self, epoch: int):
        """Run a single training epoch."""
        self.model.train()
        self.train_dataloader.sampler.set_epoch(epoch)
        
        pbar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {epoch}",
            disable=not self.do_logging
        )
        
        for i, batch in enumerate(pbar):
            # Tokenize inputs
            smiles_inputs = self.smiles_tokenizer(
                batch['smiles'], 
                return_tensors="pt", 
                padding=True
            ).to(self.local_rank)
            
            sequence_inputs = self.sequence_tokenizer(
                batch['sequence'], 
                return_tensors="pt", 
                padding=True
            ).to(self.local_rank)
            sequence_inputs = {
                k: v for k, v in sequence_inputs.items() 
                if k in ["input_ids", "attention_mask"]
            }
            
            # Forward pass
            outputs = self.model(
                smiles_inputs, 
                sequence_inputs,
                output_hidden_states=self.output_hidden_states
            )
            
            # Compute loss
            targets = batch['y'].to(self.local_rank)
            targets = torch.hstack((1 - targets.clone()[:, None], targets[:, None]))
            
            # Access loss function - handle FSDP wrapped model
            if hasattr(self.model, 'module'):
                loss = self.model.module.loss(outputs, targets, reduction='mean')
            else:
                loss = self.model.loss(outputs, targets, reduction='mean')
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            if self.use_scheduler:
                self.scheduler.step()
            
            # Logging
            learning_rate = self.optimizer.param_groups[0]['lr']
            pbar.set_description(
                f"GPU: {self.global_rank}, Epoch {epoch}, "
                f"Batch {i}, Loss: {loss.item():.4f}, LR: {learning_rate:.6f}"
            )
            
            step = epoch * len(self.train_dataloader) + i
            if self.do_logging and i % self.logging_frequency == 0 and i != 0:
                mlflow.log_metric("train_loss", loss.item(), step=step)
                mlflow.log_metric("learning_rate", learning_rate, step=step)
        
        torch.cuda.empty_cache()
        
        # Validation
        valid_loss, auc = None, None
        if self.valid_dataloader is not None:
            valid_loss, auc = self.validate(epoch)
            
            if valid_loss < self.best_valid_loss:
                self.best_valid_loss = valid_loss
                if self.global_rank == 0:
                    self.save_checkpoint(epoch, is_best=True)
            
            if self.do_logging:
                mlflow.log_metric("valid_loss", valid_loss, step=epoch)
                mlflow.log_metric("valid_auc", auc, step=epoch)
                logger.info(
                    f"Epoch {epoch} - Valid Loss: {valid_loss:.4f}, "
                    f"AUC: {auc:.4f}, Best: {self.best_valid_loss:.4f}"
                )
        
        # Save checkpoint
        if self.global_rank == 0:
            self.save_checkpoint(epoch, is_best=False)
        
        return valid_loss, auc
    
    def validate(self, epoch: int):
        """Run validation."""
        self.model.eval()
        self.valid_dataloader.sampler.set_epoch(epoch)
        
        valid_loss = torch.tensor(0.0, device=self.local_rank)
        collect_probs = []
        collect_targets = []
        
        pbar = tqdm(
            self.valid_dataloader,
            desc=f"Validating epoch {epoch}",
            disable=not self.do_logging
        )
        
        with torch.no_grad():
            for batch in pbar:
                smiles_inputs = self.smiles_tokenizer(
                    batch['smiles'], 
                    return_tensors="pt", 
                    padding=True
                ).to(self.local_rank)
                
                sequence_inputs = self.sequence_tokenizer(
                    batch['sequence'], 
                    return_tensors="pt", 
                    padding=True
                ).to(self.local_rank)
                sequence_inputs = {
                    k: v for k, v in sequence_inputs.items() 
                    if k in ["input_ids", "attention_mask"]
                }
                
                outputs = self.model(
                    smiles_inputs, 
                    sequence_inputs,
                    output_hidden_states=self.output_hidden_states
                )
                
                targets = batch['y'].to(self.local_rank)
                targets = torch.hstack((1 - targets.clone()[:, None], targets[:, None]))
                
                if hasattr(self.model, 'module'):
                    loss = self.model.module.loss(outputs, targets, reduction='mean')
                else:
                    loss = self.model.loss(outputs, targets, reduction='mean')
                
                valid_loss += loss
                
                hard_targets = targets.argmax(axis=-1).cpu().numpy()
                pred_probs = outputs['logits'].softmax(dim=-1)[:, 1].cpu().numpy()
                
                collect_probs.extend(pred_probs)
                collect_targets.extend(hard_targets)
        
        # Gather results from all processes
        dist.barrier()
        dist.all_reduce(valid_loss, op=dist.ReduceOp.SUM)
        
        all_targets = [None for _ in range(self.world_size)]
        all_probs = [None for _ in range(self.world_size)]
        
        dist.all_gather_object(all_targets, collect_targets)
        dist.all_gather_object(all_probs, collect_probs)
        
        all_targets = np.concatenate(all_targets)
        all_probs = np.concatenate(all_probs)
        
        auc = roc_auc_score(all_targets, all_probs)
        valid_loss = valid_loss.item() / len(self.valid_dataloader) / self.world_size
        
        return valid_loss, auc
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save FSDP checkpoint."""
        # Use FSDP's state dict gathering
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        
        with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, save_policy):
            model_state = self.model.state_dict()
            
            if self.global_rank == 0:
                checkpoint = {
                    "model_state_dict": model_state,
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "epoch": epoch,
                    "best_valid_loss": self.best_valid_loss,
                }
                
                if self.scheduler is not None:
                    checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
                
                with tempfile.TemporaryDirectory() as tmpdir:
                    filename = "best_model.ckpt" if is_best else f"ckpt_epoch_{epoch}.ckpt"
                    tmp_path = os.path.join(tmpdir, filename)
                    torch.save(checkpoint, tmp_path)
                    
                    artifact_path = "best_ckpt" if is_best else "checkpoints"
                    mlflow.log_artifact(tmp_path, artifact_path=artifact_path)
    
    def train(self, start_epoch: int = 0):
        """Train the model."""
        logger.info(
            f"Starting FSDP training on GPU {self.global_rank} "
            f"(local: {self.local_rank}, world: {self.world_size})"
        )
        
        for epoch in range(start_epoch, self.epochs):
            valid_loss, auc = self.run_epoch(epoch)
        
        return valid_loss, auc


@record
def main_fsdp(args):
    """Main FSDP training function."""
    setup_distributed()
    
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    logger.info(f"Process {global_rank}/{world_size} on GPU {local_rank}")
    
    # Determine if this process should log
    do_logging = global_rank == 0
    
    # Get embedding dimension for the sequence model
    seq_embed_dim = get_seq_embed_dim(args.seq_model_name)
    logger.info(f"Using sequence embedding dimension: {seq_embed_dim}")
    
    # Load protein model (without device_map for FSDP)
    logger.info(f"Loading protein model: {args.seq_model_name}")
    protein_model, protein_tokenizer = load_sequence_model(
        args.seq_model_name,
        torch_dtype=torch.bfloat16 if args.use_bf16 else None,
    )
    
    # Apply LoRA if requested
    if args.use_lora:
        logger.info("Applying LoRA to protein model")
        peft_config = LoraConfig(
            target_modules='all-linear',
            inference_mode=False,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
        protein_model = get_peft_model(protein_model, peft_config)
        protein_model.print_trainable_parameters()
    
    # Load chemistry model
    logger.info(f"Loading chemistry model: {args.chem_model_name}")
    chem_model, chem_tokenizer = load_smiles_model(
        args.chem_model_name,
        freeze_base=args.freeze,
        hidden_dropout_prob=args.base_dropout,
        attention_probs_dropout_prob=args.base_dropout,
    )
    
    # Create combined model
    logger.info("Creating combined model")
    full_model = SeqSMILESWrapper(
        smiles_model=chem_model,
        sequence_model=protein_model,
        classification_dim=args.classification_dim,
        sequence_emb_dim=seq_embed_dim,
        smiles_emb_dim=args.smiles_embed_dim,
        dropout=args.top_dropout,
        n_blocks=args.n_decoder_blocks,
    )
    
    # Wrap with FSDP
    logger.info("Wrapping model with FSDP")
    mixed_precision = get_mixed_precision_policy("bf16" if args.use_bf16 else "fp32")
    
    # For the combined model, we wrap the whole thing
    # The protein model (large) will be sharded, chem model (small) stays together
    full_model = FSDP(
        full_model,
        mixed_precision=mixed_precision,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=local_rank,
        use_orig_params=True,  # Required for LoRA compatibility
    )
    
    # Create optimizer
    optimizer = AdamW(full_model.parameters(), lr=args.lr)
    
    # Load data
    logger.info("Loading datasets")
    train_path = os.path.join(args.data_dir, "train.parquet")
    valid_path = os.path.join(args.data_dir, "valid.parquet")
    
    train_dataset = BinaryLoader(train_path, max_seq_len=args.max_seq_len)
    valid_dataset = BinaryLoader(valid_path, max_seq_len=args.max_seq_len)
    
    if args.smoke_test:
        num_samples = world_size * args.batch_size * 10
        train_dataset = Subset(train_dataset, range(min(num_samples, len(train_dataset))))
        valid_dataset = Subset(valid_dataset, range(min(num_samples, len(valid_dataset))))
    
    train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=True)
    valid_sampler = DistributedSampler(valid_dataset, shuffle=False, drop_last=True)
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        pin_memory=True,
        num_workers=args.num_workers,
    )
    valid_dataloader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        sampler=valid_sampler,
        pin_memory=True,
        num_workers=args.num_workers,
    )
    
    # Create learning rate scheduler
    scheduler = None
    if args.use_lr_scheduler:
        linear_scheduler = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=args.n_warmup_epochs * len(train_dataloader),
        )
        cosine_scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=len(train_dataloader) * args.epochs,
            eta_min=args.lr * 0.1,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[linear_scheduler, cosine_scheduler],
            milestones=[args.n_warmup_epochs * len(train_dataloader)],
        )
    
    # Create trainer
    trainer = FSDPTrainer(
        model=full_model,
        sequence_tokenizer=protein_tokenizer,
        smiles_tokenizer=chem_tokenizer,
        train_dataloader=train_dataloader,
        optimizer=optimizer,
        epochs=args.epochs,
        valid_dataloader=valid_dataloader,
        local_rank=local_rank,
        global_rank=global_rank,
        world_size=world_size,
        do_logging=do_logging,
        logging_frequency=args.mlflow_logging_frequency,
        scheduler=scheduler,
        use_scheduler=args.use_lr_scheduler,
        smoke_test=args.smoke_test,
        output_hidden_states=args.seq_model_name.startswith("evo"),
    )
    
    # Train
    trainer.train()
    
    cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FSDP Training for Large Protein-Drug Models")
    
    # Model arguments
    parser.add_argument("--seq_model_name", default="evo-2-7b",
                        choices=["esm2_t33_650M_UR50D", "esm2_t36_3B_UR50D", 
                                "evo-1-8k-base", "evo-2-7b", "evo-2-40b"],
                        help="Protein sequence model to use")
    parser.add_argument("--chem_model_name", default="seyonec/ChemBERTa-zinc-base-v1",
                        help="Chemistry/SMILES model to use")
    
    # Data arguments
    parser.add_argument("--data_dir", required=True,
                        help="Directory containing train.parquet and valid.parquet")
    parser.add_argument("--max_seq_len", type=int, default=1024,
                        help="Maximum protein sequence length")
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Per-GPU batch size")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=4.5e-5,
                        help="Learning rate")
    parser.add_argument("--use_lr_scheduler", action="store_true",
                        help="Use learning rate scheduler")
    parser.add_argument("--n_warmup_epochs", type=float, default=1.0,
                        help="Number of warmup epochs")
    
    # LoRA arguments
    parser.add_argument("--use_lora", action="store_true", default=True,
                        help="Use LoRA for protein model fine-tuning")
    parser.add_argument("--lora_r", type=int, default=8,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.3,
                        help="LoRA dropout")
    
    # Model architecture arguments
    parser.add_argument("--classification_dim", type=int, default=2,
                        help="Number of output classes")
    parser.add_argument("--n_decoder_blocks", type=int, default=4,
                        help="Number of cross-attention decoder blocks")
    parser.add_argument("--smiles_embed_dim", type=int, default=767,
                        help="SMILES model embedding dimension")
    parser.add_argument("--top_dropout", type=float, default=0.2,
                        help="Dropout in fusion layers")
    parser.add_argument("--base_dropout", type=float, default=0.2,
                        help="Dropout in base models")
    parser.add_argument("--freeze", type=int, default=None,
                        help="Number of layers to keep unfrozen in chem model")
    
    # FSDP arguments
    parser.add_argument("--use_bf16", action="store_true", default=True,
                        help="Use bfloat16 mixed precision")
    
    # Logging arguments
    parser.add_argument("--experiment_name", default="pisa-evo2-training",
                        help="MLflow experiment name")
    parser.add_argument("--mlflow_run_id", type=str, default=None,
                        help="Resume from MLflow run ID")
    parser.add_argument("--mlflow_logging_frequency", type=int, default=100,
                        help="Log metrics every N batches")
    
    # Other arguments
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers")
    parser.add_argument("--smoke_test", action="store_true",
                        help="Run quick smoke test")
    
    args = parser.parse_args()
    
    # Get distributed info
    global_rank = int(os.environ.get("RANK", 0))
    
    # Log environment info
    logger.info(f"MASTER_ADDR: {os.environ.get('MASTER_ADDR', 'not set')}")
    logger.info(f"MASTER_PORT: {os.environ.get('MASTER_PORT', 'not set')}")
    logger.info(f"WORLD_SIZE: {os.environ.get('WORLD_SIZE', 'not set')}")
    logger.info(f"RANK: {global_rank}")
    logger.info(f"LOCAL_RANK: {os.environ.get('LOCAL_RANK', 'not set')}")
    
    # Only rank 0 does MLflow logging
    if global_rank == 0:
        mlflow.set_experiment(experiment_name=args.experiment_name)
        
        with mlflow.start_run(run_id=args.mlflow_run_id):
            if args.mlflow_run_id is None:
                mlflow.log_params(vars(args))
            main_fsdp(args)
    else:
        main_fsdp(args)
