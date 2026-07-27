import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import mlflow
import tempfile
import numpy as np
import pickle
import os
from typing import Optional
import logging
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

logging.basicConfig(level=logging.INFO)

class PISATrainer:
    def __init__(
            self,
            model: torch.nn.Module,
            sequence_tokenizer,
            smiles_tokenizer,
            train_dataloader: torch.utils.data.DataLoader,
            optimizer: torch.optim.Optimizer,
            epochs: int = 10,
            ckpt_frequency: int = 1,
            out_path: str = "./results.ckpt",
            valid_dataloader: torch.utils.data.DataLoader = None,
            distributed: bool = True,
            local_rank: Optional[int] = None,
            global_rank: Optional[int] = None,
            do_logging: bool = True,
            logging_frequency: int = 50,
            scheduler = None,
            use_scheduler: bool = False,
            smoke_test: bool = False
        ):
        """
        Trainer class for training the sequence-smiles binding prediction model.
        
        Args:
            model: The protein-chem model to train
            sequence_tokenizer: Tokenizer for protein sequences
            smiles_tokenizer: Tokenizer for SMILES strings
            train_dataloader: DataLoader for training data
            optimizer: Optimizer for model parameters
            epochs: Number of epochs to train for
            ckpt_frequency: How often to save checkpoints
            out_path: Path to save checkpoints
            valid_dataloader: DataLoader for validation data
            distributed: Whether to use distributed training
            local_rank: Local rank for distributed training
            global_rank: Global rank for distributed training
            do_logging: Whether to log metrics to mlflow
            logging_frequency: How often to log metrics
            scheduler: Learning rate scheduler
            use_scheduler: Whether to use learning rate scheduling
            smoke_test: Whether this is a smoke test run
        """
        self.local_rank = local_rank or int(os.environ.get("LOCAL_RANK", 0))
        self.global_rank = global_rank or int(os.environ.get("RANK", 0))
        self.model = model.to(self.local_rank)
        self.sequence_tokenizer = sequence_tokenizer
        self.smiles_tokenizer = smiles_tokenizer
        self.train_dataloader = train_dataloader
        self.valid_dataloader = valid_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.use_scheduler = use_scheduler
        self.ckpt_frequency = ckpt_frequency
        self.epochs_run = 0
        self.epochs = epochs
        self.distributed = distributed
        self.out_path = out_path
        self.do_logging = do_logging
        self.logging_frequency = logging_frequency
        self.smoke_test = smoke_test
        self.best_valid_loss = torch.inf

        if distributed:
            self.world_size = dist.get_world_size()
            self.model = DDP(
                self.model, 
                device_ids=[self.local_rank], 
                output_device=self.local_rank,
                find_unused_parameters=True
            )
        else:
            self.world_size = 1

    def run_epoch(self, e):
        """Run a single training epoch."""
        if self.distributed:
            self.train_dataloader.sampler.set_epoch(e)

        pbar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {e}",
            disable=not self.do_logging
        )

        for i, batch in enumerate(pbar):
            smiles_inputs = self.smiles_tokenizer(batch['smiles'], return_tensors="pt", padding=True).to(self.local_rank)

            sequence_inputs = self.sequence_tokenizer(batch['sequence'], return_tensors="pt", padding=True).to(self.local_rank)
            sequence_inputs = {k:v for k,v in sequence_inputs.items() if k in ["input_ids", "attention_mask"]}

            outputs = self.model(
                smiles_inputs,
                sequence_inputs
            )

            targets = batch['y'].to(self.local_rank)
            # torch requires the same shape as the logits
            targets = torch.hstack((1 - targets.clone()[:,None], targets[:,None]))

            loss = self.model.module.loss(outputs, targets, reduction='mean') if self.distributed else self.model.loss(outputs, targets, reduction='mean')

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            learning_rate = self.optimizer.param_groups[0]['lr']
            pbar.set_description(f"GPU: {self.global_rank}, Epoch {e}, Batch {i}, Loss: {loss.item():.4f}, LR: {learning_rate:.6f}")

            step = e * len(self.train_dataloader) + i

            if self.do_logging and i % self.logging_frequency == 0 and i != 0:
                mlflow.log_metric("train_loss", loss.item(), step=step)
                mlflow.log_metric("learning rate", learning_rate, step=step)
            
            if self.use_scheduler:
                self.scheduler.step()

        torch.cuda.empty_cache()

        # at end of every epoch, validate
        if self.valid_dataloader is not None:
            valid_loss, auc = self.validate(e)
            self.best_valid_loss = min(self.best_valid_loss, valid_loss)

            if self.do_logging:
                mlflow.log_metric("valid_loss", valid_loss, step=e)
                mlflow.log_metric("valid_auc", auc, step=e)
                
                logging.info(f"[ALL] Finished Epoch {e}, Validation Loss: {valid_loss:.4f}, AUC: {auc:.4f}, Best Loss: {self.best_valid_loss:.4f}")
        else:
            valid_loss = None
            auc = None

        if not self.distributed or self.global_rank == 0:
            self.checkpoint(self.best_valid_loss == valid_loss, e)

        return valid_loss, auc

    def validate(self, e):
        """Run validation for an epoch and compute metrics."""
        self.model.eval()
        
        if self.distributed:
            self.valid_dataloader.sampler.set_epoch(e)

        valid_loss = torch.tensor(0.0, device=self.local_rank)
    
        pbar = tqdm(
            self.valid_dataloader,
            desc=f"Validating epoch {e}",
            disable=not self.do_logging
        )

        collect_probs = []
        collect_targets = []

        with torch.no_grad():
            for batch in pbar:
                smiles_inputs = self.smiles_tokenizer(batch['smiles'], return_tensors="pt", padding=True).to(self.local_rank)

                sequence_inputs = self.sequence_tokenizer(batch['sequence'], return_tensors="pt", padding=True).to(self.local_rank)
                sequence_inputs = {k:v for k,v in sequence_inputs.items() if k in ["input_ids", "attention_mask"]}

                outputs = self.model(
                    smiles_inputs,
                    sequence_inputs
                )

                targets = batch['y'].to(self.local_rank)
                # torch requires the same shape as the logits
                targets = torch.hstack((1 - targets.clone()[:,None], targets[:,None]))

                loss = self.model.module.loss(outputs, targets, reduction='mean') if self.distributed else self.model.loss(outputs, targets, reduction='mean')

                valid_loss += loss

                # Extract targets and probabilities for ROC AUC calculation
                hard_targets = targets.argmax(axis=-1).cpu().numpy()
                pred_probs = outputs['logits'].softmax(dim=-1)[:,1].cpu().numpy()

                collect_probs.extend(pred_probs)
                collect_targets.extend(hard_targets)

        if self.distributed:
            dist.barrier()  # Ensure all processes reach this point before proceeding
            dist.all_reduce(valid_loss, op=dist.ReduceOp.SUM)

            # Gather targets and probabilities from all processes
            all_targets = [None for _ in range(self.world_size)]
            all_probs = [None for _ in range(self.world_size)]

            dist.all_gather_object(all_targets, collect_targets)
            dist.all_gather_object(all_probs, collect_probs)

            all_targets = np.concatenate(all_targets)
            all_probs = np.concatenate(all_probs)

            # Save ROC inputs for later analysis if master process
            if self.global_rank == 0:
                with open("roc_inputs.pkl", "wb") as f:
                    out_dict = {
                        "all_targets": all_targets,
                        "all_probs": all_probs,
                        "collect_targets": collect_targets,
                        "collect_probs": collect_probs
                    }
                    pickle.dump(out_dict, f)

            # Compute ROC AUC score
            auc = roc_auc_score(all_targets, all_probs)
            
            # Average loss across all processes
            valid_loss = valid_loss / len(self.valid_dataloader) / self.world_size
        else:
            all_targets = np.array(collect_targets)
            all_probs = np.array(collect_probs)
            auc = roc_auc_score(all_targets, all_probs)
            valid_loss = valid_loss / len(self.valid_dataloader)

        valid_loss = valid_loss.item()

        logging.info(f"Validation loss for epoch {e}: {valid_loss:.4f}, AUC: {auc:.4f}")

        return valid_loss, auc
        
    def train(self, start_epoch=0):
        """Train the model for specified number of epochs."""
        logging.info(f"Beginning training on GPU {self.global_rank}, with local rank {self.local_rank} with world size {self.world_size if self.distributed else 1}")

        self.model.train()

        for e in range(start_epoch, self.epochs):
            valid_loss, auc = self.run_epoch(e)
            
        return valid_loss, auc

    def checkpoint(self, is_best, e):
        """Save model checkpoint."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = os.path.join(tmpdir, f"ckpt_epoch_{e}_valid_loss_{self.best_valid_loss:.4f}.ckpt")
            
            # Save regular checkpoint with scheduler if available
            checkpoint_dict = {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epoch": e,
                "best_valid_loss": self.best_valid_loss
            }
            
            if self.scheduler is not None:
                checkpoint_dict["scheduler_state_dict"] = self.scheduler.state_dict()
                
            torch.save(checkpoint_dict, tmp_path)

            # log the model to MLflow
            mlflow.log_artifact(tmp_path, artifact_path="checkpoints")

        # Save best model if this is the best so far
        if is_best:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = os.path.join(tmpdir, "best_model.ckpt")
                
                # Save best checkpoint with scheduler if available
                checkpoint_dict = {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "epoch": e,
                    "best_valid_loss": self.best_valid_loss
                }
                
                if self.scheduler is not None:
                    checkpoint_dict["scheduler_state_dict"] = self.scheduler.state_dict()
                    
                torch.save(checkpoint_dict, tmp_path)

                # log the best model to MLflow
                mlflow.log_artifact(tmp_path, artifact_path="best_ckpt")

    def load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint."""
        logging.info(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_valid_loss = checkpoint.get('best_valid_loss', self.best_valid_loss)
        start_epoch = checkpoint.get('epoch', 0) + 1

        if checkpoint.get('scheduler_state_dict') is not None and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return start_epoch
