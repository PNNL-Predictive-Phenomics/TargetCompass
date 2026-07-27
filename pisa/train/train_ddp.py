# modeling
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingWarmRestarts, SequentialLR
from pisa.modeling.sequence_model import load_sequence_model
from pisa.modeling.chem_model import load_smiles_model
from pisa.train.dataloader import BinaryLoader
from pisa.modeling.combination import SeqSMILESWrapper
from torch.utils.data import DataLoader, Subset
from peft import get_peft_model, LoraConfig
from pisa.train.trainer import PISATrainer

# torch distributed
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.elastic.multiprocessing.errors import record

# utility
import mlflow
import json
import os
import argparse
import datetime

import logging
logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO
)

def setup(rank, world_size):
    # os.environ['MASTER_ADDR'] = os.environ.get('MASTER_ADDR', 'localhost')
    # os.environ['MASTER_PORT'] = os.environ.get('MASTER_PORT', '12355')
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=10))

def cleanup():
    dist.destroy_process_group()

@record
def main_ddp(rank, world_size, local_rank, args, do_logging):
    setup(rank, world_size)

    protein_model, protein_tokenizer = load_sequence_model(
        args.seq_model_name, 
        evo_device_map=json.load(open(args.device_map_path)),
        freeze_base=args.freeze
    )

    peft_config = LoraConfig(
        target_modules='all-linear',
        inference_mode=False, 
        r=8, 
        lora_alpha=32, 
        lora_dropout=args.lora_dropout
    )

    protein_model = get_peft_model(protein_model, peft_config)

    chem_model, chem_tokenizer = load_smiles_model(
        args.chem_model_name,
        freeze_base=args.freeze,
        hidden_dropout_prob=args.base_dropout,
        attention_probs_dropout_prob=args.base_dropout
    )

    full_model = SeqSMILESWrapper(
        smiles_model  = chem_model,
        sequence_model = protein_model,
        classification_dim = args.classification_dim,
        sequence_emb_dim=args.seq_embed_dim,
        smiles_emb_dim=args.smiles_embed_dim,
        dropout=args.top_dropout,
        n_blocks=args.n_decoder_blocks,
        classification_head_type=args.classification_head_type
    )

    full_model.to(local_rank)

    full_model = DDP(
        full_model, 
        device_ids=[local_rank], 
        output_device=local_rank,
        find_unused_parameters=True
    )

    opt = AdamW(full_model.parameters(), lr=args.lr)

    train_path = os.path.join(args.data_dir, "train.parquet")
    valid_path = os.path.join(args.data_dir, "valid.parquet")

    # get dataloader
    train_dataset = BinaryLoader(train_path, max_seq_len=args.max_seq_len, 
                                 y_soft_pos=args.y_soft_pos, y_soft_neg=args.y_soft_neg)
    valid_dataset = BinaryLoader(valid_path, max_seq_len=args.max_seq_len,
                                 y_soft_pos=args.y_soft_pos, y_soft_neg=args.y_soft_neg)

    if args.smoke_test:
        num_samples = world_size * args.batch_size * 10
        train_dataset = Subset(train_dataset, range(num_samples))
        valid_dataset = Subset(valid_dataset, range(num_samples))
    
    train_sampler = DistributedSampler(train_dataset, shuffle = True, num_replicas=world_size, drop_last=True)
    valid_sampler = DistributedSampler(valid_dataset, shuffle = True, num_replicas=world_size, drop_last=True)

    train_dataloader = DataLoader(
        train_dataset, 
        batch_size = args.batch_size, 
        sampler = train_sampler,
        pin_memory=True
    )
    valid_dataloader = DataLoader(
        valid_dataset, 
        batch_size = args.batch_size, 
        sampler = valid_sampler,
        pin_memory=True
    )

    # warmup for some number of epochs
    linear_scheduler = LinearLR(
        opt,
        start_factor= 0.1,
        end_factor= 1.0,
        total_iters= args.n_warmup_epochs * len(train_dataloader)
    )

    # decay via cosine schedule for rest of training
    cosine_scheduler = CosineAnnealingWarmRestarts(
        opt,
        T_0 = len(train_dataloader) * args.epochs,
        eta_min = args.lr * 0.1
    )

    scheduler = SequentialLR(
        opt, 
        schedulers=[linear_scheduler, cosine_scheduler], 
        milestones=[args.n_warmup_epochs * len(train_dataloader)]
    )

    best_valid_loss = torch.inf
    start_epoch = 0

    if args.checkpoint_path is not None:
        logging.info(f"Loading checkpoint from {args.checkpoint_path}")
        checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
        
        full_model.load_state_dict(checkpoint['model_state_dict'])
        opt.load_state_dict(checkpoint['optimizer_state_dict'])
        best_valid_loss = checkpoint.get('best_valid_loss', best_valid_loss)
        start_epoch = checkpoint.get('epoch', 0) + 1

        if checkpoint.get('scheduler_state_dict') is not None:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        del checkpoint
        torch.cuda.empty_cache()
    
    # Initialize the trainer
    trainer = PISATrainer(
        model=full_model,
        sequence_tokenizer=protein_tokenizer,
        smiles_tokenizer=chem_tokenizer,
        train_dataloader=train_dataloader,
        optimizer=opt,
        epochs=args.epochs,
        valid_dataloader=valid_dataloader,
        distributed=True,
        local_rank=local_rank,
        global_rank=rank,
        do_logging=do_logging,
        logging_frequency=args.mlflow_logging_frequency,
        scheduler=scheduler if args.use_lr_scheduler else None,
        use_scheduler=args.use_lr_scheduler,
        smoke_test=args.smoke_test
    )
    
    # Load checkpoint if provided
    start_epoch = 0
    if args.checkpoint_path is not None:
        start_epoch = trainer.load_checkpoint(args.checkpoint_path)
        
    # Train the model
    trainer.train(start_epoch=start_epoch)

    cleanup()    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--seq_model_name", default = "esm2_t33_650M_UR50D")
    parser.add_argument("--chem_model_name", default = "seyonec/ChemBERTa-zinc-base-v1")
    parser.add_argument("--devices", default = None, type=lambda s: [el for el in s.split(",")])
    parser.add_argument("--device_map_path", default = "/vast/projects/pisa/pisa/notebooks/default_device_map.json")
    parser.add_argument("--data_dir", default = "/vast/projects/pisa/pisa/data/processed/training/scheme2_2025-05-28")
    parser.add_argument("--batch_size", type = int, default=4)
    parser.add_argument("--max_seq_len", type = int, default=1024, help="Maximum sequence length for protein sequences")
    parser.add_argument("--freeze", type = int, default = None, help="If specified, the number of layers of the base model closest to the output to keep unfrozen.  The rest will be frozen")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--classification_dim", type = int, default = 2)
    parser.add_argument("--classification_head_type", type=str, default="linear", choices=["linear", "mlp"], help="Type of classification head: 'linear' (single layer) or 'mlp' (multi-layer perceptron)")
    parser.add_argument("--n_decoder_blocks", type = int, default = 4, help="Number of decoder blocks in the SeqSMILESWrapper")
    parser.add_argument("--top_dropout", type = float, default = 0.2)
    parser.add_argument("--base_dropout", type = float, default = 0.2)
    parser.add_argument("--lora_dropout", type = float, default = 0.1, help="Dropout rate for LoRA layers")
    parser.add_argument("--epochs", type = int, default = 10)
    parser.add_argument("--n_warmup_epochs", type = float, default = 2, help="Number of epochs to warm up the learning rate")
    parser.add_argument("--lr", type = float, default = 0.0001)
    parser.add_argument("--use_lr_scheduler", action="store_true", default=False, help="Use learning rate scheduler")
    parser.add_argument("--seq_embed_dim", type = int, default = 1280)
    parser.add_argument("--smiles_embed_dim", type = int, default = 767)
    parser.add_argument("--world_size", type = int, default = 3)
    parser.add_argument("--checkpoint_path", type=str, default = None)
    parser.add_argument("--mlflow_run_id", type=str, default=None, help="MLflow run ID to log metrics and artifacts to.")
    parser.add_argument("--experiment_name", default = "ppi-training")
    parser.add_argument("--mlflow_logging_frequency", type=int, default=250, help="Frequency of logging metrics to MLflow during training.")
    parser.add_argument("--smoke_test", action="store_true", help="Run a smoke test with a small dataset")
    parser.add_argument("--y_soft_pos", type=float, default=0.9, help="Soft label for inferred positives (STITCH Inferred). Default 0.9")
    parser.add_argument("--y_soft_neg", type=float, default=0.1, help="Soft label for soft negatives (Docking, DUD-E). Default 0.1")

    args = parser.parse_args()

    if args.devices:
        os.environ['CUDA_VISIBLE_DEVICES'] = ",".join(args.devices)

    world_size = int(os.environ.get('WORLD_SIZE', os.environ.get('SLURM_NTASKS')))
    rank = int(os.environ.get('RANK', os.environ.get('SLURM_PROCID')))
    local_rank = int(os.environ.get('LOCAL_RANK', os.environ.get('SLURM_LOCALID')))

    logging.info(f"Hi im a task running on GPU: {rank}, with local rank {local_rank}, and world size {world_size}")
    logging.info(f"Master address:  {os.environ['MASTER_ADDR']}")
    logging.info(f"Master Port:  {os.environ['MASTER_PORT']}")
    logging.info(f"CUDA Devices: {os.environ['CUDA_VISIBLE_DEVICES']}")
    logging.info(f"Torchrun local rank: {os.environ.get('LOCAL_RANK')}")
    logging.info(f"SLURM Rank: {os.environ.get('SLURM_PROCID')}")
    logging.info(f"SLURM Localid: {os.environ.get('SLURM_LOCALID')}")
    logging.info(f"SLURM NODEID:  {os.environ.get('SLURM_NODEID')}")

    do_logging = not args.distributed or rank == 0

    if do_logging:
        exp_id = mlflow.set_experiment(experiment_name = args.experiment_name)
        logging.info(f"Starting experiment ID: {exp_id}")

        with mlflow.start_run(args.mlflow_run_id):
            if args.mlflow_run_id is not None:
                logging.info(f"Using provided MLflow run ID: {args.mlflow_run_id}")
            else:
                mlflow.log_params(vars(args))
            
            main_ddp(rank, world_size, local_rank, args, do_logging)
    else:
        main_ddp(rank, world_size, local_rank, args, do_logging)

    # so...why don't we use this?  Slurm + torchrun apparently handles all of this.
    # Each torchrun spawns a process and sets the RANK/LOCAL_RANK variables
    # Either that or the slurm variables keep track of the same info....but why use both??
    # mp.spawn(
    #     main_ddp,
    #     args=(args.world_size, args),
    #     nprocs=args.world_size
    # )
    # cleanup()    

#"/qfs/projects/pisa/pisa/notebooks/default_device_map.json"