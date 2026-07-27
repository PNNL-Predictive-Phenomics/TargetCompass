#!/usr/bin/env python
"""
Download checkpoint from MLflow for resuming training.

Usage:
    python download_checkpoint.py --run_id <mlflow_run_id> --output_dir /path/to/save

Example:
    python download_checkpoint.py --run_id abc123def456 --output_dir /tmp/checkpoints
    
    # Then resume training:
    sbatch --export=ALL,CHECKPOINT_PATH=/tmp/checkpoints/ckpt_epoch_6_valid_loss_0.1234.ckpt,MLFLOW_RUN_ID=abc123def456,EPOCHS=10 resume_train.sh
"""

import argparse
import mlflow
import os
import logging

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

def list_checkpoints(run_id: str) -> list:
    """List all available checkpoints for a run."""
    client = mlflow.tracking.MlflowClient()
    
    try:
        artifacts = client.list_artifacts(run_id, "checkpoints")
        checkpoints = [a.path for a in artifacts if a.path.endswith('.ckpt')]
        return checkpoints
    except Exception as e:
        logging.error(f"Error listing checkpoints: {e}")
        return []

def download_checkpoint(run_id: str, output_dir: str, checkpoint_name: str = None, use_best: bool = False) -> str:
    """
    Download a checkpoint from MLflow.
    
    Args:
        run_id: MLflow run ID
        output_dir: Directory to save the checkpoint
        checkpoint_name: Specific checkpoint name (e.g., 'ckpt_epoch_6_valid_loss_0.1234.ckpt')
        use_best: If True, download the best model checkpoint
        
    Returns:
        Path to the downloaded checkpoint
    """
    client = mlflow.tracking.MlflowClient()
    
    os.makedirs(output_dir, exist_ok=True)
    
    if use_best:
        artifact_path = "best_ckpt/best_model.ckpt"
        logging.info(f"Downloading best model checkpoint...")
    elif checkpoint_name:
        artifact_path = f"checkpoints/{checkpoint_name}"
        logging.info(f"Downloading checkpoint: {checkpoint_name}")
    else:
        # List available checkpoints and download the latest
        checkpoints = list_checkpoints(run_id)
        if not checkpoints:
            raise ValueError(f"No checkpoints found for run {run_id}")
        
        # Sort by epoch number (assuming format: ckpt_epoch_X_valid_loss_Y.ckpt)
        def get_epoch(ckpt_path):
            try:
                name = os.path.basename(ckpt_path)
                epoch = int(name.split('_')[2])
                return epoch
            except:
                return -1
        
        checkpoints.sort(key=get_epoch, reverse=True)
        artifact_path = checkpoints[0]
        logging.info(f"Downloading latest checkpoint: {artifact_path}")
    
    try:
        local_path = client.download_artifacts(run_id, artifact_path, output_dir)
        logging.info(f"Downloaded checkpoint to: {local_path}")
        return local_path
    except Exception as e:
        logging.error(f"Error downloading checkpoint: {e}")
        raise

def get_run_info(run_id: str) -> dict:
    """Get information about an MLflow run."""
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)
    
    info = {
        "run_id": run_id,
        "status": run.info.status,
        "start_time": run.info.start_time,
        "end_time": run.info.end_time,
        "params": run.data.params,
        "metrics": {k: v for k, v in run.data.metrics.items() if 'valid' in k or 'auc' in k.lower()}
    }
    return info

def main():
    parser = argparse.ArgumentParser(description="Download checkpoint from MLflow")
    parser.add_argument("--run_id", required=True, help="MLflow run ID")
    parser.add_argument("--output_dir", default="/tmp/pisa_checkpoints", help="Directory to save checkpoint")
    parser.add_argument("--checkpoint", default=None, help="Specific checkpoint name to download")
    parser.add_argument("--best", action="store_true", help="Download the best model checkpoint")
    parser.add_argument("--list", action="store_true", help="List available checkpoints without downloading")
    parser.add_argument("--info", action="store_true", help="Show run information")
    
    args = parser.parse_args()
    
    if args.info:
        info = get_run_info(args.run_id)
        print("\n=== Run Information ===")
        print(f"Run ID: {info['run_id']}")
        print(f"Status: {info['status']}")
        print(f"\nKey Metrics:")
        for k, v in info['metrics'].items():
            print(f"  {k}: {v}")
        print(f"\nKey Parameters:")
        for k in ['epochs', 'lr', 'batch_size', 'data_dir']:
            if k in info['params']:
                print(f"  {k}: {info['params'][k]}")
        return
    
    if args.list:
        print(f"\n=== Available Checkpoints for Run {args.run_id} ===")
        checkpoints = list_checkpoints(args.run_id)
        if checkpoints:
            for ckpt in sorted(checkpoints):
                print(f"  - {os.path.basename(ckpt)}")
        else:
            print("  No checkpoints found")
        
        # Also check for best model
        client = mlflow.tracking.MlflowClient()
        try:
            best_artifacts = client.list_artifacts(args.run_id, "best_ckpt")
            if best_artifacts:
                print(f"\n  Best model available: best_ckpt/best_model.ckpt")
        except:
            pass
        return
    
    # Download checkpoint
    local_path = download_checkpoint(
        run_id=args.run_id,
        output_dir=args.output_dir,
        checkpoint_name=args.checkpoint,
        use_best=args.best
    )
    
    print(f"\n=== Resume Training Command ===")
    print(f"sbatch --export=ALL,CHECKPOINT_PATH={local_path},MLFLOW_RUN_ID={args.run_id},EPOCHS=10 resume_train.sh")

if __name__ == "__main__":
    main()
