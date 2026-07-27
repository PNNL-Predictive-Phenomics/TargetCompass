import polars as pl
import hydra
from omegaconf import DictConfig
import os

import logging
logging.basicConfig(level = logging.INFO)
logger = logging.getLogger(__name__)

@hydra.main(config_path="./cfg", config_name = "config", version_base="1.3") 
def main(cfg: DictConfig) -> None:
    stitch_batch = pl.read_csv_batched(cfg.csv_path, separator = "\t", batch_size=cfg.batch_size)

    cur_batch = stitch_batch.next_batches(10)

    batch_idx = 0
    rows_written = 0

    while len(cur_batch) > 0:
        for i, b in enumerate(cur_batch):
            b.write_parquet(os.path.join(cfg.out_dir, f"batch-{batch_idx}-chunk-{i}.parquet"))
            rows_written += b.shape[0]

        batch_idx += 1
        logger.info(f"Batch {batch_idx} written, total rows: {rows_written}")

        cur_batch = stitch_batch.next_batches(10)

if __name__ == "__main__":
    main()
