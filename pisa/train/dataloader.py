import torch
from torch.utils.data import Dataset
import polars as pl

class ContrastiveLoader(Dataset):
    def __init__(self, parquet_path, max_seq_len = None):
        self.table_data = pl.read_parquet(parquet_path)

        if max_seq_len is not None:
            self.table_data = truncate_seqs(self.table_data, maxlen=max_seq_len)

    def __len__(self):
        return self.table_data.shape[0]
    
    def __getitem__(self, idx):
        return self.table_data.row(idx, named=True)

# Currently the same as ContrastiveLoader, separate class in case we need to add different functionality.
class BinaryLoader(Dataset):
    def __init__(self, parquet_path, max_seq_len = None, labels = True, **kwargs):
        read_tbl = pl.read_parquet(parquet_path)

        if labels is True:
            self.table_data = make_labels(read_tbl, **kwargs)
        else:
            self.table_data = read_tbl

        if max_seq_len is not None:
            self.table_data = truncate_seqs(self.table_data, maxlen=max_seq_len)

    def __len__(self):
        return self.table_data.shape[0]
    
    def __getitem__(self, idx):
        return self.table_data.row(idx, named=True)

def make_labels(df, y_soft_pos=0.9, y_soft_neg=0.1):
    """Make (0,1) labels for binary-cross entropy classification tasks
    
    Args:
        df (pl.DataFrame):  A polars dataframe with the columns 'target_type' and 'data_src'
        y_soft_pos (float):  The value to assign to 'soft positives' (STITCH Inferred) for classification. Default 0.9.
        y_soft_neg (float):  The value to assign to 'soft negatives' (Docking, DUD-E) for classification. Default 0.1.

    Returns:
        pl.DataFrame:  A polars dataframe with the column 'y' indicating the labels for a binary cross entropy loss.
    """
    df = df.with_columns(
        y = (
            pl.when(pl.col("data_src").is_in(["STITCH (Direct)", "TTD"]))
            .then(pl.lit(1.))
            .when(pl.col("data_src").is_in(['Docking', 'DUD-E']))
            .then(pl.lit(y_soft_neg))
            .when(pl.col("data_src").is_in(['STITCH (Inferred)']))
            .then(pl.lit(y_soft_pos))
            .when(pl.col("target_type") == "Negative")
            .then(pl.lit(0.))
            .when((pl.col("data_src") == "BioSNAP") & (pl.col("target_type") == "Positive")).then(pl.lit(1.))
            .when((pl.col("data_src") == "BioSNAP") & (pl.col("target_type") == "Negative")).then(pl.lit(0.))
        )
    )

    return df

def truncate_seqs(df, maxlen = 1024):
    """Truncate sequences to a maximum length.

    Args:
        df (pl.DataFrame): A polars dataframe with a column 'sequence' containing sequences to be truncated.
        maxlen (int): The maximum length to truncate sequences to.

    Returns:
        pl.DataFrame: A polars dataframe with sequences truncated to the specified maximum length.
    """
    df = (
        df
        .with_columns(
            len = pl.col('sequence').map_elements(len, return_dtype=pl.Int64)
        )
        .filter(
            pl.col("len") <= maxlen
        )
        .drop('len')
    )

    return df