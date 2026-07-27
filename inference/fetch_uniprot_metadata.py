#!/usr/bin/env python
"""Fetch UniProt annotations for the proteins used in PISA training.

This is the slow, network-bound step split out of ``embedding_analysis.ipynb``.
It (1) rebuilds a ``sequence -> uniprot`` map from the upstream source parquets
(the final training splits dropped the ``uniprot`` column), (2) fetches
annotations from the UniProt REST API with retries + batching, and (3) caches
the result to ``inference/embeddings/uniprot_metadata.parquet`` for the notebook
to read.

Usage
-----
    python inference/fetch_uniprot_metadata.py                 # full run
    python inference/fetch_uniprot_metadata.py --max 2000      # quick test
    python inference/fetch_uniprot_metadata.py --force         # ignore cache
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import polars as pl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --- Paths (relative to this file so it runs from anywhere) ---
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "processed"
EMB_DIR = HERE / "embeddings"
PROT_DIR = EMB_DIR / "esm2_t33_650M_cls"
DEFAULT_OUT = EMB_DIR / "uniprot_metadata.parquet"

# Upstream source parquets that still carry both `sequence` and `uniprot`.
SOURCE_PARQUETS = [
    DATA / "STITCH" / "direct_pairs_with_canonical_smiles.parquet",
    DATA / "STITCH" / "inferred_pairs_with_canonical_smiles.parquet",
    DATA / "docking" / "docking_pairs_with_canonical_smiles.parquet",
]

UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/search"
FIELDS = "accession,id,organism_name,protein_families,go_f,keyword,length,ec"

# Columns we always emit, so downstream merges never KeyError on `uniprot`.
META_COLUMNS = ["uniprot", "organism", "keyword_top", "family", "length"]


def build_seq2uni() -> pd.DataFrame:
    """Build a deduplicated sequence -> uniprot map from source parquets."""
    frames = []
    for f in SOURCE_PARQUETS:
        if not f.exists():
            print(f"  skip (missing): {f.name}")
            continue
        cols = pl.read_parquet_schema(f)
        if "sequence" in cols and "uniprot" in cols:
            frames.append(pl.read_parquet(f, columns=["sequence", "uniprot"]))
        else:
            print(f"  skip (no uniprot column): {f.name}")
    if not frames:
        raise RuntimeError("No source parquet with sequence+uniprot found.")
    seq2uni = (
        pl.concat(frames)
        .drop_nulls("uniprot")
        .unique(subset=["sequence"])
        .to_pandas()
    )
    print(f"  seq->uniprot map size: {len(seq2uni)}")
    return seq2uni


def embedded_sequences() -> pd.DataFrame:
    """Load the sequences that were actually embedded (index parquet)."""
    idx_path = PROT_DIR / "sequences.parquet"
    if not idx_path.exists():
        raise FileNotFoundError(f"Missing embedding index: {idx_path}")
    return pl.read_parquet(idx_path, columns=["sequence"]).to_pandas()


def make_session() -> requests.Session:
    """A requests session with retry/backoff for transient failures."""
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"Accept": "application/json"})
    return session


def _query_token(identifier: str) -> str:
    """Build the right query token.

    Our ``uniprot`` column stores UniProtKB *entry names* (e.g. ``RL36_THET8``,
    ``A0A0J9YYA3_HUMAN``) rather than accessions, so entries with an underscore
    are queried via the ``id:`` (entry name) field; anything else is treated as
    a primary ``accession:``.
    """
    if "_" in identifier:
        return f"id:{identifier}"
    return f"accession:{identifier}"


def parse_result(res: dict) -> dict:
    kws = [k.get("name") for k in res.get("keywords", []) if k.get("name")]
    fam = next(
        (c.get("value") for c in res.get("comments", [])
         if c.get("commentType") == "SIMILARITY"),
        None,
    )
    return {
        # Key on the entry name so it merges with our seq->uniprot map, which
        # stores entry names. Keep the accession as an extra column.
        "uniprot": res.get("uniProtkbId"),
        "accession": res.get("primaryAccession"),
        "organism": (res.get("organism") or {}).get("scientificName"),
        "keyword_top": kws[0] if kws else None,
        "family": fam,
        "length": (res.get("sequence") or {}).get("length"),
    }


def fetch_uniprot(accessions, session, batch_size=200, sleep=0.2):
    """Fetch annotations for a list of accessions in batches."""
    try:
        from tqdm import tqdm
        batches = range(0, len(accessions), batch_size)
        batches = tqdm(batches, desc="UniProt", unit="batch")
    except ImportError:
        batches = range(0, len(accessions), batch_size)

    rows = []
    for i in batches:
        batch = accessions[i:i + batch_size]
        query = " OR ".join(_query_token(a) for a in batch)
        url = f"{UNIPROT_URL}?query={quote(query)}&fields={FIELDS}&format=json&size={len(batch)}"
        try:
            r = session.get(url, timeout=60)
            r.raise_for_status()
            for res in r.json().get("results", []):
                rows.append(parse_result(res))
        except Exception as e:  # noqa: BLE001 - keep going on transient errors
            print(f"  batch {i}-{i + len(batch)} failed: {e}")
        time.sleep(sleep)

    df = pd.DataFrame(rows)
    # Guarantee schema even if everything failed, so downstream never KeyErrors.
    if df.empty:
        df = pd.DataFrame(columns=META_COLUMNS)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max", type=int, default=None,
                    help="Cap number of accessions (quick test).")
    ap.add_argument("--batch-size", type=int, default=100,
                    help="Accessions per request (UniProt caps OR clauses ~100).")

    ap.add_argument("--sleep", type=float, default=0.2,
                    help="Politeness delay between requests (seconds).")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true",
                    help="Refetch even if the output cache exists.")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        existing = pd.read_parquet(args.out)
        print(f"Cache already exists: {args.out} ({existing.shape}). "
              f"Use --force to refetch.")
        return

    t0 = time.time()
    print("Building sequence -> uniprot map from source parquets...")
    seq2uni = build_seq2uni()

    print("Loading embedded protein sequences...")
    seqs = embedded_sequences()
    merged = seqs.merge(seq2uni, on="sequence", how="left")
    coverage = merged["uniprot"].notna().mean()
    accs = merged["uniprot"].dropna().unique().tolist()
    print(f"  embedded sequences: {len(seqs)} | mapped: {len(accs)} "
          f"| coverage: {coverage:.3f}")

    if args.max:
        accs = accs[:args.max]
        print(f"  capped to {len(accs)} accessions (--max).")

    print(f"Fetching UniProt metadata for {len(accs)} accessions "
          f"(batch_size={args.batch_size})...")
    session = make_session()
    meta = fetch_uniprot(accs, session, batch_size=args.batch_size, sleep=args.sleep)

    if meta.empty or "uniprot" not in meta.columns or meta["uniprot"].notna().sum() == 0:
        raise RuntimeError(
            "UniProt fetch returned no usable rows; NOT writing an empty cache. "
            "Check network / API availability and retry."
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(args.out)
    dt = time.time() - t0
    print(f"Wrote {args.out} ({meta.shape}) in {dt/60:.1f} min. "
          f"Annotations found for {meta['uniprot'].nunique()} accessions.")


if __name__ == "__main__":
    main()
