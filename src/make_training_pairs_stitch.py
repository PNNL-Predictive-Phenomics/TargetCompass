import polars as pl
import re
import requests
import os
import datetime

from pisa.apis.uniprot import get_gene_name, get_xref_id, DEFAULT_HEADERS
from pisa.apis.pubchem import fetch_pubchem_compound

import hydra
from omegaconf import DictConfig
import tqdm
import logging

logging.basicConfig(level = logging.INFO)
logger = logging.getLogger(__name__)

@hydra.main(config_path="./cfg", config_name = "config", version_base="1.3") 
def main(cfg: DictConfig) -> None:
    stitch_batch = pl.read_csv_batched(cfg.csv_path, separator = "\t", batch_size=cfg.batch_size, raise_if_empty=False)

    cur_batch = stitch_batch.next_batches(cfg.n_batch)

    if not cfg.checkpoint:
        # create an empty dataframe with the columns we are looking for
        full_df = cur_batch[0].clear()
        full_df = full_df.with_columns(
            smiles = pl.Series(dtype = pl.String),
            sequence = pl.Series(dtype = pl.String),
            uniprot = pl.Series(dtype = pl.String)
        )
    else:
        logger.info(f"Loading previously processed examples from {cfg.checkpoint}.")
        full_df = pl.read_parquet(cfg.checkpoint)
        compare_df = full_df.clone()
        cur_comp_rows = compare_df.shape[0]

    cids = []
    cur_iter = 0
    compare_len = cfg.write_frequency

    thetime = datetime.datetime.now().strftime("%Y-%m-%d:%H:%M")
    out_file = os.path.join(cfg.out_dir, f"stitch-{'-'.join(cfg.evidence_types)}-{thetime}.parquet")

    while cur_batch and (full_df.shape[0] < cfg.max_rows):
        if not len(cur_batch or '') > 0:
            logging.info(f"Found batch with length 0 at batch chunk ({cur_iter-cfg.n_batch}, {cur_iter})")
            cur_iter += cfg.n_batch
            cur_batch = stitch_batch.next_batches(cfg.n_batch)
            continue

        # filter on various evidence types in the stitch database
        filter_exprs = []

        for et in cfg.evidence_types:
            filter_exprs.append(pl.col(et) > 0)

        for i in range(len(cur_batch)):
            # cur_batch[i] = cur_batch[i].filter(
            #     *filter_exprs
            # )

            cur_batch[i] = cur_batch[i].filter(
                pl.col("experimental_direct") == 0,
                pl.col("experimental_transferred") > 0
            )

            if cfg.checkpoint:
                if compare_df.shape[0] > 0:
                    # remove ones we've already processed
                    tmp_anti = cur_batch[i].join(compare_df, how = "anti", on = ['chemical', 'protein'])

                    # also remove those rows from compare_df
                    compare_df = compare_df.join(cur_batch[i], how = "anti", on = ['chemical', 'protein'])

                    new_comp_rows = compare_df.shape[0]

                    if new_comp_rows != cur_comp_rows:
                        logger.info(f"Found {cur_comp_rows - new_comp_rows} rows that were already processed, leaving {new_comp_rows} in the checkpoint dataframe.")
                        cur_comp_rows = new_comp_rows

                    cur_batch[i] = tmp_anti.clone()



            # if we found rows matching our filtering criteria...
            if cur_batch[i].shape[0] > 0:
                cids_orig =  cur_batch[i].unique('chemical')['chemical'].to_list()
                cids = [re.search("[0-9]+$", el).group(0) for el in cids_orig]

                all_smiles = []

                with tqdm.tqdm(total=len(cids), desc="Retrieving CIDS from Pubchem...") as pbar:
                    for j in range(0, len(cids), cfg.n_pubchem):
                        cids_str = ",".join(cids[j:j+cfg.n_pubchem])
                        smiles_json = fetch_pubchem_compound(cids_str)

                        if not smiles_json.get("PropertyTable"):
                            all_smiles.extend([None] * len(cids[j:j+cfg.n_pubchem]))
                            continue

                        smiles_json = smiles_json["PropertyTable"]["Properties"]
                        if len(smiles_json) != len(cids[j:j+cfg.n_pubchem]):
                            logger.warning(f"Oh no!  Did not find a SMILES string for every CID among {",".join(cids[j:j+cfg.n_pubchem])}")

                        tmp_smiles = [el['CanonicalSMILES'] for el in smiles_json]
                        all_smiles.extend(tmp_smiles)

                        pbar.update(cfg.n_pubchem)

                logger.info(f"Retrieved {len(all_smiles)} SMILES strings.")

                tmp_df = pl.DataFrame(
                    {
                        'chemical':cids_orig,
                        'smiles':all_smiles
                    }
                )

                cur_batch[i] = cur_batch[i].join(
                    tmp_df,
                    on = "chemical",
                    how = "left"
                )

                # get proteins
                proteins_orig = cur_batch[i].unique('protein')['protein'].to_list()

                # some identifiers have the form <prefix>.<id> where <id> is something searchable in the uniprot api like genes.
                proteins_search = [el.split(".")[-1] for el in proteins_orig]

                url = "https://rest.uniprot.org/uniprotkb/search?query={proteins_query}"

                seqs = []
                uniprots = []

                with tqdm.tqdm(total=len(proteins_search), desc="Retrieving sequences from UniProt...") as pbar:
                    for j in range(0, len(proteins_search), cfg.n_uniprot):
                        # the 'split' version of the search string, for exact matches to e.g. gene
                        batch = proteins_search[j:j+cfg.n_uniprot]

                        # sometimes we have to look for the identifiers in cross-reference
                        batch_xref = proteins_orig[j:j+cfg.n_uniprot]

                        # search for both exact field matches, and xref matches
                        proteins_query = "+OR+".join(["gene:"+el for el in batch] + ["xref:" + el for el in batch_xref])

                        r = requests.request("GET", url.format(proteins_query = proteins_query), headers=DEFAULT_HEADERS, data={})

                        # get a bad response?  move along!
                        try:
                            r.raise_for_status()
                        except:
                            continue

                        # also for a successful, but empty response
                        if r.status_code == 204:
                            continue

                        result = r.json()['results']

                        for prot, prot_xref in zip(batch, batch_xref):
                            # get the sequence of the corresponding thingy
                            entry = list(filter(lambda x: get_gene_name(x, prot), result))

                            # also try searching for xrefs if we didn't find it by exact gene identifier
                            if len(entry) == 0:
                                entry = list(filter(lambda x: get_xref_id(x, prot_xref), result))

                            if len(entry) > 0:
                                seqs.append(entry[0]['sequence']['value'])
                                uniprots.append(entry[0]['uniProtkbId'])
                            else:
                                seqs.append(None)
                                uniprots.append(None)

                        pbar.update(cfg.n_uniprot)

                logger.info(f"Retrieved {len(seqs)} amino acid sequences.")

                tmp_df = pl.DataFrame(
                    {
                        "protein": proteins_orig,
                        "sequence": seqs,
                        "uniprot": uniprots
                    }
                )

                cur_batch[i] = cur_batch[i].join(
                    tmp_df,
                    on = 'protein',
                    how = 'left'
                )

                cur_batch[i] = cur_batch[i].filter(
                    pl.col("smiles").is_not_null(),
                    pl.col("sequence").is_not_null()
                )

                if cur_batch[i].shape[0] > 0:
                    full_df = full_df.vstack(cur_batch[i])

        logger.info(f"finished processing batches {cur_iter}:{cur_iter+cfg.n_batch}, total records: {full_df.shape[0]}")
        cur_iter += cfg.n_batch
        cur_batch = stitch_batch.next_batches(cfg.n_batch)
        
        if full_df.shape[0] > compare_len:
            full_df.write_parquet(out_file)
            logging.info(f"writing parquet with {full_df.shape[0]} rows to ({out_file})")
            compare_len += cfg.write_frequency

    full_df.write_parquet(out_file)

if __name__ == "__main__":
    main()
