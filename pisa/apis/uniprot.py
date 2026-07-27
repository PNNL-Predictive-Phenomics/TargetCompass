import requests
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

QUERY_BASE = "reviewed:true+AND+accession:{uniprot}&fields=sequence"
DEFAULT_HEADERS = {
    'Accept': 'application/json',
    'Content-Type': 'application/json'
}

# extra {} bracket escape in case we want to add anything to the query base but keep uniprot as a format variable
DEFAULT_QUERY = QUERY_BASE.format(uniprot = "{uniprot}")

def fetch_uniprot(uniprots, headers = DEFAULT_HEADERS, payload = {}, query_body=DEFAULT_QUERY):
    """Fetch uniprot information for a list of uniprot ids using the uniprot REST API.

    Args:
        uniprots (List[str]): A list of uniprot accession numbers to query.  Other query forms (like uniprot id) will still return results, but may be too large to handle.
        headers (dict): Headers to pass to the request. Defaults to DEFAULT_HEADERS.
        payload (dict, optional): Data payload to pass to the request. Defaults to {}.
        query_body (str, optional): Query string following the `query` header parameter of the uniprot API query. Defaults to DEFAULT_QUERY.

    Returns:
        List[List[dict]]: A list of results per uniprot query.  Each result is a list of dictionaries with results returned from searching for that uniprot accession number.
    """
    all_results = []

    for uniprot in uniprots:
        logger.info(f"Fetching uniprot information for {uniprot}")
        
        url = f"https://rest.uniprot.org/uniprotkb/search?query={query_body.format(uniprot=uniprot)}"

        r = requests.request("GET", url, headers=headers, data=payload)
        
        json_response = r.json()
        
        all_results.append(json_response['results'])

    return all_results

def get_gene_name(res, query_gene):
    """Parse the output of a uniprot query to get the gene name.
    Args:
        res (dict):  A dictionary from the json response of a query to the uniprot api.  This is probably one element of the list returned from uniprot in the 'results' key.
        query_gene (str):  A gene name identifier (ordered locus name).

    Returns:
        str:  The found gene if a match is found in the query result, or None if not.
    """
    genes = res.get("genes")
    if len(genes or "") > 0:
        for gene in genes:
            if gene.get("orderedLocusNames"):
                lnames = gene.get("orderedLocusNames")
                for l in lnames:
                    if l['value'] == query_gene:
                        return l['value']
            
    return None

def get_xref_id(res, query_xref_id):
    """Parse the output of a uniprot query to get the molecule identifier in a crossreferenced database
    Args:
        res (dict):  A dictionary from the json response of a query to the uniprot api.  This is probably one element of the list returned from uniprot in the 'results' key.
        query_xref_id (str):  A biomolecule identifier from a cross-referenced database.

    Returns:
        str:  The found cross-referenced biomolecule identifier if a match is found in the query result, or None if not.
    """
    xrefs = res.get('uniProtKBCrossReferences')
    if len(xrefs or "") > 0:
        for x in xrefs:
            dbid = x.get("id")
            if dbid:
                if dbid == query_xref_id:
                    return dbid
                    
    return None