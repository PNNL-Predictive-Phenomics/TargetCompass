import requests
import logging

logging.basicConfig(level = logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    'Accept': 'application/json',
    'Content-Type': 'application/json'
}
DEFAULT_PAYLOAD = {}
BASE_URL = BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/"
DEFAULT_QUERY = "compound/cid/{cids}/property/{properties}/JSON"
DEFAULT_PROPERTIES = "CanonicalSMILES"

def fetch_pubchem_compound(cids, properties = DEFAULT_PROPERTIES, query = DEFAULT_QUERY, headers = DEFAULT_HEADERS, payload = DEFAULT_PAYLOAD):
    rest_target = BASE_URL + query.format(cids = cids, properties=properties)

    r = requests.request('GET', rest_target, headers = headers, data = payload)

    if not r.ok:
        logger.warning(f"No response from pubchem api for cids starting with {','.join(cids.split(",")[:5])}")

    out_json = r.json()

    return out_json
