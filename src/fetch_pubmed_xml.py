from __future__ import annotations
 
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
 
from Bio import Entrez
 
# --- NCBI identification (email is required by their usage policy) -----------
Entrez.email = "navyapolu11@gmail.com"
Entrez.tool = "TransplantLens"
 
# Optional but recommended: raises the rate limit from 3/sec to 10/sec.
# Get one free at https://www.ncbi.nlm.nih.gov/account/  ->  Settings -> API Key Management
Entrez.api_key = os.environ.get(
"NCBI_API_KEY", "256b8f86a8d7e02de6305de3b18bb4c1f609")  # type: ignore[assignment]  # noqa: E501 or None
 
QUERY_NAME = "broad_perfusion_transplant"
 
QUERY = """
(
 (
  "normothermic machine perfusion"[Title/Abstract]
  OR "normothermic kidney perfusion"[Title/Abstract]
  OR "kidney machine perfusion"[Title/Abstract]
)
AND
(
  kidney[Title/Abstract]
  OR renal[Title/Abstract]
)
AND
(
  viability[Title/Abstract]
  OR assessment[Title/Abstract]
  OR biomarker*[Title/Abstract]
  OR function[Title/Abstract]
  OR "graft outcome"[Title/Abstract]
)
AND hasabstract[text]
AND english[lang]
"""
 
MAX_RESULTS = 1000
BATCH_SIZE = 100
MAX_RETRIES = 3
 
OUTPUT_DIR = Path("data/raw/pubmed_xml")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
 
# Without an API key NCBI allows 3 requests/sec; with one, 10/sec.
REQUEST_DELAY = 0.15 if Entrez.api_key else 0.4
 
 
def normalize_query(query: str) -> str:
    """Collapse the multi-line query into a single whitespace-separated line."""
    return " ".join(query.split())
 
 
def search_with_history(query: str, max_results: int) -> dict:
    """Run ESearch with usehistory so EFetch can pull batches by cursor."""
    with Entrez.esearch(
        db="pubmed",
        term=query,
        retmax=max_results,
        sort="relevance",
        usehistory="y",
    ) as handle:
        result = Entrez.read(handle)
 
    total_matched = int(result["Count"])
    retrieved = len(result["IdList"])
    print(f"PubMed matched {total_matched} records; retrieving {retrieved}.")
 
    return {
        "count": retrieved,
        "webenv": result["WebEnv"],
        "query_key": result["QueryKey"],
        "idlist": result["IdList"],
    }
 
 
def fetch_batch(webenv: str, query_key: str, start: int, size: int) -> bytes:
    """EFetch one batch, retrying on transient network/server errors."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with Entrez.efetch(
                db="pubmed",
                retmode="xml",
                retstart=start,
                retmax=size,
                webenv=webenv,
                query_key=query_key,
            ) as handle:
                # NOTE: this is bytes, not str -- that was the original bug.
                return handle.read()
        except (HTTPError, URLError) as exc:
            if attempt == MAX_RETRIES:
                raise
            backoff = 2 ** attempt
            print(f"  attempt {attempt} failed ({exc}); retrying in {backoff}s")
            time.sleep(backoff)
 
    raise RuntimeError("unreachable")
 
 
def download_xml_batches(search: dict) -> None:
    total = search["count"]
    if total == 0:
        print("No records matched the query; nothing to download.")
        return
 
    for start in range(0, total, BATCH_SIZE):
        batch_number = start // BATCH_SIZE + 1
        size = min(BATCH_SIZE, total - start)
        output_path = OUTPUT_DIR / f"{QUERY_NAME}_batch_{batch_number:03d}.xml"
 
        if output_path.exists() and output_path.stat().st_size > 0:
            print(f"Skipping existing {output_path.name}")
            continue
 
        xml_data = fetch_batch(
            search["webenv"], search["query_key"], start, size
        )
 
        # write_bytes, because efetch handles are binary in modern Biopython.
        output_path.write_bytes(xml_data)
        print(f"Saved {size} records to {output_path}")
 
        time.sleep(REQUEST_DELAY)
 
    print(f"Done. XML batches are in {OUTPUT_DIR.resolve()}")
 
 
if __name__ == "__main__":
    search = search_with_history(normalize_query(QUERY), MAX_RESULTS)
    download_xml_batches(search)
