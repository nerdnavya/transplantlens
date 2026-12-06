from __future__ import annotations
 
import gzip
import re
import xml.etree.ElementTree as ET
from pathlib import Path
 
import pandas as pd
from tqdm import tqdm
 
INPUT_DIR = Path("data/raw/pubmed_xml")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "papers.csv"
 
MIN_ABSTRACT_CHARS = 80
 
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
 
 
def clean_text(value: str | None) -> str:
    if not value:
        return ""
    # Normalise NBSP and friends before collapsing whitespace.
    return re.sub(r"\s+", " ", value.replace("\u00a0", " ")).strip()
 
 
def extract_text(element) -> str:
    """Flatten an element's text, including inline markup (<i>, <sub>, <sup>).
 
    itertext() must be joined with "" and NOT " ": PubMed titles and abstracts
    routinely contain inline tags with no surrounding whitespace, so joining on a
    space corrupts the text ("Hepato<i>cyte</i>" -> "Hepato cyte", "H<sub>2</sub>O"
    -> "H 2 O").
    """
    if element is None:
        return ""
    return clean_text("".join(element.itertext()))
 
 
def extract_pub_date(article) -> tuple[str, str]:
    """Return (display_date, year). Falls back to ArticleDate when PubDate is
    missing or has no usable year (ahead-of-print records)."""
    pub_date = article.find(".//JournalIssue/PubDate")
 
    if pub_date is not None:
        year = extract_text(pub_date.find("Year"))
        month = extract_text(pub_date.find("Month"))
        day = extract_text(pub_date.find("Day"))
        medline_date = extract_text(pub_date.find("MedlineDate"))
 
        if year:
            return " ".join(part for part in [year, month, day] if part), year
 
        if medline_date:
            year_match = re.search(r"\b(19|20)\d{2}\b", medline_date)
            return medline_date, year_match.group(0) if year_match else ""
 
    article_date = article.find("ArticleDate")
    if article_date is not None:
        year = extract_text(article_date.find("Year"))
        month = extract_text(article_date.find("Month"))
        day = extract_text(article_date.find("Day"))
        if year:
            return " ".join(part for part in [year, month, day] if part), year
 
    return "", ""
 
 
def format_author(author) -> str:
    collective_name = extract_text(author.find("CollectiveName"))
    if collective_name:
        return collective_name
 
    last_name = extract_text(author.find("LastName"))
    fore_name = extract_text(author.find("ForeName"))
    initials = extract_text(author.find("Initials"))
 
    if last_name and fore_name:
        return f"{fore_name} {last_name}"
    if last_name and initials:
        # Don't silently drop initials when ForeName is absent.
        return f"{last_name} {initials}"
    return last_name or initials or ""
 
 
def extract_authors(article) -> str:
    authors = [format_author(a) for a in article.findall(".//AuthorList/Author")]
    return "; ".join(author for author in authors if author)
 
 
def extract_abstract(article) -> str:
    sections = []
 
    for abstract_part in article.findall(".//Abstract/AbstractText"):
        text = extract_text(abstract_part)
        if not text:
            continue
 
        # Label may be absent but NlmCategory still carries the section name.
        label = (
            abstract_part.attrib.get("Label")
            or abstract_part.attrib.get("NlmCategory")
            or ""
        ).strip()
 
        if label.upper() in {"", "UNASSIGNED", "UNLABELLED"}:
            sections.append(text)
        else:
            sections.append(f"{label}: {text}")
 
    return " ".join(sections)
 
 
def extract_mesh_terms(citation) -> str:
    mesh_terms = []
 
    for heading in citation.findall(".//MeshHeadingList/MeshHeading"):
        descriptor_text = extract_text(heading.find("DescriptorName"))
        if not descriptor_text:
            continue
 
        qualifiers = [
            extract_text(q) for q in heading.findall("QualifierName") if extract_text(q)
        ]
 
        mesh_terms.append(
            f"{descriptor_text} / {', '.join(qualifiers)}" if qualifiers else descriptor_text
        )
 
    return "; ".join(mesh_terms)
 
 
def extract_keywords(citation) -> str:
    keywords = [
        extract_text(keyword)
        for keyword in citation.findall(".//KeywordList/Keyword")
        if extract_text(keyword)
    ]
    # Preserve order but drop case-insensitive duplicates across KeywordLists.
    seen, unique = set(), []
    for keyword in keywords:
        key = keyword.lower()
        if key not in seen:
            seen.add(key)
            unique.append(keyword)
    return "; ".join(unique)
 
 
def extract_publication_types(article) -> str:
    types = [
        extract_text(pub_type)
        for pub_type in article.findall(".//PublicationTypeList/PublicationType")
        if extract_text(pub_type)
    ]
    return "; ".join(types)
 
 
def extract_article_ids(pubmed_article) -> tuple[str, str]:
    doi = ""
    pmc_id = ""
 
    for article_id in pubmed_article.findall(".//ArticleIdList/ArticleId"):
        id_type = article_id.attrib.get("IdType", "").lower()
        id_value = extract_text(article_id)
 
        if id_type == "doi" and not doi:
            doi = id_value
        elif id_type == "pmc" and not pmc_id:
            pmc_id = id_value
 
    if not doi:
        # Fallback: DOIs also live on Article/ELocationID.
        for elocation in pubmed_article.findall(".//ELocationID"):
            if elocation.attrib.get("EIdType", "").lower() == "doi":
                doi = extract_text(elocation)
                break
 
    return doi, pmc_id
 
 
def build_search_text(*parts: str) -> str:
    """Join only the non-empty parts, so missing fields don't leave '. . .' noise."""
    return clean_text(". ".join(part for part in parts if part))
 
 
def parse_article(pubmed_article, source_file: str) -> dict:
    citation = pubmed_article.find("MedlineCitation")
    if citation is None:
        return {}
 
    article = citation.find("Article")
    if article is None:
        return {}
 
    pmid_element = citation.find("PMID")
    pmid = extract_text(pmid_element)
 
    pmid_version = 1
    if pmid_element is not None:
        try:
            pmid_version = int(pmid_element.attrib.get("Version", "1"))
        except ValueError:
            pmid_version = 1
 
    title = extract_text(article.find("ArticleTitle"))
    abstract = extract_abstract(article)
    journal = extract_text(article.find(".//Journal/Title"))
    publication_date, publication_year = extract_pub_date(article)
    authors = extract_authors(article)
    mesh_terms = extract_mesh_terms(citation)
    keywords = extract_keywords(citation)
    publication_types = extract_publication_types(article)
    doi, pmc_id = extract_article_ids(pubmed_article)
 
    return {
        "pmid": pmid,
        "pmid_version": pmid_version,
        "pmc_id": pmc_id,
        "doi": doi,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "journal": journal,
        "publication_date": publication_date,
        "publication_year": publication_year,
        "mesh_terms": mesh_terms,
        "keywords": keywords,
        "publication_types": publication_types,
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
        "source_file": source_file,
        "search_text": build_search_text(title, abstract, mesh_terms, keywords),
    }
 
 
def open_xml(path: Path):
    """PubMed baseline files ship gzipped; support both .xml and .xml.gz."""
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return open(path, "rb")
 
 
def iter_articles(path: Path):
    """Stream records with iterparse so a multi-GB baseline file never has to be
    held in memory all at once (ET.parse builds the whole tree)."""
    with open_xml(path) as handle:
        context = ET.iterparse(handle, events=("start", "end"))
        _, root = next(context)  # grab the root so we can detach finished records
 
        for event, element in context:
            if event == "end" and element.tag == "PubmedArticle":
                yield element
                # element.clear() alone still leaves empty siblings attached to the
                # root, so memory creeps up across a large file. Clearing the root
                # too keeps usage flat.
                element.clear()
                root.clear()
 
 
def main():
    xml_files = sorted(
        [p for p in INPUT_DIR.iterdir() if p.name.endswith((".xml", ".xml.gz"))]
    )
 
    if not xml_files:
        raise FileNotFoundError(
            f"No .xml or .xml.gz files found in: {INPUT_DIR.resolve()}"
        )
 
    rows = []
 
    for xml_file in tqdm(xml_files, desc="Parsing XML files"):
        try:
            for pubmed_article in iter_articles(xml_file):
                row = parse_article(pubmed_article, xml_file.name)
                if row:
                    rows.append(row)
        except (ET.ParseError, OSError, EOFError) as error:
            print(f"\nSkipping unreadable file: {xml_file.name}")
            print(f"Reason: {type(error).__name__}: {error}")
 
    df = pd.DataFrame(rows)
 
    if df.empty:
        raise ValueError("No PubMed records were parsed.")
 
    before_deduplication = len(df)
 
    for column in ["pmid", "title", "abstract"]:
        df[column] = df[column].fillna("")
 
    # Filter BEFORE deduplicating. Deduplicating first can keep a junk copy of a
    # PMID (e.g. one with no abstract) and then delete it at the filter step,
    # losing the good copy entirely.
    df = df[df["pmid"].str.len() > 0]
    df = df[df["title"].str.len() > 0]
    df = df[df["abstract"].str.len() >= MIN_ABSTRACT_CHARS]
 
    dropped_unusable = before_deduplication - len(df)
 
    # Keep the highest PMID Version so corrected records win over superseded ones,
    # rather than whichever copy happened to be parsed first.
    df = df.sort_values("pmid_version").drop_duplicates(subset=["pmid"], keep="last")
 
    duplicates_removed = before_deduplication - dropped_unusable - len(df)
 
    df = df.sort_values("pmid").reset_index(drop=True)
    df = df.drop(columns=["pmid_version"])
 
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
 
    print("\nParsing complete.")
    print(f"Raw records parsed:      {before_deduplication}")
    print(f"Dropped (unusable):      {dropped_unusable}")
    print(f"Dropped (duplicate PMID):{duplicates_removed}")
    print(f"Unique usable records:   {len(df)}")
    print(f"Saved clean dataset to:  {OUTPUT_FILE.resolve()}")
    print("\nColumns:")
    print(", ".join(df.columns.tolist()))
 
    print("\nFirst 3 papers:")
    print(
        df[["pmid", "title", "journal", "publication_year", "publication_types"]]
        .head(3)
        .to_string(index=False)
    )
 
 
if __name__ == "__main__":
    main()