"""Build the two vector stores: the law (12 kap. jordabalken) and earlier cases.

Embedded: the text that describes a rule or a dispute.
Metadata: everything used to filter, cite or display a result.

    python -m src.RAG.build_vector_store                 # both stores
    python -m src.RAG.build_vector_store cases           # only one of them
"""

import argparse
import re
from pathlib import Path

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.data.build_eval_set import (
    cited_provisions,
    expand_sections,
    gold_label,
    load_excluded_cases,
    load_test_set,
    split_sections,
)
from src.RAG.retriever import Source, get_vector_store

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

LAGEN_JSON_PATH = DATA_DIR / "legislation" / "sfs-1970-994-k12.jsonl"

CASES_JSON_PATH = DATA_DIR / "cases" / "RAG_cases.jsonl"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 1000
LAW_DATE = "2027-01-01"

INSTANCES = ("higher_instance", "lower_instance")

LAW_METADATA = ["id", "chapter", "section", "heading", "referenced_sections"]
CASES_METADATA = [
    "id",  
    "case_id",
    "instance",
    "section_type",
    "case_type",
    "decision_date",
    "outcome",
    "outcome_label",
    "cited_provisions",
]

# ------------WW---------------------------------------------------- legislation

def load_legislation() -> pd.DataFrame:
    data = pd.read_json(LAGEN_JSON_PATH, lines=True, dtype={"section": str})
    expires = data["text"].str.extract(r"^\s*/Upphör att gälla U:(\d{4}-\d{2}-\d{2})/")[0]
    starts = data["text"].str.extract(r"^\s*/Träder i kraft I:(\d{4}-\d{2}-\d{2})/")[0]

    in_force = (expires.isna() | (expires > LAW_DATE)) & (starts.isna() | (starts <= LAW_DATE))
    data = data[in_force].copy()

    # remove the marker so it isn't embedded
    data["text"] = data["text"].str.replace(
        r"^\s*/(?:Upphör att gälla U|Träder i kraft I):\d{4}-\d{2}-\d{2}/\s*", "", regex=True
    )
    '''data["referenced_sections"] = [
        ""
        for text, section in zip(data["text"], data["section"])
    ]'''
    return data


# ---------------------------------------------------------------------- cases

# Sections with the dispute and the reasoning. Hovrätten's outcome is metadata.
EMBEDDED_SECTIONS = ("claims", "arguments", "evidence", "reasons")

# Use the full Hyresnämnden text when a section contains less text than the specified threshold.
MIN_SECTION_SHARE = 0.5
# A longer "outcome" from Hyresnämnden also holds its reasoning, so it is embedded
MAX_RULING_CHARS = 1000
# Shorter sections say nothing, e.g. "Parterna har vidhållit vad de anfört"
MIN_SECTION_CHARS = 80

# First match wins, so a case about two things gets the first one listed
CASE_TYPE_GROUPS = (
    ("förlängning av hyresavtal", r"förlängning"),
    ("lägenhetsbyte", r"lägenhetsbyte|\bbyte\b"),
    ("blockuthyrning", r"blockuthyrning"),  
    ("upplåtelse i andra hand", r"andra\s*hand"),
    ("medlemskap i bostadsrättsförening", r"medlemskap"),
    ("godkännande av förbättringsarbeten", r"förbättrings"),
    ("ingrepp i lägenhet", r"ingrepp"),
    ("överlåtelse av hyresrätt", r"överlåtelse"),
    ("åtgärdsföreläggande", r"åtgärdsföreläggande"),
    ("återbetalning av hyra", r"återbetalning"),
    ("uppskov med avflyttning", r"uppskov"),
    ("avstående från besittningsskydd", r"besittningsskydd"),
)

# Page numbers and the court's registration stamp
PAGE_NOISE = re.compile(r"\d{1,3}(?:\s*\(\d+\))?|(?:INKOM|MÅLNR|AKTBIL):?")
# The formalities that end a decision: how to appeal and who took part
SIGN_OFF = re.compile(
    r"Hovrättens\s+(?:beslut|avgörande)\s+får\s+(?:enligt|inte)\b"
    r"|I\s+avgörandet\s+har\b"
    r"|HUR\s+MAN\s+ÖVERKLAGAR"
    r"|Protokollet\s+(?:uppvisat|justerat)"
)
DISSENT = re.compile(r"skiljaktig", re.IGNORECASE)


def clean_case_type(raw: str | None) -> tuple[str, str]:
    """(text to embed, group to filter on). The raw value can go on into the next
    page, e.g. "Ingrepp i lägenhet\\n2" or "... HOVRÄTTENS AVGÖRANDE, se nästa sida"."""
    text = " ".join((raw or "").split())
    text = re.split(r"\s*HOVRÄTTENS\s+AVGÖRANDE|\s+\d+$", text, flags=re.IGNORECASE)[0]
    for group, pattern in CASE_TYPE_GROUPS:
        if re.search(pattern, text, re.IGNORECASE):
            return text, group
    return text, "övrigt"


def read_sections(text: str) -> dict[str, str]:
    """Section type -> text, without page numbers, stamps and formalities.

    "case_type" holds what follows after the case type itself. Hyresnämnden often
    has no more headings, so that is where the dispute is described."""
    sections: dict[str, list[str]] = {}
    signed_off = in_dissent = after_case_type_heading = False
    for section, is_heading, paragraph in split_sections(text):
        if is_heading:
            signed_off = in_dissent = False
            after_case_type_heading = section == "case_type"
            continue
        if after_case_type_heading:  # the case type itself
            after_case_type_heading = False
            continue
        if PAGE_NOISE.fullmatch(paragraph):
            continue
        if signed_off:
            # Only a dissenting opinion is of interest after the sign-off
            if not DISSENT.search(paragraph):
                continue
            signed_off, in_dissent = False, True

        end = SIGN_OFF.search(paragraph)
        if end:
            signed_off = True
            paragraph = paragraph[: end.start()].strip()
        if paragraph:
            sections.setdefault("dissent" if in_dissent else section, []).append(paragraph)
    return {section: "\n".join(parts) for section, parts in sections.items()}


def sections_to_embed(instance: str, sections: dict[str, str]) -> dict[str, str]:
    """Section type -> text to embed. Never the parties, addresses or the appealed
    decision, and never Hovrätten's outcome."""
    embed = {s: sections[s] for s in (*EMBEDDED_SECTIONS, "dissent") if s in sections}
    if instance == "higher_instance":
        return embed

    ruling = sections.get("outcome", "")
    if len(ruling) > MAX_RULING_CHARS:
        embed["outcome"] = ruling
    unsorted = sections.get("case_type", "")

    sorted_chars = sum(map(len, embed.values())) + (len(ruling) if "outcome" not in embed else 0)
    if sorted_chars < MIN_SECTION_SHARE * (sorted_chars + len(unsorted)) or not embed:
        # Without any heading at all, everything is in the preamble
        parts = [unsorted, ruling, *(t for s, t in embed.items() if s != "outcome")]
        text = "\n".join(part for part in parts if part) or sections.get("preamble", "")
        return {"full_text": text} if text else {}
    if unsorted:
        embed["other"] = unsorted
    return embed


def load_cases() -> pd.DataFrame:
    """One row per section of each instance in each case."""
    if not CASES_JSON_PATH.exists():
        raise FileNotFoundError(
            f"{CASES_JSON_PATH} is missing, run: python -m src.data.create_rag_cases"
        )
    data = pd.read_json(CASES_JSON_PATH, lines=True, convert_dates=False)

    leaked = set(data["id"]) & (load_excluded_cases() | set(load_test_set()))
    if leaked:
        raise ValueError(
            f"Test or excluded cases in {CASES_JSON_PATH.name}: {sorted(leaked)}. ")

    rows = []
    for case in data.to_dict("records"):
        sections = {i: read_sections(case[i]["text"] or "") for i in INSTANCES}
        higher = sections["higher_instance"]
        case_type_text, case_type = clean_case_type(case["case_type"])
        outcome = " ".join(higher.get("outcome", "").split())
        is_brl_case = "bostadsrättslag" in str(case)

        for instance in INSTANCES:
            embed = sections_to_embed(instance, sections[instance])
            if not embed:
                print(f"Skipping {case['id']} {instance}: no text")
            for section_type, text in embed.items():
                if len(text) < MIN_SECTION_CHARS:
                    continue
                rows.append({
                    "chunk_id": f"{case['id']}-{instance}-{section_type}",
                    "id": case["id"],
                    "case_id": case["id"],
                    "instance": instance,
                    "section_type": section_type,
                    "case_type": case_type,
                    # Hovrätten's date for both instances, since the outcome is shown
                    # with both. A number, because Chroma's $lt and $gt need one.
                    "decision_date": int(case["decision_date"].replace("-", "")),
                    "outcome": outcome,
                    "outcome_label": gold_label(outcome) or "oklart",
                    "cited_provisions": cited_provisions(higher.get("reasons", ""), is_brl_case),
                    "prefix": case_type_text,
                    "text": text,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- build


def build_chunks(data: pd.DataFrame, metadata: list[str]) -> tuple[list[str], list[Document]]:
    """Split each row on its own, so that no chunk crosses a section border."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    data.dropna(subset=["text"])

    ids, chunks = [], []
    for row in data.to_dict("records"):
        prefix = f"{row['prefix']}\n" if isinstance(row["prefix"], str) and row["prefix"] else ""
        # Chroma does not accept None or empty lists
        row_metadata = {
            key: row[key] for key in metadata if isinstance(row[key], (str, int)) or row[key]
        }
        for i, text in enumerate(splitter.split_text(row["text"])):
            ids.append(f"{row['chunk_id']}-{i}")
            chunks.append(Document(page_content=prefix + text, metadata=row_metadata))
    return ids, chunks


def build_vector_store(source: Source, data: pd.DataFrame, metadata: list[str]) -> None:
    ids, chunks = build_chunks(data, metadata)
    store = get_vector_store(source, create=True)
    store.reset_collection()  # clear old
    for start in range(0, len(chunks), BATCH_SIZE):
        end = start + BATCH_SIZE
        store.add_documents(chunks[start:end], ids=ids[start:end])
    print(f"Indexed {len(chunks)} chunks for {source}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", choices=["legislation", "cases"], help="default: both")
    source = parser.parse_args().source

    if source in (None, "legislation"):
        law = load_legislation().assign(chunk_id=lambda d: d["id"], prefix=lambda d: d["heading"])
        build_vector_store("legislation", law, LAW_METADATA)
    if source in (None, "cases"):
        build_vector_store("cases", load_cases(), CASES_METADATA)


if __name__ == "__main__":
    main()
