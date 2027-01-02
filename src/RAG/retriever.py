from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Literal

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

MODEL_NAME = "KBLab/sentence-bert-swedish-cased"
BASE_DIR = Path(__file__).resolve().parent

Source = Literal["legislation", "cases"]

STORE_DIRS: dict[Source, Path] = {
    "legislation": BASE_DIR / "LEGISLATION_VECTOR_STORE",
    "cases": BASE_DIR / "CASES_VECTOR_STORE",
}


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the model once and share it between both stores."""
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=None)
def get_vector_store(source: Source, create: bool = False) -> Chroma:
    return Chroma(
        collection_name=source,
        embedding_function=get_embeddings(),
        persist_directory=str(STORE_DIRS[source]),
        create_collection_if_not_exists=create,
    )


def retrieve(
    query: str,
    k: int = 3,
    source: Source = "legislation",
    filter: dict | None = None,
    max_per_case: int | None = 2) -> list[Document]:
    """Return the k most relevant documents from the chosen source.
    Source is either "legislation" or "cases".

    filter: only search chunks whose metadata match, in Chroma's syntax, e.g.
        {"decision_date": {"$lt": 20260830}}               decided before a date
        {"cited_provisions": {"$contains": "JB 12:46"}}    cites a provision
        {"$and": [{...}, {...}]}                           several conditions
        max_per_case: at most this many chunks from the same case, so that one long
        case cannot fill the results. Still k results in total. None for no limit.
        Only used for cases.

        For cases, Hovrätten's ruling is added to the end of the text of each result.
    """
    store = get_vector_store(source)
    if source != "cases":
        return store.similarity_search(query, k=k)
    if max_per_case is None:
        return [_with_outcome(d) for d in store.similarity_search(query, k=k, filter=filter)]

    # Fetch more than k, since some are dropped, and even more if that was too few
    fetch_k = k * 5
    while True:
        candidates = store.similarity_search(query, k=fetch_k, filter=filter)
        kept, per_case = [], Counter()
        for doc in candidates:
            case_id = doc.metadata["case_id"]
            if per_case[case_id] < max_per_case:
                per_case[case_id] += 1
                kept.append(_with_outcome(doc))
        if len(kept) >= k or len(candidates) < fetch_k:
            return kept[:k]
        fetch_k *= 4


def _with_outcome(doc: Document) -> Document:
    outcome = doc.metadata.get("outcome")
    if not outcome:
        return doc
    return Document(
        id=doc.id,
        page_content=f"{doc.page_content}\n\nHovrättens avgörande: {outcome}",
        metadata=doc.metadata,
    )
