"""Step 5: find the chunks that can answer a question."""

import re
from functools import cache
from typing import Literal

from langchain_core.documents import Document
from langchain_postgres.v2.hybrid_search_config import (
    HybridSearchConfig,
    reciprocal_rank_fusion,
)

from people import MAY_READ, Employee
from rag.chunks import body
from rag.embeddings import embeddings
from rag.store import open_store

LIMIT = 6  # chunks we give the model
CANDIDATES = 20  # chunks each kind of search may suggest

Mode = Literal["vector", "hybrid", "auto"]

# Form numbers, claim codes and expense codes, like HR-13, CB-114 and TRV-40.
CODE = re.compile(r"(?<![\w-])[a-z]{2,3}-\d{2,3}\b", re.IGNORECASE)

store = cache(open_store)  # opened at the first search, and then kept


# LangChain turns this into the WHERE of the SQL. A chunk this person may not
# read never leaves the database, so no prompt can talk the model into showing it.
def allowed(employee: Employee, site: str | None = None) -> dict:
    return {
        "$and": [
            {"access": {"$in": MAY_READ[employee.role]}},
            {"$not": {"status": {"$like": "replaced%"}}},
            {"$or": [{"site": {"$exists": False}}, {"site": {"$eq": site or employee.site}}]},
        ]
    }


def search(
    question: str,
    employee: Employee,
    site: str | None = None,
    mode: Mode = "auto",
    limit: int = LIMIT,
    vector: list[float] | None = None,  # the evals pass one, to save requests
) -> list[Document]:
    # Our evals decided this. Vector search finds ordinary questions. But a code
    # has no meaning to compare, so for those we also look for the exact code.
    words = question if mode == "hybrid" else ""
    if mode == "auto":
        words = " ".join(CODE.findall(question))

    return store().similarity_search_by_vector(
        vector or embeddings.embed_query(question),
        k=limit,
        filter=allowed(employee, site),
        hybrid_search_config=keyword_search(words) if words else None,
    )


# Make a new one for every search. The store writes the question into it, and a
# shared one would keep looking for the words of the first question.
def keyword_search(words: str) -> HybridSearchConfig:
    return HybridSearchConfig(
        tsv_column="words",
        tsv_lang="english",
        fts_query=words,
        fusion_function=reciprocal_rank_fusion,
        primary_top_k=CANDIDATES,
        secondary_top_k=CANDIDATES,
    )


# A chunk as plain data: for the prompt, for the page and for saving.
def as_source(chunk: Document) -> dict:
    return {"id": chunk.id, "text": body(chunk), **chunk.metadata}
