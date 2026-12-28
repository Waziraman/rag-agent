"""Step 5: find the chunks that can answer a question."""

import re
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pgvector import Vector
from psycopg import Connection

from people import MAY_READ, Employee
from rag.embeddings import embed_question

LIMIT = 6  # chunks we give the model
CANDIDATES = 20  # chunks each kind of search may suggest
RRF_K = 60  # the usual value. Higher means that first place counts for less.

Mode = Literal["vector", "keyword", "hybrid", "auto"]

# Form numbers, claim codes and expense codes, like HR-13, CB-114 and TRV-40.
CODE = re.compile(r"(?<![\w-])[a-z]{2,3}-\d{2,3}\b", re.IGNORECASE)


@dataclass(frozen=True)
class Found:
    chunk_id: int
    file: str
    title: str
    code: str
    version: str
    effective: date
    status: str
    site: str | None
    heading: str
    page: int | None
    text: str


# Filters come first, inside the SQL. A chunk this person may not read never
# leaves the database, so no prompt can talk the model into showing it.
ALLOWED = """
    d.access = ANY(%(access)s)
    AND d.status NOT LIKE 'replaced%%'
    AND (d.site IS NULL OR d.site = %(site)s)
"""

# <=> is the cosine distance: 0 is the same meaning, and bigger is further away.
VECTOR_SEARCH = f"""
    SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id
    WHERE {ALLOWED}
    ORDER BY c.embedding <=> %(vector)s
    LIMIT %(candidates)s
"""

# Finds chunks with any of the question's words, the best match first. Postgres
# would ask for all the words ("&"), so we change that to any of them ("|").
KEYWORD_SEARCH = f"""
    SELECT c.id
    FROM chunks c
    JOIN documents d ON d.id = c.document_id,
    CAST(replace(websearch_to_tsquery('english', %(words)s)::text, '&', '|') AS tsquery) q
    WHERE {ALLOWED} AND c.words @@ q
    ORDER BY ts_rank_cd(c.words, q, 1) DESC, c.id
    LIMIT %(candidates)s
"""


def search(
    connection: Connection,
    question: str,
    employee: Employee,
    site: str | None = None,
    mode: Mode = "auto",
    limit: int = LIMIT,
    vector: list[float] | None = None,  # the evals pass one, to save requests
) -> list[Found]:
    # Our evals decided this. Vector search is better for ordinary questions, and
    # adding keywords makes it worse. But a code has no meaning to compare, so for
    # those we also look for the exact code.
    words = question
    if mode == "auto":
        codes = CODE.findall(question)
        mode = "hybrid" if codes else "vector"
        words = " ".join(codes)

    values = {
        "words": words,
        "access": MAY_READ[employee.role],
        "site": site or employee.site,
        "candidates": CANDIDATES,
    }
    rankings = []
    if mode in ("vector", "hybrid"):
        values["vector"] = Vector(vector or embed_question(question))
        rankings.append([row["id"] for row in connection.execute(VECTOR_SEARCH, values)])
    if mode in ("keyword", "hybrid"):
        rankings.append([row["id"] for row in connection.execute(KEYWORD_SEARCH, values)])
    return load(connection, fuse(rankings)[:limit])


# Reciprocal rank fusion: the two searches give scores that can't be compared,
# so we only look at the places. A chunk high on both lists wins.
def fuse(rankings: list[list[int]]) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for place, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (RRF_K + place)
    return sorted(scores, key=lambda chunk_id: -scores[chunk_id])


def load(connection: Connection, chunk_ids: list[int]) -> list[Found]:
    rows = connection.execute(
        """
        SELECT c.id AS chunk_id, d.file, d.title, d.code, d.version, d.effective,
               d.status, d.site, c.heading, c.page, c.text
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE c.id = ANY(%s)
        """,
        [chunk_ids],
    )
    by_id = {row["chunk_id"]: Found(**row) for row in rows}
    return [by_id[chunk_id] for chunk_id in chunk_ids]
