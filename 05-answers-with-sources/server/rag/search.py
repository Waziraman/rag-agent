"""Step 5: find the chunks that can answer a question."""

from dataclasses import dataclass
from datetime import date

from pgvector import Vector
from psycopg import Connection

from rag.embeddings import embed_question

LIMIT = 6  # chunks we give the model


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


# <=> is the cosine distance: 0 is the same meaning, and bigger is further away.
SEARCH = """
    SELECT c.id AS chunk_id, d.file, d.title, d.code, d.version, d.effective,
           d.status, d.site, c.heading, c.page, c.text
    FROM chunks c JOIN documents d ON d.id = c.document_id
    ORDER BY c.embedding <=> %(vector)s
    LIMIT %(limit)s
"""


def search(
    connection: Connection,
    question: str,
    limit: int = LIMIT,
    vector: list[float] | None = None,  # the evals pass one, to save requests
) -> list[Found]:
    vector = vector or embed_question(question)
    rows = connection.execute(SEARCH, {"vector": Vector(vector), "limit": limit})
    return [Found(**row) for row in rows]
