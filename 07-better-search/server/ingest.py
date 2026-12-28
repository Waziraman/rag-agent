"""Reads documents/ into the database. Run it again after a file changes.

npm run ingest
"""

import hashlib
from pathlib import Path

from psycopg import Connection

from rag.chunks import make_chunks
from rag.database import SCHEMA, connect
from rag.documents import read_document
from rag.embeddings import embed_documents
from settings import DOCUMENTS

# Change this when you change how files are read or cut, so that every file is
# read again, and not only the ones that changed.
RECIPE = "1"


def file_hash(path: Path) -> str:
    return hashlib.sha256(RECIPE.encode() + path.read_bytes()).hexdigest()


def ingest(connection: Connection, folder: Path = DOCUMENTS) -> dict[str, int]:
    connection.execute(SCHEMA)
    known = {
        row["file"]: row["hash"]
        for row in connection.execute("SELECT file, hash FROM documents")
    }
    paths = sorted(path for path in folder.iterdir() if path.suffix in (".md", ".pdf"))
    counts = {"new or changed": 0, "unchanged": 0, "removed": 0, "chunks added": 0}

    # A file that is gone must not be found any more.
    for file in known.keys() - {path.name for path in paths}:
        connection.execute("DELETE FROM documents WHERE file = %s", [file])
        counts["removed"] += 1

    for path in paths:
        new_hash = file_hash(path)
        if known.get(path.name) == new_hash:
            counts["unchanged"] += 1
            continue
        chunks = save(connection, path, new_hash)
        connection.commit()  # one file at a time, so a failure keeps the rest
        counts["new or changed"] += 1
        counts["chunks added"] += chunks
        print(f"  {path.name}: {chunks} chunks", flush=True)
    return counts


def save(connection: Connection, path: Path, new_hash: str) -> int:
    document = read_document(path)
    chunks = make_chunks(document)
    vectors = embed_documents(
        [(document.title, f"{chunk.heading}\n{chunk.text}") for chunk in chunks]
    )

    # Deleting the document deletes its old chunks too (ON DELETE CASCADE).
    connection.execute("DELETE FROM documents WHERE file = %s", [document.file])
    row = connection.execute(
        """
        INSERT INTO documents
            (file, hash, title, code, version, effective, status, access, site)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        [
            document.file, new_hash, document.title, document.code, document.version,
            document.effective, document.status, document.access, document.site,
        ],
    ).fetchone()
    with connection.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO chunks (document_id, heading, page, text, embedding)
            VALUES (%s, %s, %s, %s, %s::vector)
            """,
            [
                (row["id"], chunk.heading, chunk.page, chunk.text, vector)
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )
    return len(chunks)


if __name__ == "__main__":
    with connect() as connection:
        print(ingest(connection))
