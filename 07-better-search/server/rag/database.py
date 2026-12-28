"""Step 4: keep the chunks and their embeddings in Postgres."""

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from rag.embeddings import DIMENSIONS
from settings import DATABASE_URL

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS documents (
    id        integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    file      text NOT NULL UNIQUE,
    hash      text NOT NULL,          -- changes when the file changes
    title     text NOT NULL,
    code      text NOT NULL,
    version   text NOT NULL,
    effective date NOT NULL,
    status    text NOT NULL,
    access    text NOT NULL CHECK (access IN ('everyone', 'managers', 'hr')),
    site      text                    -- NULL means every site
);

CREATE TABLE IF NOT EXISTS chunks (
    id          integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id integer NOT NULL REFERENCES documents ON DELETE CASCADE,
    heading     text NOT NULL,
    page        integer,
    text        text NOT NULL,
    embedding   vector({DIMENSIONS}) NOT NULL
);

-- The words, ready for keyword search. Postgres fills this in itself.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS words tsvector
    GENERATED ALWAYS AS (to_tsvector('english', heading || ' ' || text)) STORED;

CREATE INDEX IF NOT EXISTS chunks_words ON chunks USING gin (words);
"""


# Used with "with": it commits at the end, or undoes everything after an error.
def connect() -> psycopg.Connection:
    connection = psycopg.connect(DATABASE_URL, row_factory=dict_row, connect_timeout=5)
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(connection)
    return connection
