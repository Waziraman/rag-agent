"""Searches all the documents, in the database.

uv run python server/try_search.py "Can I keep my unused holidays?"
"""

import sys

from rag.database import connect
from rag.search import search

with connect() as connection:
    for found in search(connection, sys.argv[1]):
        print(f"{found.title} (version {found.version}): {found.heading}")
