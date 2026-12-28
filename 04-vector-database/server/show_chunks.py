"""Shows how a document is cut:  uv run python server/show_chunks.py leave-policy.md"""

import sys

from rag.chunks import make_chunks
from rag.documents import read_document
from settings import DOCUMENTS

document = read_document(DOCUMENTS / sys.argv[1])
chunks = make_chunks(document)
print(f"{document.title}, version {document.version}, for: {document.access}")
for number, chunk in enumerate(chunks, start=1):
    print(f"\n--- {number} of {len(chunks)}: {chunk.heading} (page {chunk.page})\n{chunk.text}")
