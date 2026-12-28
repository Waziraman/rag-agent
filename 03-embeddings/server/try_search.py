"""A tiny search by meaning, in plain Python, over three documents.

uv run python server/try_search.py "Can I keep my unused holidays?"
"""

import math
import sys

from rag.chunks import make_chunks
from rag.documents import read_document
from rag.embeddings import embed_documents, embed_question
from settings import DOCUMENTS

FILES = ["leave-policy.md", "remote-working-policy.md", "equipment-policy.md"]


# 1 means the same direction, so the same meaning. Near 0 means unrelated.
def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.hypot(*a) * math.hypot(*b))


texts = []
for file in FILES:
    document = read_document(DOCUMENTS / file)
    texts += [(document.title, f"{chunk.heading}\n{chunk.text}") for chunk in make_chunks(document)]

vectors = embed_documents(texts)
question = embed_question(sys.argv[1])

scored = [
    (cosine_similarity(question, vector), title, text)
    for (title, text), vector in zip(texts, vectors, strict=True)
]
for score, title, text in sorted(scored, reverse=True)[:5]:
    print(f"{score:.3f}  {title}: {text.splitlines()[0]}")
