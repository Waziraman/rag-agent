"""Step 3: turn text into numbers that stand for its meaning."""

from google.genai import types

from settings import client

EMBEDDING_MODEL = "gemini-embedding-2"
DIMENSIONS = 768
BATCH = 50  # texts in one request


# The model wants to know if a text is a document or a question, so that a
# question lands near its answer. It reads that from the start of the text.
def embed_documents(texts: list[tuple[str, str]]) -> list[list[float]]:
    return embed([f"title: {title} | text: {text}" for title, text in texts])


def embed_question(question: str) -> list[float]:
    return embed_questions([question])[0]


def embed_questions(questions: list[str]) -> list[list[float]]:
    return embed([f"task: search result | query: {question}" for question in questions])


def embed(texts: list[str]) -> list[list[float]]:
    vectors = []
    for start in range(0, len(texts), BATCH):
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            # Each text in its own Content. A plain list of strings would come
            # back as one embedding for all of them together.
            contents=[
                types.Content(parts=[types.Part(text=text)])
                for text in texts[start : start + BATCH]
            ],
            config={"output_dimensionality": DIMENSIONS},
        )
        vectors += [embedding.values for embedding in response.embeddings]
    return vectors
