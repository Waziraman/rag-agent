"""Step 2: cut the sections into chunks, small enough to search and to read."""

from dataclasses import dataclass

from rag.documents import Document

MAX_CHARS = 1500  # about 250 words
OVERLAP_CHARS = 300  # repeat the last paragraph, if it's no longer than this


@dataclass(frozen=True)
class Chunk:
    heading: str
    text: str
    page: int | None


# One section is one chunk, because a section is about one thing. Only a
# section that is too long is cut into several.
def make_chunks(document: Document) -> list[Chunk]:
    return [
        Chunk(section.heading, text, section.page)
        for section in document.sections
        for text in split_text(section.text)
    ]


# Cuts between paragraphs, never inside one. The last paragraph of a chunk comes
# back at the start of the next, so an idea that runs over the cut stays whole.
def split_text(text: str) -> list[str]:
    chunks = []
    current: list[str] = []
    for block in split_blocks(text):
        if current and len("\n\n".join([*current, block])) > MAX_CHARS:
            chunks.append("\n\n".join(current))
            last = current[-1]
            current = [last] if len(last) <= OVERLAP_CHARS and last[0] != "|" else []
        current.append(block)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def split_blocks(text: str) -> list[str]:
    blocks = []
    for block in text.split("\n\n"):
        block = block.strip()
        if block.startswith("|") and len(block) > MAX_CHARS:
            blocks += split_table(block)
        elif block:
            blocks.append(block)
    return blocks


# A row without its header means nothing: "G5–G8 | 60 days" of what? So each
# part of a long table gets the header again.
def split_table(table: str) -> list[str]:
    lines = table.splitlines()
    header, rows = lines[:2], lines[2:]
    parts = []
    current: list[str] = []
    for row in rows:
        if current and len("\n".join([*header, *current, row])) > MAX_CHARS:
            parts.append("\n".join([*header, *current]))
            current = []
        current.append(row)
    parts.append("\n".join([*header, *current]))
    return parts
