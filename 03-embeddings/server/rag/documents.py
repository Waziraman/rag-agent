"""Step 1: read a file, and split it into sections with their headings."""

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pdfplumber
import yaml


@dataclass(frozen=True)
class Section:
    heading: str  # with the headings above it: "2. Annual leave > 2.6 Carrying days over"
    text: str
    page: int | None = None  # PDFs only


@dataclass(frozen=True)
class Document:
    file: str
    title: str
    code: str
    version: str
    effective: date
    status: str
    access: str  # who may read it: "everyone", "managers" or "hr"
    site: str | None  # only for people at this site, or None for all
    sections: list[Section] = field(default_factory=list)


# The files say who they're for in words. We need something a filter can use.
ACCESS = {"managers only": "managers", "hr only": "hr"}

HEADING = re.compile(r"^(#{1,3}) (.+)$")


def read_document(path: Path) -> Document:
    if path.suffix == ".pdf":
        facts, lines = read_pdf(path)
    else:
        facts, lines = read_markdown(path)
    return Document(
        file=path.name,
        title=facts["title"],
        code=facts["id"],
        version=str(facts["version"]),
        effective=date.fromisoformat(str(facts["effective"])),
        status=facts["status"],
        access=ACCESS.get(facts["audience"], "everyone"),
        site=facts.get("site"),
        sections=split_sections(lines),
    )


# Markdown: the facts are at the top, between two lines of ---.
def read_markdown(path: Path) -> tuple[dict, list[tuple[str, None]]]:
    _, facts, text = path.read_text().split("---\n", 2)
    return yaml.safe_load(facts), [(line, None) for line in text.splitlines()]


# Walks through the lines. Each heading ends one section and starts the next.
def split_sections(lines: list[tuple[str, int | None]]) -> list[Section]:
    sections = []
    trail: dict[int, str] = {}  # the headings we're under, by level
    text: list[str] = []
    page = None

    def finish() -> None:
        body = "\n".join(text).strip()
        if body:
            heading = " > ".join(trail[level] for level in sorted(trail)) or "Introduction"
            sections.append(Section(heading, body, page))

    for line, line_page in lines:
        if match := HEADING.match(line):
            finish()
            level = len(match[1])
            trail = {k: v for k, v in trail.items() if k < level}
            if level > 1:  # level 1 is the title, which every chunk gets anyway
                trail[level] = match[2]
            text, page = [], line_page
        else:
            if page is None:
                page = line_page
            text.append(line)
    finish()
    return sections


# --- PDF ---------------------------------------------------------------------
# A PDF has no headings or paragraphs, only letters at positions. We use the
# size of the letters to find the headings, and turn the page into Markdown.
HEADING_SIZES = {24: "# ", 15: "## ", 12: "### "}

FACT_LABELS = {
    "Document": "id",
    "Version": "version",
    "In force from": "effective",
    "For": "audience",
    "Status": "status",
}


def read_pdf(path: Path) -> tuple[dict, list[tuple[str, int]]]:
    pages = []
    facts = {}
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            pages.append(read_page(page, facts))

    repeated = repeated_lines(pages)
    lines = []
    for number, page_lines in enumerate(pages, start=1):
        lines += [(line, number) for line in page_lines if mask_numbers(line) not in repeated]

    facts["title"] = next(line for line, _ in lines if line.startswith("# "))[2:]
    return facts, lines


def read_page(page, facts: dict) -> list[str]:
    tables = page.find_tables()
    parts = []  # (how far down the page, the text)

    for table in tables:
        rows = [[" ".join((cell or "").split()) for cell in row] for row in table.extract()]
        if rows[0][0] == "Document":  # the box with the facts, on page 1
            facts.update({FACT_LABELS[row[0]]: row[1] for row in rows if row[0] in FACT_LABELS})
        else:
            parts.append((table.bbox[1], "\n" + table_to_markdown(rows) + "\n"))

    previous_bottom = 0
    for line in page.extract_text_lines(return_chars=True):
        middle = (line["top"] + line["bottom"]) / 2
        if any(table.bbox[1] <= middle <= table.bbox[3] for table in tables):
            continue  # we have the table's text already
        size = round(line["chars"][0]["size"])
        text = HEADING_SIZES.get(size, "") + line["text"]
        # A bigger gap than between two lines means a new paragraph.
        if line["top"] - previous_bottom > size * 0.8:
            text = "\n" + text
        parts.append((line["top"], text))
        previous_bottom = line["bottom"]

    parts.sort(key=lambda part: part[0])
    return "\n".join(text for _, text in parts).splitlines()


def table_to_markdown(rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    lines.insert(1, "| " + " | ".join("---" for _ in rows[0]) + " |")
    return "\n".join(lines)


# "Page 2 of 5" and "Page 3 of 5" should count as the same line.
def mask_numbers(line: str) -> str:
    return re.sub(r"\d+", "0", line)


# A line that comes back on every page is a header or footer, not content.
def repeated_lines(pages: list[list[str]]) -> set[str]:
    if len(pages) < 2:
        return set()
    sets = [{mask_numbers(line) for line in page if line and line[0] != "|"} for page in pages]
    return set.intersection(*sets)
