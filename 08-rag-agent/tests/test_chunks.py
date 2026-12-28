from rag.chunks import MAX_CHARS, make_chunks, split_text
from rag.documents import read_document
from settings import DOCUMENTS


def test_a_short_section_stays_whole():
    assert split_text("One.\n\nTwo.") == ["One.\n\nTwo."]


def test_the_last_paragraph_comes_back_in_the_next_chunk():
    big = "a" * (MAX_CHARS - 100)
    first, second = split_text(f"{big}\n\nThe rule.\n\n{big}")
    assert first.endswith("The rule.")
    assert second.startswith("The rule.")


def test_a_long_table_repeats_its_header():
    header = "| Form | Use |\n| --- | --- |"
    rows = "\n".join(f"| HR-{n} | {'x' * 80} |" for n in range(40))
    parts = split_text(f"{header}\n{rows}")
    assert len(parts) > 1
    assert all(part.startswith(header) for part in parts)
    assert sum(part.count("| HR-") for part in parts) == 40


def test_no_text_is_lost():
    for path in DOCUMENTS.iterdir():
        document = read_document(path)
        chunks = "\n".join(chunk.text for chunk in make_chunks(document))
        for section in document.sections:
            for line in section.text.splitlines():
                assert line.strip() in chunks
