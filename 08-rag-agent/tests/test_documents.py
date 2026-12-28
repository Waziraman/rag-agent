from rag.documents import read_document, repeated_lines, split_sections
from settings import DOCUMENTS


def section(document, start):
    return next(s for s in document.sections if s.heading.split(" > ")[-1].startswith(start))


def test_a_section_knows_the_headings_above_it():
    lines = [("# Title", None), ("## 2. Leave", None), ("### 2.1 Days", None), ("18", None)]
    [only] = split_sections(lines)
    assert only.heading == "2. Leave > 2.1 Days"
    assert only.text == "18"


def test_a_new_heading_ends_the_smaller_ones_above_it():
    lines = [("## 1. A", None), ("### 1.1 B", None), ("x", None), ("## 2. C", None), ("y", None)]
    assert [s.heading for s in split_sections(lines)] == ["1. A > 1.1 B", "2. C"]


def test_markdown_facts():
    document = read_document(DOCUMENTS / "karachi-site-addendum.md")
    assert (document.code, document.site, document.access) == ("HR-ADD-KHI", "Karachi", "everyone")


def test_confidential_files_are_labelled():
    assert read_document(DOCUMENTS / "confidential-salary-bands-2026.md").access == "hr"
    guide = DOCUMENTS / "confidential-manager-guide-to-difficult-cases.md"
    assert read_document(guide).access == "managers"


def test_pdf_facts_headings_and_pages():
    document = read_document(DOCUMENTS / "health-insurance-guide.pdf")
    assert (document.title, document.code) == ("Health Insurance Guide", "HR-GD-02")
    assert section(document, "3. Which plan").page == 2


def test_pdf_tables_keep_their_columns():
    document = read_document(DOCUMENTS / "health-insurance-guide.pdf")
    text = section(document, "3. Which plan").text
    assert "|  | Plan A | Plan B | Plan C |" in text
    assert "| Glasses, per person per year | Not covered | PKR 15,000 | PKR 30,000 |" in text


def test_pdf_headers_and_footers_are_gone():
    for path in DOCUMENTS.glob("*.pdf"):
        text = "\n".join(s.text for s in read_document(path).sections)
        assert "(Pvt) Ltd HR-" not in text
        assert "Page 2 of" not in text


def test_only_lines_on_every_page_are_repeated():
    pages = [["Page 1 of 2", "Hello"], ["Page 2 of 2", "Bye"]]
    assert repeated_lines(pages) == {"Page 0 of 0"}
