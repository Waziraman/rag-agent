"""Does the search find the right chunk? No chat model is needed for this, so
it's fast, and you can run it after every change.

npm run eval:search
"""

import json
from pathlib import Path

from langchain_core.documents import Document

from people import EMPLOYEES
from rag.embeddings import embeddings
from rag.search import LIMIT, search

DATA = Path(__file__).parent / "data"
MODES = ("vector", "hybrid", "auto")


# Where is the right chunk in the list? 1 is the top, None is not there.
def place(results: list[Document], source: dict) -> int | None:
    for number, chunk in enumerate(results, start=1):
        section = chunk.metadata["heading"].split(" > ")[-1]
        if (
            chunk.metadata["file"] == source["file"]
            and section.startswith(source["heading"])
            and source.get("contains", "") in chunk.page_content
        ):
            return number
    return None


def main() -> None:
    # questions.json has ordinary questions, codes.json has a sentence with
    # every code in it. They're kept apart, because they need different searches.
    for name in ("questions", "codes"):
        cases = json.loads((DATA / f"{name}.json").read_text())
        compare(name, [case for case in cases if "source" in case])


def compare(name: str, cases: list[dict]) -> None:
    print(f"\n{name}\n")
    places = {mode: [] for mode in MODES}
    for case in cases:
        # Embed each question once, and use the vector for every kind of search.
        vector = embeddings.embed_query(case["question"])
        row = []
        for mode in MODES:
            employee = EMPLOYEES[case["employee"]]
            results = search(case["question"], employee, mode=mode, vector=vector)
            places[mode].append(place(results, case["source"]))
            row.append(str(places[mode][-1] or "-"))
        print("  ".join(f"{cell:>7}" for cell in row), " ", case["question"][:70])

    print("  ".join(f"{mode:>7}" for mode in MODES), "  (place of the right chunk)\n")
    for mode in MODES:
        found = [number for number in places[mode] if number]
        hits = len(found) / len(cases)
        # MRR: 1 for first place, 1/2 for second, 1/3 for third, 0 for not found.
        mrr = sum(1 / number for number in found) / len(cases)
        print(f"{mode:>8}: found in the top {LIMIT}: {hits:.0%}   MRR: {mrr:.2f}")


if __name__ == "__main__":
    main()
