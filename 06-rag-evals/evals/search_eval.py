"""Does the search find the right chunk? No chat model is needed for this, so
it's fast, and you can run it after every change.

npm run eval:search
"""

import json
from pathlib import Path

from langchain_core.documents import Document

from rag.search import LIMIT, search

DATA = Path(__file__).parent / "data"


# Where is the right chunk in the list? 1 is the top, None is not there.
def place(results: list[Document], source: dict) -> int | None:
    for number, chunk in enumerate(results, start=1):
        section = chunk.metadata["heading"].split(" > ")[-1]
        if chunk.metadata["file"] == source["file"] and section.startswith(source["heading"]):
            return number
    return None


def main() -> None:
    cases = json.loads((DATA / "questions.json").read_text())
    cases = [case for case in cases if "source" in case]

    places = []
    for case in cases:
        places.append(place(search(case["question"]), case["source"]))
        print(f"{places[-1] or '-':>3}  ({case['employee']}) {case['question'][:70]}")

    found = [number for number in places if number]
    hits = len(found) / len(cases)
    # MRR: 1 for first place, 1/2 for second, 1/3 for third, 0 for not found.
    mrr = sum(1 / number for number in found) / len(cases)
    print(f"\nfound in the top {LIMIT}: {hits:.0%}   MRR: {mrr:.2f}")


if __name__ == "__main__":
    main()
