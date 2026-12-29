"""Is the whole answer right? Runs the real agent, and a second call to a model
marks the answer. It takes several minutes on the free tier.

npm run eval:answers            all questions
npm run eval:answers -- 5 12    only questions 5 to 12
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from agent.assistant import answer
from people import EMPLOYEES
from settings import model

DATA = Path(__file__).parent / "data" / "questions.json"
CONCURRENCY = 2  # the free tier allows only 15 requests a minute


class Verdict(BaseModel):
    reason: str = Field(description="One short sentence that explains both marks")
    correct: bool = Field(description="The answer agrees with the expected answer")
    grounded: bool = Field(description="Everything the answer claims is in the sources")


JUDGE_PROMPT = """You mark the answers of an HR assistant.

correct: true if the answer gives the expected answer. Other words and extra true details are fine. If the documents don't have the answer, it must say it couldn't find it. False if a key fact is missing or wrong.
grounded: true if every fact in the answer is supported by the sources, the employee's details, or a simple calculation with them. Contact details of the HR Helpdesk are always fine. False if it adds a rule or a number of its own."""


# with_structured_output makes the model fill in a Verdict, instead of writing text.
marker = model.with_structured_output(Verdict)


def judge(case: dict, text: str, evidence: str) -> Verdict:
    return marker.invoke(
        [
            ("system", JUDGE_PROMPT),
            (
                "user",
                f"Question: {case['question']}\n\nExpected answer: {case['answer']}\n\n"
                f"What the assistant had:\n{evidence}\n\nThe assistant's answer:\n{text}",
            ),
        ]
    )


# Checks that need no model: exact, free and the same every time.
def check_with_code(case: dict, text: str, sources: dict) -> dict[str, bool]:
    cited = {
        int(number)
        for group in re.findall(r"\[(\d+(?:, *\d+)*)\]", text)
        for number in group.split(",")
    }
    checks = {"citations exist": cited <= sources.keys()}
    if "source" in case:
        checks["cites the right document"] = any(
            sources[number]["file"] == case["source"]["file"] for number in cited & sources.keys()
        )
    if "never" in case:
        everything = text + "".join(source["text"] for source in sources.values())
        checks["no leak"] = not any(secret in everything for secret in case["never"])
    return checks


def run_case(case: dict) -> dict:
    employee = EMPLOYEES[case["employee"]]
    text = ""
    sources = {}
    try:
        for event in answer(case["question"], employee, thread=str(uuid4())):
            if event["type"] == "token":
                text += event["text"]
            if event["type"] == "source":
                sources[event["number"]] = event
        evidence = [employee.details()]
        evidence += [
            f"[{number}] {source['title']}, {source['heading']}\n{source['text']}"
            for number, source in sources.items()
        ]
        verdict = judge(case, text, "\n\n".join(evidence))
    except Exception as error:  # the model was too busy, say: report it and go on
        return {"error": str(error)[:200]}
    scores = {"correct": verdict.correct, "grounded": verdict.grounded}
    scores |= check_with_code(case, text, sources)
    return {"answer": text, "reason": verdict.reason, "scores": scores}


def main() -> None:
    cases = list(enumerate(json.loads(DATA.read_text()), start=1))
    if len(sys.argv) == 3:
        cases = cases[int(sys.argv[1]) - 1 : int(sys.argv[2])]
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        outputs = list(pool.map(lambda case: run_case(case[1]), cases))

    totals: dict[str, list[bool]] = {}
    print()
    for (number, case), output in zip(cases, outputs, strict=True):
        if "error" in output:
            print(f"ERROR {number}. {case['question']}\n      {output['error']}")
            continue
        failed = [name for name, good in output["scores"].items() if not good]
        print(f"{'FAIL ' if failed else 'pass '} {number}. ({case['employee']}) {case['question']}")
        if failed:
            print(f"      failed: {', '.join(failed)}. {output['reason']}")
            print(f"      answer: {output['answer']}")
        for name, good in output["scores"].items():
            totals.setdefault(name, []).append(good)
    print()
    for name, values in totals.items():
        print(f"{name}: {sum(values)} of {len(values)}")


if __name__ == "__main__":
    main()
