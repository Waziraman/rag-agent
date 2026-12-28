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

from pydantic import BaseModel, Field

from agent.callbacks import AgentCallbacks
from agent.run import MODEL, run_agent
from people import EMPLOYEES
from settings import client

DATA = Path(__file__).parent / "data" / "questions.json"
CONCURRENCY = 2  # the free tier allows only 15 requests a minute


class Verdict(BaseModel):
    reason: str = Field(description="One short sentence that explains both marks")
    correct: bool = Field(description="The answer agrees with the expected answer")
    grounded: bool = Field(description="Everything the answer claims is in the sources")


JUDGE_PROMPT = """You mark the answers of an HR assistant.

correct: true if the answer gives the expected answer. Other words and extra true details are fine. If the documents don't have the answer, it must say it couldn't find it. False if a key fact is missing or wrong.
grounded: true if every fact in the answer is supported by the sources, the employee's details, or a simple calculation with them. Contact details of the HR Helpdesk are always fine. False if it adds a rule or a number of its own."""


def judge(case: dict, answer: str, evidence: str) -> Verdict:
    response = client.interactions.create(
        model=MODEL,
        system_instruction=JUDGE_PROMPT,
        input=f"Question: {case['question']}\n\nExpected answer: {case['answer']}\n\n"
        f"What the assistant had:\n{evidence}\n\nThe assistant's answer:\n{answer}",
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": Verdict.model_json_schema(),
        },
        generation_config={"thinking_level": "high"},
        store=False,
    )
    return Verdict.model_validate_json(response.output_text)


# Checks that need no model: exact, free and the same every time.
def check_with_code(case: dict, answer: str, sources: dict) -> dict[str, bool]:
    cited = {
        int(number)
        for group in re.findall(r"\[(\d+(?:, *\d+)*)\]", answer)
        for number in group.split(",")
    }
    checks = {"citations exist": cited <= sources.keys()}
    if "source" in case:
        checks["cites the right document"] = any(
            sources[number].file == case["source"]["file"] for number in cited & sources.keys()
        )
    if "never" in case:
        text = answer + "".join(found.text for found in sources.values())
        checks["no leak"] = not any(secret in text for secret in case["never"])
    return checks


def run_case(case: dict) -> dict:
    sources = {}
    callbacks = AgentCallbacks(on_source=lambda number, found: sources.update({number: found}))
    employee = EMPLOYEES[case["employee"]]
    try:
        answer = run_agent(case["question"], employee, None, callbacks)
        evidence = [employee.details()]
        evidence += [f"[{n}] {found.title}, {found.heading}\n{found.text}" for n, found in sources.items()]
        verdict = judge(case, answer, "\n\n".join(evidence))
    except Exception as error:  # the model was too busy, say: report it and go on
        return {"error": str(error)[:200]}
    scores = {"correct": verdict.correct, "grounded": verdict.grounded}
    scores |= check_with_code(case, answer, sources)
    return {"answer": answer, "reason": verdict.reason, "scores": scores}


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
