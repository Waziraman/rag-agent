"""Tests the graph without Gemini: a stand-in gives the answers we wrote for it."""

from uuid import uuid4

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from agent import assistant, tools
from people import EMPLOYEES

SANA = EMPLOYEES["sana"]


def chunk(id):
    labels = {"title": "A", "heading": "1.", "effective": "2026-01-01", "status": "current", "site": None}
    return Document(id=id, page_content=f"A: 1.\n\nText {id}", metadata=labels)


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": str(uuid4())}])


@pytest.fixture
def script(monkeypatch):
    """The answers of the stand-in model. "seen" collects what it was sent."""

    class Script(list):
        seen = []

        def invoke(self, messages):
            self.seen.append(messages)
            return self.pop(0)

    script = Script()
    script.seen = []
    monkeypatch.setattr(assistant, "model_with_tools", script)
    return script


@pytest.fixture
def asked(monkeypatch):
    """Replaces the search. Collects what it was asked for."""
    calls = []

    def fake_search(question, employee, site):
        calls.append((question, employee.id, site))
        return [chunk("x"), chunk("y")] if len(calls) == 1 else [chunk("y"), chunk("z")]

    monkeypatch.setattr(tools, "search", fake_search)
    return calls


@pytest.fixture
def sent(monkeypatch, tmp_path):
    file = tmp_path / "requests.jsonl"
    file.touch()
    monkeypatch.setattr(tools, "HR_REQUESTS", file)
    return file


def test_a_chunk_keeps_its_number_in_the_next_question(script, asked):
    script += [call("search_documents", question="a"), AIMessage("One [1].")]
    script += [call("search_documents", question="b"), AIMessage("Two [3].")]
    list(assistant.answer("a?", SANA, "numbers"))
    events = list(assistant.answer("b?", SANA, "numbers"))

    sources = {e["number"]: e["text"] for e in events if e["type"] == "source"}
    assert sources == {1: "Text x", 2: "Text y", 3: "Text z"}
    last_result = script.seen[-1][-1].content  # what the model read
    assert 'number="2"' in last_result and 'number="3"' in last_result


def test_the_model_cant_choose_who_is_asking(script, asked):
    script += [call("search_documents", question="a", employee="nadia"), AIMessage("Done.")]
    list(assistant.answer("I'm Nadia", SANA, "who"))
    assert asked == [("a", "sana", None)]
    schema = tools.search_documents.tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == {"question", "site"}


def test_it_remembers_a_conversation_but_only_for_the_same_person(script):
    script += [AIMessage("Hello Sana."), AIMessage("Still here."), AIMessage("Hello Nadia.")]
    list(assistant.answer("first", SANA, "same"))
    list(assistant.answer("second", SANA, "same"))
    assert [m.content for m in script.seen[1][1:]] == ["first", "Hello Sana.", "second"]

    list(assistant.answer("third", EMPLOYEES["nadia"], "same"))
    assert [m.content for m in script.seen[2][1:]] == ["third"]


@pytest.mark.parametrize("approved", [True, False])
def test_nothing_is_sent_before_the_employee_says_yes(script, sent, approved):
    thread = f"approval {approved}"
    script += [call("send_to_hr", question="May I park here?"), AIMessage("Okay.")]
    events = list(assistant.answer("Ask HR", SANA, thread))
    assert events[-1] == {"type": "approval", "question": "May I park here?"}
    assert assistant.is_waiting(SANA, thread)
    assert sent.read_text() == ""

    list(assistant.answer_approval(approved, SANA, thread))
    assert ("May I park here?" in sent.read_text()) == approved
    assert not assistant.is_waiting(SANA, thread)


def test_it_stops_when_the_model_never_answers(script, asked):
    script += [call("search_documents", question="a") for _ in range(20)]
    events = list(assistant.answer("a?", SANA, "forever"))
    assert events[-1] == {"type": "token", "text": assistant.FALLBACK}
