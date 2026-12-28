from datetime import date

import pytest

from agent import tools
from agent.run import history_to_steps
from people import EMPLOYEES
from rag.search import Found


def found(chunk_id, text="Text"):
    return Found(chunk_id, "a.md", "A", "A-1", "1", date(2026, 1, 1), "current", None, "1.", None, text)


@pytest.fixture
def asked(monkeypatch):
    """Replaces the search. Collects what it was asked for."""
    calls = []

    class NoDatabase:
        __enter__ = __exit__ = lambda *args: None

    def fake_search(connection, question, employee, site):
        calls.append((question, employee.id, site))
        return [found(7), found(8)] if len(calls) == 1 else [found(8), found(9)]

    monkeypatch.setattr(tools, "connect", NoDatabase)
    monkeypatch.setattr(tools, "search", fake_search)
    return calls


def test_a_chunk_keeps_its_number_in_a_second_search(asked):
    sources = []
    made = tools.make_tools(EMPLOYEES["sana"], lambda n, f: sources.append((n, f.chunk_id)))
    tools.execute_tool("search_documents", {"question": "a"}, made)
    second = tools.execute_tool("search_documents", {"question": "b"}, made)
    assert sources == [(1, 7), (2, 8), (3, 9)]
    assert 'number="2"' in second and 'number="3"' in second


def test_the_model_cant_choose_who_is_asking(asked):
    made = tools.make_tools(EMPLOYEES["sana"], lambda n, f: None)
    tools.execute_tool("search_documents", {"question": "a", "employee": "nadia"}, made)
    assert asked == [("a", "sana", None)]


def test_bad_arguments_become_text(asked):
    made = tools.make_tools(EMPLOYEES["sana"], lambda n, f: None)
    assert "Invalid arguments" in tools.execute_tool("search_documents", {}, made)
    assert "Unknown tool" in tools.execute_tool("drop_table", {}, made)


def test_old_source_numbers_are_removed():
    [step] = history_to_steps([{"role": "agent", "text": "18 days [2]. Ask HR [1, 3]."}])
    assert step["content"][0]["text"] == "18 days. Ask HR."
