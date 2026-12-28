"""These need the database, filled with "npm run ingest". They don't call the
model: they pass a vector of their own, or use keyword search."""

import psycopg
import pytest

from people import EMPLOYEES
from rag.database import connect
from rag.embeddings import DIMENSIONS
from rag.search import CODE, fuse, search

ANY_VECTOR = [1.0] + [0.0] * (DIMENSIONS - 1)


@pytest.fixture(scope="module")
def connection():
    try:
        with connect() as connection:
            if connection.execute("SELECT to_regclass('chunks') AS t").fetchone()["t"] is None:
                pytest.skip("The database is empty. Run: npm run ingest")
            yield connection
    except psycopg.OperationalError:
        pytest.skip("The database isn't running. Run: docker compose up -d")


# Asks for everything this person can find, however bad the match.
def everything(connection, employee, monkeypatch, site=None):
    monkeypatch.setattr("rag.search.CANDIDATES", 10_000)
    return search(
        connection, "x", EMPLOYEES[employee], site, "vector", limit=10_000, vector=ANY_VECTOR
    )


def test_first_on_both_lists_wins():
    assert fuse([[1, 2, 3], [3, 2, 9]])[0] in (2, 3)
    assert fuse([[1, 2], [1, 3]]) == [1, 2, 3]


def test_employees_never_get_confidential_chunks(connection, monkeypatch):
    for person in ("sana", "bilal", "farah"):
        files = {found.file for found in everything(connection, person, monkeypatch)}
        assert len(files) > 20
        assert not any(file.startswith("confidential") for file in files)


def test_managers_get_their_guide_but_not_the_salaries(connection, monkeypatch):
    files = {found.file for found in everything(connection, "omar", monkeypatch)}
    assert "confidential-manager-guide-to-difficult-cases.md" in files
    assert "confidential-salary-bands-2026.md" not in files


def test_hr_gets_the_salaries(connection, monkeypatch):
    files = {found.file for found in everything(connection, "nadia", monkeypatch)}
    assert "confidential-salary-bands-2026.md" in files


def test_asking_about_another_site_doesnt_change_what_you_may_read(connection, monkeypatch):
    files = {found.file for found in everything(connection, "sana", monkeypatch, "Karachi")}
    assert "karachi-site-addendum.md" in files
    assert not any(file.startswith("confidential") for file in files)


def test_only_your_own_sites_rules(connection, monkeypatch):
    sites = {found.site for found in everything(connection, "bilal", monkeypatch)}
    assert sites == {None, "Karachi"}


def test_the_old_leave_policy_is_never_found(connection, monkeypatch):
    for person in EMPLOYEES:
        files = {found.file for found in everything(connection, person, monkeypatch)}
        assert "leave-policy.md" in files
        assert "leave-policy-2024.pdf" not in files


def test_keyword_search_finds_a_code(connection):
    [first, *_] = search(connection, "CB-114", EMPLOYEES["sana"], mode="keyword")
    assert "CB-114" in first.text


def test_keyword_search_with_strange_text(connection):
    for question in ("", "' OR 1=1 --", "a & | ! <-> (", '"', "؟ چھٹی"):
        search(connection, question, EMPLOYEES["sana"], mode="keyword")


@pytest.mark.parametrize("question", ["What is HR-13?", "my claim says cb-114", "TRV-40"])
def test_these_have_a_code(question):
    assert CODE.search(question)


@pytest.mark.parametrize("question", ["What is a G7 paid?", "a 45-day limit", "HR-POL-03"])
def test_these_dont(question):
    assert not CODE.search(question)
