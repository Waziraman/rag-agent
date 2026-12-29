"""These need the database, filled with "npm run ingest". They don't call the
model: they pass a vector of their own."""

import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import OperationalError

from people import EMPLOYEES
from rag.embeddings import DIMENSIONS
from rag.search import CODE, search
from rag.store import TABLE
from settings import DATABASE_URL

ANY_VECTOR = [1.0] + [0.0] * (DIMENSIONS - 1)


@pytest.fixture(scope="module")
def database():
    try:
        if not inspect(create_engine(DATABASE_URL)).has_table(TABLE):
            pytest.skip("The database is empty. Run: npm run ingest")
    except OperationalError:
        pytest.skip("The database isn't running. Run: docker compose up -d")


# Asks for everything this person can find, however bad the match.
def everything(person, site=None):
    found = search("x", EMPLOYEES[person], site, "vector", limit=10_000, vector=ANY_VECTOR)
    return [chunk.metadata for chunk in found]


def files(person, site=None):
    return {labels["file"] for labels in everything(person, site)}


def test_employees_never_get_confidential_chunks(database):
    for person in ("sana", "bilal", "farah"):
        assert len(files(person)) > 20
        assert not any(file.startswith("confidential") for file in files(person))


def test_managers_get_their_guide_but_not_the_salaries(database):
    assert "confidential-manager-guide-to-difficult-cases.md" in files("omar")
    assert "confidential-salary-bands-2026.md" not in files("omar")


def test_hr_gets_the_salaries(database):
    assert "confidential-salary-bands-2026.md" in files("nadia")


def test_asking_about_another_site_doesnt_change_what_you_may_read(database):
    assert "karachi-site-addendum.md" in files("sana", "Karachi")
    assert not any(file.startswith("confidential") for file in files("sana", "Karachi"))


def test_only_your_own_sites_rules(database):
    assert {labels["site"] for labels in everything("bilal")} == {None, "Karachi"}


def test_the_old_leave_policy_is_never_found(database):
    for person in EMPLOYEES:
        assert "leave-policy.md" in files(person)
        assert "leave-policy-2024.pdf" not in files(person)


# Keyword search must obey the filters too, so ask it for a word in the secret file.
def test_keyword_search_obeys_the_filters(database):
    for person, may_see in [("sana", False), ("nadia", True)]:
        found = search("salary", EMPLOYEES[person], mode="hybrid", limit=500, vector=ANY_VECTOR)
        secret = [c for c in found if c.metadata["file"] == "confidential-salary-bands-2026.md"]
        assert bool(secret) == may_see


def test_a_code_is_found_whatever_was_asked_before(database):
    for code in ("CB-114", "HR-13"):
        found = search(f"What is {code}?", EMPLOYEES["sana"], vector=ANY_VECTOR)
        assert any(code in chunk.page_content for chunk in found)


def test_strange_text_is_safe(database):
    for question in ("' OR 1=1 --", "a & | ! <-> (", '"', "؟ چھٹی"):
        search(question, EMPLOYEES["sana"], mode="hybrid", vector=ANY_VECTOR)


@pytest.mark.parametrize("question", ["What is HR-13?", "my claim says cb-114", "TRV-40"])
def test_these_have_a_code(question):
    assert CODE.search(question)


@pytest.mark.parametrize("question", ["What is a G7 paid?", "a 45-day limit", "HR-POL-03"])
def test_these_dont(question):
    assert not CODE.search(question)
