"""What the agent can do. LangChain shows the model each tool's name, its
description (the text in quotes) and its arguments, but never "runtime"."""

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from langchain.tools import ToolRuntime, tool
from langgraph.types import interrupt

from people import Employee
from rag.search import as_source, search
from settings import HR_REQUESTS

Site = Literal["Lahore", "Karachi", "Faisalabad", "Islamabad"]


# What our own code passes to every tool. The model can't see or change it, so it
# can't pretend that someone else is asking, whatever the user writes.
@dataclass(frozen=True)
class Context:
    employee: Employee


@tool(response_format="content_and_artifact")
def search_documents(
    question: str, runtime: ToolRuntime[Context], site: Site | None = None
) -> tuple[str, list[dict]]:
    """Search the company's HR documents: policies, guides, site rules, forms and FAQ.
    Returns the parts that fit best, with numbers for citing them.

    Args:
        question: What to look for, as a full question in English. Keep codes like HR-13 in it.
        site: Only when the question is about a site that isn't the employee's own.
    """
    results = search(question, runtime.context.employee, site)
    # The first part is what the model reads, and the second, the artifact, is for
    # our own code: the graph numbers the sources before the model sees them.
    sources = [as_source(chunk) for chunk in results]
    return f"{len(sources)} results", sources


@tool
def get_my_details(runtime: ToolRuntime[Context]) -> str:
    """Get the grade, site, job and years of service of the employee who is asking."""
    return runtime.context.employee.details()


@tool
def send_to_hr(question: str, runtime: ToolRuntime[Context]) -> str:
    """Send a question to the HR Helpdesk, in the employee's name. Only use it when the
    employee asks for it. They will see the text and must allow it first.

    Args:
        question: The question, complete and polite, as the employee would write it.
    """
    # The graph stops here and saves everything. It continues when the employee
    # has answered, and then interrupt() returns that answer.
    if not interrupt({"question": question}):
        return "The employee said no. Nothing was sent."

    request = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "employee": runtime.context.employee.id,
        "question": question,
    }
    with HR_REQUESTS.open("a") as file:
        file.write(json.dumps(request) + "\n")
    return "Sent to the HR Helpdesk."


TOOLS = [search_documents, get_my_details, send_to_hr]
