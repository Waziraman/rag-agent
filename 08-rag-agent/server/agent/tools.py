from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from people import Employee
from rag.database import connect
from rag.search import Found, search


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    execute: Callable[[BaseModel], str]

    # What the model sees: the name, the description and the schema, never the code.
    def definition(self) -> dict:
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.args.model_json_schema(),
        }


class NoArgs(BaseModel):
    pass


class SearchArgs(BaseModel):
    question: str = Field(
        description="What to look for, as a full question in English. Keep codes like HR-13 in it."
    )
    site: Literal["Lahore", "Karachi", "Faisalabad", "Islamabad"] | None = Field(
        default=None,
        description="Only when the question is about a site that isn't the employee's own",
    )


# The tools for one employee and one question. The employee is fixed here, in
# our code. The model can't pass another one, whatever the user writes.
def make_tools(employee: Employee, on_source: Callable[[int, Found], None]) -> dict[str, Tool]:
    numbers: dict[int, int] = {}  # chunk id -> its number in the answer

    def search_documents(args: SearchArgs) -> str:
        with connect() as connection:
            results = search(connection, args.question, employee, args.site)
        parts = []
        for found in results:
            if found.chunk_id not in numbers:  # the same chunk keeps its number
                numbers[found.chunk_id] = len(numbers) + 1
                on_source(numbers[found.chunk_id], found)
            parts.append(format_source(numbers[found.chunk_id], found))
        return "\n\n".join(parts) or "Nothing found."

    def get_my_details(args: NoArgs) -> str:
        return employee.details()

    tools = [
        Tool(
            "search_documents",
            "Search the company's HR documents: policies, guides, site rules, forms and FAQ. "
            "Returns the parts that fit best, with numbers for citing them.",
            SearchArgs,
            search_documents,
        ),
        Tool(
            "get_my_details",
            "Get the grade, site, job and years of service of the employee who is asking",
            NoArgs,
            get_my_details,
        ),
    ]
    return {tool.name: tool for tool in tools}


def format_source(number: int, found: Found) -> str:
    site = f' site="{found.site} only"' if found.site else ""
    return (
        f'<source number="{number}" document="{found.title}" section="{found.heading}" '
        f'effective="{found.effective}" status="{found.status}"{site}>\n{found.text}\n</source>'
    )


# Whatever happens, the model gets text back, so it can tell the user.
def execute_tool(name: str, args: dict, tools: dict[str, Tool]) -> str:
    tool = tools.get(name)
    if tool is None:
        return f"Unknown tool: {name}"
    try:
        return tool.execute(tool.args.model_validate(args))
    except ValidationError as error:
        return f"Invalid arguments for {name}: {error}"
