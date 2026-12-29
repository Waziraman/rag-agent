"""The agent, as a LangGraph graph:

START -> agent -> END          the model answers
           |  ^
           v  |
          tools                the model wants a tool
"""

from collections.abc import Iterator

from langchain_core.messages import AIMessageChunk, AnyMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command

from agent.prompt import SYSTEM_PROMPT
from agent.tools import TOOLS, Context
from people import Employee
from settings import model

# A safety net, for when the model keeps searching and never answers. Each visit
# to a node counts as one step.
MAX_STEPS = 16

FALLBACK = "Sorry, I couldn't come up with an answer. Could you say it another way?"

model_with_tools = model.bind_tools(TOOLS)


# --- The graph ----------------------------------------------------------------
# MessagesState is the agent's memory: a list of messages. What a node returns is
# added to the end of the list.
def agent(state: MessagesState) -> dict:
    messages = [SystemMessage(SYSTEM_PROMPT), *with_sources(state["messages"])]
    answer = model_with_tools.invoke(messages)
    usage = answer.usage_metadata or {}
    print(f"[{usage.get('input_tokens')} in, {usage.get('output_tokens')} out]", flush=True)
    return {"messages": [answer]}


builder = StateGraph(MessagesState, context_schema=Context)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)  # to "tools", or to the end
builder.add_edge("tools", "agent")

# The checkpointer saves the state after every step, for each conversation. That
# is how the agent remembers, and how it can wait for an answer in the middle.
# This one keeps it in memory, so a restart of the server forgets everything.
graph = builder.compile(checkpointer=InMemorySaver())


# --- Sources ------------------------------------------------------------------
# Gives every chunk in the conversation its own number. A chunk that is found
# again keeps the number it has, so [2] always means the same text.
def number_sources(messages: list[AnyMessage]) -> dict[int, dict]:
    numbers: dict[str, int] = {}
    sources = {}
    for message in messages:
        for source in getattr(message, "artifact", None) or []:
            number = numbers.setdefault(source["id"], len(numbers) + 1)
            sources[number] = source
    return sources


# Puts the numbered chunks into the search results, for the model to read.
def with_sources(messages: list[AnyMessage]) -> list[AnyMessage]:
    numbers = {source["id"]: number for number, source in number_sources(messages).items()}
    ready = []
    for message in messages:
        if isinstance(message, ToolMessage) and message.artifact:
            parts = [format_source(numbers[source["id"]], source) for source in message.artifact]
            message = message.model_copy(update={"content": "\n\n".join(parts)})
        ready.append(message)
    return ready


def format_source(number: int, source: dict) -> str:
    site = f' site="{source["site"]} only"' if source["site"] else ""
    return (
        f'<source number="{number}" document="{source["title"]}" section="{source["heading"]}" '
        f'effective="{source["effective"]}" status="{source["status"]}"{site}>\n'
        f"{source['text']}\n</source>"
    )


# --- Talking to the page --------------------------------------------------------
# A thread is one conversation. The employee is part of its name, so nobody can
# open a conversation of someone else.
def settings_for(employee: Employee, thread: str) -> dict:
    return {
        "configurable": {"thread_id": f"{employee.id}:{thread}"},
        "recursion_limit": MAX_STEPS,
    }


def answer(question: str, employee: Employee, thread: str) -> Iterator[dict]:
    return run({"messages": [("user", question)]}, employee, thread)


# Continues after interrupt(), with what the employee decided.
def answer_approval(approved: bool, employee: Employee, thread: str) -> Iterator[dict]:
    return run(Command(resume=approved), employee, thread)


def is_waiting(employee: Employee, thread: str) -> bool:
    return bool(graph.get_state(settings_for(employee, thread)).interrupts)


# Runs the graph, and turns what happens in it into events for the page:
#   {"type": "token", "text": "..."}                     a piece of the answer
#   {"type": "tool_start", "name": "...", "args": {}}    the model wants a tool
#   {"type": "source", "number": 1, "title": "...", ...}  a chunk it may cite
#   {"type": "approval", "question": "..."}              it waits for a yes or no
def run(start: dict | Command, employee: Employee, thread: str) -> Iterator[dict]:
    config = settings_for(employee, thread)
    messages = graph.get_state(config).values.get("messages", [])  # from earlier questions
    stream = graph.stream(
        start, config, context=Context(employee), stream_mode=["messages", "updates"]
    )
    try:
        for mode, data in stream:
            if mode == "messages":  # the model's words, as they arrive
                message, _ = data
                if isinstance(message, AIMessageChunk) and message.text:
                    yield {"type": "token", "text": message.text}
            elif "__interrupt__" in data:
                yield {"type": "approval", **data["__interrupt__"][0].value}
            elif "agent" in data:
                for call in data["agent"]["messages"][0].tool_calls:
                    print(f"  tool {call['name']}({call['args']})", flush=True)
                    yield {"type": "tool_start", "name": call["name"], "args": call["args"]}
            elif "tools" in data:
                messages += data["tools"]["messages"]
                for number, source in number_sources(messages).items():
                    yield {"type": "source", "number": number, **source}
    except GraphRecursionError:
        yield {"type": "token", "text": FALLBACK}
