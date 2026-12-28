import json
import queue
import threading
import traceback
from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent.callbacks import AgentCallbacks
from agent.run import run_agent
from people import EMPLOYEES
from rag.search import Found

app = FastAPI()


class HistoryMessage(BaseModel):
    role: Literal["user", "agent"]
    text: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[HistoryMessage] = []  # the conversation so far, oldest first
    employee: str  # who is asking. A real app takes this from the login instead.


@app.get("/api/employees")
def list_employees() -> list[dict]:
    return [asdict(person) for person in EMPLOYEES.values()]


# The page sends a question. We run the agent and stream back what it does, one
# JSON event per line:
#   {"type": "token", "text": "..."}                    a piece of the answer
#   {"type": "tool_start", "name": "...", "args": {}}   a tool starts
#   {"type": "source", "number": 1, "title": "...", ...} a chunk it may cite
#   {"type": "error", "error": "..."}                   something went wrong
@app.post("/api/chat")
def chat(request: ChatRequest) -> StreamingResponse:
    employee = EMPLOYEES.get(request.employee)
    if employee is None:
        raise HTTPException(404, "Unknown employee")

    events = queue.Queue()  # the agent puts events in, the response takes them out

    def send_source(number: int, found: Found) -> None:
        events.put(
            {
                "type": "source",
                "number": number,
                "title": found.title,
                "code": found.code,
                "version": found.version,
                "heading": found.heading,
                "page": found.page,
                "text": found.text,
            }
        )

    callbacks = AgentCallbacks(
        on_token=lambda text: events.put({"type": "token", "text": text}),
        on_tool_call_start=lambda name, args: events.put(
            {"type": "tool_start", "name": name, "args": args}
        ),
        on_source=send_source,
    )

    # The agent runs in its own thread, so we can send events while it works.
    def work() -> None:
        try:
            history = [message.model_dump() for message in request.history]
            run_agent(request.message, employee, history, callbacks)
        except Exception:
            traceback.print_exc()  # the details go to the terminal
            message = "Something went wrong. Look in the server terminal."
            events.put({"type": "error", "error": message})
        finally:
            events.put(None)  # the end

    threading.Thread(target=work, daemon=True).start()

    def stream():
        while (event := events.get()) is not None:
            yield json.dumps(event) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


# Any error we didn't expect ends up here. The details go to the terminal.
@app.exception_handler(Exception)
def unexpected_error(request: Request, error: Exception) -> JSONResponse:
    message = "Something went wrong. Look in the server terminal."
    return JSONResponse(status_code=500, content={"error": message})
