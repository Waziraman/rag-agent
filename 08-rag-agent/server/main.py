import json
import traceback
from collections.abc import Iterator
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent.assistant import answer, answer_approval, is_waiting
from people import EMPLOYEES, Employee

app = FastAPI()

ERROR = "Something went wrong. Look in the server terminal."


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    employee: str  # who is asking. A real app takes this from the login instead.
    thread: str = Field(min_length=1)  # which conversation this belongs to


class ApprovalRequest(BaseModel):
    approved: bool
    employee: str
    thread: str = Field(min_length=1)


@app.get("/api/employees")
def list_employees() -> list[dict]:
    return [asdict(person) for person in EMPLOYEES.values()]


@app.post("/api/chat")
def chat(request: ChatRequest) -> StreamingResponse:
    employee = find_employee(request.employee)
    if is_waiting(employee, request.thread):
        raise HTTPException(409, "Answer the open question first")
    return send(answer(request.message, employee, request.thread))


# The employee said yes or no to what the agent wants to send.
@app.post("/api/approval")
def approval(request: ApprovalRequest) -> StreamingResponse:
    employee = find_employee(request.employee)
    if not is_waiting(employee, request.thread):
        raise HTTPException(409, "There is nothing to approve")
    return send(answer_approval(request.approved, employee, request.thread))


def find_employee(employee_id: str) -> Employee:
    if employee_id not in EMPLOYEES:
        raise HTTPException(404, "Unknown employee")
    return EMPLOYEES[employee_id]


# Streams the events to the page while they happen, one JSON object per line.
def send(events: Iterator[dict]) -> StreamingResponse:
    def lines() -> Iterator[str]:
        try:
            for event in events:
                yield json.dumps(event) + "\n"
        except Exception:
            traceback.print_exc()  # the details go to the terminal
            yield json.dumps({"type": "error", "error": ERROR}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


# Any error we didn't expect ends up here. The details go to the terminal.
@app.exception_handler(Exception)
def unexpected_error(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"error": ERROR})
