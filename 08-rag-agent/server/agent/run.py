import json
import os
import re

from lmnr import Laminar, observe

from agent.callbacks import AgentCallbacks
from agent.prompt import SYSTEM_PROMPT
from agent.tools import Tool, execute_tool, make_tools
from people import Employee
from settings import client

MODEL = "gemini-3.5-flash-lite"

# A safety net, for when the model keeps searching and never answers.
MAX_ROUNDS = 8

KEEP_MESSAGES = 10  # how much of the conversation the model gets back

FALLBACK = "Sorry, I couldn't come up with an answer. Could you say it another way?"

# Tracing: with a Laminar key in .env, every run shows up in the Laminar
# dashboard. Without a key, the @observe lines below do nothing.
if os.environ.get("LMNR_PROJECT_API_KEY"):
    Laminar.initialize()


# Asks the model, streaming its answer: each piece of text goes to on_token as
# soon as it arrives. The stream sends each step in pieces, so we put the steps
# back together, to send them with the next request.
# Returns the new steps and the status: "requires_action" means it wants tools.
@observe(span_type="LLM")
def stream_model(
    steps: list[dict], tools: dict[str, Tool], callbacks: AgentCallbacks
) -> tuple[list[dict], str]:
    new_steps: dict[int, dict] = {}  # by their position in the answer
    arguments: dict[int, str] = {}  # a tool call's arguments arrive as JSON text
    status = "failed"

    stream = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM_PROMPT,
        input=steps,
        tools=[tool.definition() for tool in tools.values()],
        # A little thinking: without it, "the documents don't mention shares"
        # often became "we don't offer shares".
        generation_config={"max_output_tokens": 16000, "thinking_level": "medium"},
        store=False,
        stream=True,
    )
    for event in stream:
        match event.event_type:
            case "step.start":  # a new step: text, a tool call or a thought
                new_steps[event.index] = event.step.model_dump(mode="json", exclude_none=True)
            case "step.delta":  # the next piece of a step
                add_delta(new_steps[event.index], event.delta, event.index, arguments, callbacks)
            case "step.stop":  # a step is complete
                if event.index in arguments:
                    new_steps[event.index]["arguments"] = json.loads(arguments[event.index])
            case "interaction.completed":
                status = event.interaction.status
                usage = event.interaction.usage
                print(
                    f"[{status}, {usage.total_input_tokens} in, "
                    f"{usage.total_thought_tokens} thinking, "
                    f"{usage.total_output_tokens} out]",
                    flush=True,
                )
            case "error":
                raise RuntimeError(f"The model failed: {event.error.message}")

    return [new_steps[index] for index in sorted(new_steps)], status


def add_delta(step: dict, delta, index: int, arguments: dict, callbacks: AgentCallbacks) -> None:
    match delta.type:
        case "text":
            callbacks.on_token(delta.text)
            content = step.setdefault("content", [])
            if content and content[-1]["type"] == "text":
                content[-1]["text"] += delta.text
            else:
                content.append({"type": "text", "text": delta.text})
        case "arguments_delta":
            arguments[index] = arguments.get(index, "") + (delta.arguments or "")
        case "thought_signature":
            # The model needs its own thoughts back, signed, in the next request.
            step["signature"] = step.get("signature", "") + (delta.signature or "")


# Memory: the newest messages, turned into steps. We take out the source numbers:
# each question starts counting from 1 again, so an old [2] would be wrong now.
def history_to_steps(history: list[dict]) -> list[dict]:
    steps = []
    for message in history[-KEEP_MESSAGES:]:
        text = re.sub(r"\s*\[\d+(?:, *\d+)*\]", "", message["text"])
        step_type = "user_input" if message["role"] == "user" else "model_output"
        steps.append({"type": step_type, "content": [{"type": "text", "text": text}]})
    return steps


# The agent loop: ask the model, run the tools it asks for, add their results,
# and ask again. It ends when the model answers without asking for a tool.
@observe()
def run_agent(
    user_message: str,
    employee: Employee,
    history: list[dict] | None = None,
    callbacks: AgentCallbacks | None = None,
) -> str:
    callbacks = callbacks or AgentCallbacks()
    tools = make_tools(employee, callbacks.on_source)
    steps = history_to_steps(history or [])
    steps.append({"type": "user_input", "content": [{"type": "text", "text": user_message}]})
    answer = ""

    for _ in range(MAX_ROUNDS):
        new_steps, status = stream_model(steps, tools, callbacks)
        steps += new_steps  # keep what the model said, tool requests included
        answer += "".join(
            part["text"]
            for step in new_steps
            if step["type"] == "model_output"
            for part in step.get("content", [])
            if part["type"] == "text"
        )

        calls = [step for step in new_steps if step["type"] == "function_call"]
        if status != "requires_action" or not calls:
            break

        # call_id says which request a result answers, because the model can ask
        # for several tools at once.
        for call in calls:
            callbacks.on_tool_call_start(call["name"], call["arguments"])
            result = execute_tool(call["name"], call["arguments"], tools)
            print(f"  tool {call['name']}({call['arguments']})", flush=True)
            callbacks.on_tool_call_end(call["name"], result)
            steps.append(
                {
                    "type": "function_result",
                    "call_id": call["id"],
                    "name": call["name"],
                    "result": result,
                }
            )

    if not answer:
        callbacks.on_token(FALLBACK)
        answer = FALLBACK
    return answer
