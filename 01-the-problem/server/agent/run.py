import re

from agent.callbacks import AgentCallbacks
from agent.prompt import SYSTEM_PROMPT
from people import Employee
from settings import DOCUMENTS, client

MODEL = "gemini-3.5-flash-lite"

KEEP_MESSAGES = 10  # how much of the conversation the model gets back


# Memory: the newest messages, turned into steps. We take out source numbers
# like [2]: each question starts counting from 1 again, so an old one is wrong.
def history_to_steps(history: list[dict]) -> list[dict]:
    steps = []
    for message in history[-KEEP_MESSAGES:]:
        text = re.sub(r"\s*\[\d+(?:, *\d+)*\]", "", message["text"])
        step_type = "user_input" if message["role"] == "user" else "model_output"
        steps.append({"type": step_type, "content": [{"type": "text", "text": text}]})
    return steps


# One call to the model. Each piece of the answer goes to on_token as it arrives.
def stream_answer(system_prompt: str, steps: list[dict], callbacks: AgentCallbacks) -> str:
    answer = ""
    stream = client.interactions.create(
        model=MODEL,
        system_instruction=system_prompt,
        input=steps,
        generation_config={"max_output_tokens": 16000, "thinking_level": "medium"},
        store=False,
        stream=True,
    )
    for event in stream:
        match event.event_type:
            case "step.delta" if event.delta.type == "text":
                callbacks.on_token(event.delta.text)
                answer += event.delta.text
            case "interaction.completed":
                usage = event.interaction.usage
                print(
                    f"[{event.interaction.status}, {usage.total_input_tokens} in, "
                    f"{usage.total_output_tokens} out]",
                    flush=True,
                )
            case "error":
                raise RuntimeError(f"The model failed: {event.error.message}")
    return answer


# Every Markdown document, one after another, in one long text.
def all_documents() -> str:
    paths = sorted(DOCUMENTS.glob("*.md"))
    return "\n\n".join(path.read_text() for path in paths)


def run_agent(
    user_message: str,
    employee: Employee,
    history: list[dict] | None = None,
    callbacks: AgentCallbacks | None = None,
) -> str:
    callbacks = callbacks or AgentCallbacks()
    steps = history_to_steps(history or [])
    steps.append({"type": "user_input", "content": [{"type": "text", "text": user_message}]})
    prompt = f"{SYSTEM_PROMPT}\n\nThe company's documents:\n\n{all_documents()}"
    return stream_answer(prompt, steps, callbacks)
