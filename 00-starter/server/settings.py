import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

TOP_FOLDER = Path(__file__).parents[2]  # the folder with .env and documents/
DOCUMENTS = TOP_FOLDER / "documents"

load_dotenv(TOP_FOLDER / ".env")  # puts GEMINI_API_KEY in the environment

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/rag"
)

# If the model is overloaded, or we hit the free tier's limit of requests per
# minute, wait 10 seconds, then 20, then 40, then give up.
client = genai.Client(
    http_options={"timeout": 30_000, "retry_options": {"attempts": 4, "initial_delay": 10}}
)
