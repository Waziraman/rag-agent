import sys
from pathlib import Path

# So that the evals can import the app's code, as server/main.py does.
sys.path.insert(0, str(Path(__file__).parents[1] / "server"))
