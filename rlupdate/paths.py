"""Where things live. The three large or generated locations can be moved with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
EVAL_ENV = ROOT / "eval"

RESULTS = Path(os.environ.get("RLUPDATE_RESULTS", ROOT / "results"))
ACTIVATIONS = Path(os.environ.get("RLUPDATE_ACTIVATIONS", ROOT / "activations"))
MODELS = Path(os.environ.get("RLUPDATE_MODELS", ROOT / "models"))  # Hugging Face cache and temporary variants
