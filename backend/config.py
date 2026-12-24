"""All settings in one place, read from environment variables (or a .env file).

Put your keys in backend/.env (see .env.example); that file is git-ignored.
"""
import os
from pathlib import Path

try:  # optional: load backend/.env when python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"))
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY", "")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "multimodal")

# Where reports are written (was a hard-coded path on one laptop)
REPORT_DIR = Path(os.getenv("REPORT_DIR", BASE_DIR / "reports"))
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MAX_REPORT_MESSAGES = 5


def missing_keys(*names: str) -> list:
    """Names of the given settings that are empty, e.g. missing_keys('OPENAI_API_KEY')."""
    return [n for n in names if not globals().get(n)]
