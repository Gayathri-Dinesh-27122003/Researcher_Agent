# Centralised config — all other files import from here, never use os.getenv elsewhere

import os

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Section 1 — API Keys (loaded from .env)
# ---------------------------------------------------------------------------

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")

SERPAPI_KEY: str = os.getenv("SERPAPI_KEY", "")

REDDIT_CLIENT_ID: str = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET: str = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT: str = os.getenv("REDDIT_USER_AGENT", "wedding_research_bot/1.0")

YOUTUBE_API_KEY: str = os.getenv("YOUTUBE_API_KEY", "")

# ---------------------------------------------------------------------------
# Section 2 — Research Settings
# ---------------------------------------------------------------------------

TARGET_CITIES: list = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai"]

TARGET_SUBREDDITS: list = [
	"IndianWedding",
	"india",
	"weddingplanning",
	"AskIndia",
]

MIN_RESULTS_REQUIRED: int = 30
MAX_RESULTS_PER_SOURCE: int = 15

# ---------------------------------------------------------------------------
# Section 3 — Output Settings
# ---------------------------------------------------------------------------

OUTPUT_DIR: str = "Output/"
REPORT_FILENAME: str = "report.md"
RAW_DATA_FILENAME: str = "raw_data.json"
CONTACTS_FILENAME: str = "contacts.csv"

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_REQUIRED_KEYS: dict = {
	"SERPAPI_KEY": SERPAPI_KEY,
	"REDDIT_CLIENT_ID": REDDIT_CLIENT_ID,
	"REDDIT_CLIENT_SECRET": REDDIT_CLIENT_SECRET,
	"YOUTUBE_API_KEY": YOUTUBE_API_KEY,
}


def validate_config() -> None:
	"""Raise a clear error if any required API key is missing."""
	# At least one LLM key must be present
	if not OPENAI_API_KEY and not ANTHROPIC_API_KEY:
		raise EnvironmentError(
			"Missing LLM key: set OPENAI_API_KEY or ANTHROPIC_API_KEY in your .env file."
		)

	missing = [name for name, value in _REQUIRED_KEYS.items() if not value]
	if missing:
		raise EnvironmentError(
			f"Missing required environment variables: {', '.join(missing)}. "
			"Add them to your .env file."
		)
