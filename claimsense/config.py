"""Central configuration for ClaimSense.  
All settings come from environment variables (loaded from a local .env file by python-dotenv). 
Nothing secret is ever hard-coded in source files.
"""
from __future__ import annotations
  
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root (one level above this package).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env",  override=True)

def _float(name: str, default: float) -> float:
    """Read a float env var, falling back to a default."""
    return float(os.getenv(name, default))

@dataclass(frozen=True)
class Settings:
# --- Claude API -------------------------------------------------------
    anthropic_api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    # A capable model for agents/reasoning, a fast cheap model for extraction.
    agent_model: str = field(default_factory=lambda: os.getenv("CLAUDE_AGENT_MODEL", "claude-sonnet-5-5"))
    fast_model: str = field(default_factory=lambda: os.getenv("CLAUDE_FAST_MODEL", "claude-haiku-5-5"))
 
    # --- Paths -------------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / os.getenv("DATA_DIR", "data"))
 
    # --- Business rules (enforced in CODE, not just in prompts) ------------
    refund_auto_limit_usd: float = field(default_factory=lambda: _float("REFUND_AUTO_LIMIT_USD", 500.0))
    extraction_auto_accept: float = field(default_factory=lambda: _float("EXTRACTION_AUTO_ACCEPT", 0.85))
    review_min_confidence: float = field(default_factory=lambda: _float("REVIEW_MIN_CONFIDENCE", 0.7))
     
    # --- Synthetic data "as-of" date (claims paid after this are unseen) ---
    as_of_date: str = field(default_factory=lambda: os.getenv("AS_OF_DATE", "2025-12-31"))
 
settings = Settings()
