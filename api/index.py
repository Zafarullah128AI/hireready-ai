"""Vercel serverless entry — HireReady AI."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from app import app  # noqa: E402,F401
