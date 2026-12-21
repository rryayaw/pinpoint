"""Vercel entry point: every /api/* request is rewritten here (vercel.json) and served by app/server.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from server import Handler  # noqa: E402


class handler(Handler):
    """Vercel finds the function by this top-level class name."""
