"""Development launcher that ignores generated RAG data during reloads."""

from __future__ import annotations

from pathlib import Path

import uvicorn


PROJECT_ROOT = Path(__file__).resolve().parent
RELOAD_EXCLUDES = [
    "uploads/*",
    "vectorstore/*",
    "logs/*",
    "index/*",
    "cache/*",
    ".venv/*",
    "__pycache__/*",
]


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=[str(PROJECT_ROOT)],
        reload_excludes=RELOAD_EXCLUDES,
    )
