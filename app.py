#!/usr/bin/env python3
"""
LLM Pipeline Explorer - Python Entrypoint
Run: python3 app.py

Starts the full application (FastAPI backend + embedded React frontend).
Accessible at: http://localhost:8000
"""

import sys
import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from pathlib import Path

# Auto-switch to virtual environment if running with system Python
ROOT_DIR = Path(__file__).resolve().parent
VENV_PYTHON = ROOT_DIR / ".venv" / "bin" / "python"

if VENV_PYTHON.exists() and sys.executable != str(VENV_PYTHON):
    # Re-execute inside .venv where torch, transformers & fastapi are installed
    script_path = str(Path(__file__).resolve())
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), script_path] + sys.argv[1:])

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 60)
    print("🧠  LLM PIPELINE EXPLORER")
    print("=" * 60)
    print("🚀  Web App:  http://localhost:8000")
    print("📚  Swagger:  http://localhost:8000/docs")
    print("=" * 60 + "\n")
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
