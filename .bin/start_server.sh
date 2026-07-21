#!/usr/bin/env bash
set -e

# Resolve project root directory dynamically (parent directory of .bin)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"

# Auto-create .env from .env.example if missing
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    echo "Creating .env from .env.example..."
    cp .env.example .env
fi

# Auto-create .venv and install requirements if missing
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment (.venv)..."
    python3 -m venv .venv
    echo "Installing dependencies..."
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
fi

# Port default to 8003 or PORT environment variable
PORT="${PORT:-8003}"

echo "Starting Gemma 4 E2B Local Inference API server on port ${PORT}..."
exec .venv/bin/uvicorn main:app --host 0.0.0.0 --port "${PORT}" --reload