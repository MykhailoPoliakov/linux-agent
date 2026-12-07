#!/usr/bin/env bash

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
python="$script_dir/.venv/bin/python"

if [[ ! -x "$python" ]]; then
    echo "Python environment not found. Run: python3 -m venv \"$script_dir/.venv\" && \"$script_dir/.venv/bin/pip\" install ollama" >&2
    exit 1
fi

if ! command -v ollama >/dev/null 2>&1; then
    echo "Ollama is not installed or not on PATH." >&2
    exit 1
fi

if ! ollama list >/dev/null 2>&1; then
    echo "Starting Ollama..."
    ollama serve &
    server_pid=$!
    for ((attempt = 0; attempt < 30; attempt++)); do
        if ollama list >/dev/null 2>&1; then
            break
        fi
        if ! kill -0 "$server_pid" 2>/dev/null; then
            wait "$server_pid"
            echo "Ollama failed to start." >&2
            exit 1
        fi
        sleep 1
    done
    if ! ollama list >/dev/null 2>&1; then
        echo "Ollama did not become ready within 30 seconds." >&2
        exit 1
    fi
fi

exec "$python" "$script_dir/main.py" "$@"