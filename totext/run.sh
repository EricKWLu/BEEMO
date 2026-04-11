#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/ollama-env/bin/activate"
python "$SCRIPT_DIR/voice-to-text.py"
