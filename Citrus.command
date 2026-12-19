#!/bin/bash
# Double-click in Finder to play Citrus. Closing this Terminal window quits.
cd "$(dirname "$0")" || exit 1
exec .venv/bin/python play_app.py "$@"
