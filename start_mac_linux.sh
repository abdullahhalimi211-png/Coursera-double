#!/usr/bin/env bash
cd "$(dirname "$0")"
PYTHONUTF8=1 .venv/bin/python dubber.py "$@"
