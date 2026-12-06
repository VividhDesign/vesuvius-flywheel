#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -eq 0 ]; then
  exec vesuvius-flywheel --help
fi

if [ "$1" = "pytest" ]; then
  shift
  exec python3.12 -m pytest "$@"
fi

exec vesuvius-flywheel "$@"
