#!/bin/zsh
# Stream the iPhone Continuity Camera in a Terminal.app window.
# Double-click this file in Finder, or run `sh scripts/open_iphone_camera.sh`.
# Terminal asks macOS for camera access on the first run; click Allow.

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1

if [[ ! -x .venv/bin/python ]]; then
  PY=""
  for c in python3.13 python3.12 python3.11 python3.10; do
    if command -v "$c" >/dev/null; then PY="$c"; break; fi
  done
  if [[ -z "$PY" ]]; then
    echo "Need Python 3.10+ (e.g. brew install python@3.13)."; read -r "?Press return to close."; exit 1
  fi
  echo "Creating .venv with $PY ..."
  "$PY" -m venv .venv && .venv/bin/pip install -q --upgrade pip \
    && .venv/bin/pip install -q -r scripts/requirements-camera.txt || { read -r "?Setup failed. Press return to close."; exit 1; }
fi

echo "== Cameras =="
.venv/bin/python scripts/iphone_camera.py --list || { read -r "?Press return to close."; exit 1; }
echo
echo "Live preview: press q in the preview window to quit."
.venv/bin/python scripts/iphone_camera.py --preview "$@"
