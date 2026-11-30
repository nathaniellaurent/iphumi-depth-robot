#!/usr/bin/env bash
# Show the training curves of the Modal runs in a local Trackio dashboard (free; no Hugging Face Space needed).
#
# lerobot-train logs every metric to a Trackio database. In the Modal container that database lives on the
# volume, at /hf/trackio. This script downloads it and opens the dashboard on this machine.
# It is a snapshot: run the script again to refresh.
#
# Usage:
#   scripts/show_training_curves.sh
#   scripts/show_training_curves.sh <project>
#
# Variables you can override: VOLUME (Modal volume, default iphumi), DEST (download folder).
set -euo pipefail

PROJECT=${1:-iphumi}
VOLUME=${VOLUME:-iphumi}
DEST=${DEST:-outputs/trackio_db}

for tool in modal trackio; do
  command -v "$tool" >/dev/null || { echo "'$tool' not found. Run: conda activate vla"; exit 1; }
done

mkdir -p "$DEST"
echo "Downloading /hf/trackio from Modal volume '$VOLUME' into $DEST ..."
modal volume get --force "$VOLUME" /hf/trackio "$DEST"

# the download may nest the files one folder down, so look for the project's database
DB=$(find "$DEST" -name "$PROJECT.db" -print | head -n 1)
if [[ -z "$DB" ]]; then
  echo "No $PROJECT.db in the download. Databases found:"
  find "$DEST" -name "*.db" -print
  echo "If the run only just started, Modal may not have written the file to the volume yet."
  exit 1
fi

echo "Opening the dashboard for $DB (Ctrl-C to close)"
TRACKIO_DIR="$(cd "$(dirname "$DB")" && pwd)" trackio show --project "$PROJECT"
