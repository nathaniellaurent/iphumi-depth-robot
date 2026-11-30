"""Launcher for the VS Code Run button: runs  scripts/tape_bowl_v2.sh prepare  (see that file for what it does)."""
import os
import subprocess
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
env_dir = Path(sys.executable).resolve().parents[1]  # .../miniconda3/envs/vla
conda = os.environ.get("CONDA_EXE") or str(env_dir.parents[1] / "condabin" / "conda")
# conda run: a properly activated env, so the nested "conda run -n iphumi" in 01_process_iphumi.sh switches cleanly.
# caffeinate -i: keep the Mac from idle-sleeping while this runs.
cmd = ["caffeinate", "-i", conda, "run", "-n", env_dir.name, "--no-capture-output", "bash", "scripts/tape_bowl_v2.sh", "prepare"]
sys.exit(subprocess.call(cmd, cwd=repo))
