"""Download policy checkpoints into the repo's models/ folder (gitignored).

    .venv-lerobot/bin/python scripts/download_models.py              # act, smolvla, pi05
    .venv-lerobot/bin/python scripts/download_models.py smolvla act

Each checkpoint lands in models/<name>/. Files that LeRobot or transformers
fetch on their own at load time (the SmolVLM2 backbone config, the PaliGemma
tokenizer) go to models/.hf_cache, which policy_mps_bench.py also points at,
so nothing lands in ~/.cache.

pi0.5 needs the PaliGemma tokenizer from google/paligemma-3b-pt-224, which is
gated: accept the licence on its Hugging Face page and run `hf auth login`
first, or the pi05 tokenizer step is skipped with a note.
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODELS = REPO / "models"
os.environ.setdefault("HF_HUB_CACHE", str(MODELS / ".hf_cache"))

from huggingface_hub import snapshot_download  # noqa: E402  (after HF_HUB_CACHE is set)

CHECKPOINTS = {
    "act": "lerobot/act_aloha_sim_transfer_cube_human",
    "smolvla": "lerobot/smolvla_base",
    "pi05": "lerobot/pi05_base",
}
# Pulled by the checkpoints above at load time; fetched now so the first run is offline-ready.
SUPPORT = {
    # smolvla_base sets load_vlm_weights, so it reads SmolVLM2's model.safetensors (2 GB) before
    # its own weights; the repo's other ~5.5 GB are ONNX exports it never touches.
    "smolvla": [("HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
                 ["*.json", "*.txt", "*.jinja", "model.safetensors"])],
    # Tokenizer only (not the 11.7 GB PaliGemma weights). AutoTokenizer also reads the small
    # config files to pick the tokenizer class, so they're needed for offline loading.
    "pi05": [("google/paligemma-3b-pt-224", ["tokenizer*", "*.json", "*.model"])],
}


def main():
    names = sys.argv[1:] or list(CHECKPOINTS)
    for name in names:
        if name not in CHECKPOINTS:
            sys.exit(f"Unknown model {name!r}; choose from {list(CHECKPOINTS)}")
        repo = CHECKPOINTS[name]
        print(f"== {name}: {repo} -> models/{name}", flush=True)
        snapshot_download(repo, local_dir=MODELS / name)
        for support_repo, patterns in SUPPORT.get(name, []):
            try:
                snapshot_download(support_repo, allow_patterns=patterns)
                print(f"   + {support_repo} (models/.hf_cache)", flush=True)
            except Exception as e:  # gated repo without a login
                print(f"   ! {support_repo} not downloaded ({type(e).__name__}). "
                      "Accept its licence on huggingface.co and run `hf auth login`.", flush=True)
        print(f"DONE {name}", flush=True)


if __name__ == "__main__":
    main()
