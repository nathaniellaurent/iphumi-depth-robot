"""Run LeRobot policies on Apple-silicon MPS and time them, fed by the iPhone camera or a still image.

    .venv-lerobot/bin/python scripts/policy_mps_bench.py --policy smolvla
    .venv-lerobot/bin/python scripts/policy_mps_bench.py --policy pi05 --dtype bfloat16
    .venv-lerobot/bin/python scripts/policy_mps_bench.py --policy smolvla --camera   # from Terminal.app

These are the public base checkpoints, not policies trained on the YAM, so the
actions they print are meaningless. What this measures is whether each model
loads and runs on MPS, how long one action chunk takes, and how much memory it
needs. --camera reads the iPhone (Continuity Camera) and must run from
Terminal.app, which has camera access; without it a still image or a grey test
frame is used, which times the same.
"""

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"
# Whatever transformers fetches at load time (SmolVLM2 config, PaliGemma tokenizer) stays in the repo.
os.environ.setdefault("HF_HUB_CACHE", str(MODELS / ".hf_cache"))
os.environ.setdefault("TORCH_HOME", str(MODELS / ".torch"))  # ACT's ResNet18 backbone from torchvision

import numpy as np  # noqa: E402
import torch  # noqa: E402

# Local copies from scripts/download_models.py; the hub id is the fallback.
POLICIES = {
    "act": "lerobot/act_aloha_sim_transfer_cube_human",
    "smolvla": "lerobot/smolvla_base",
    "pi05": "lerobot/pi05_base",
}


def resolve(name):
    local = MODELS / name
    return str(local) if (local / "config.json").exists() else POLICIES[name]


def mps_sync(device):
    if device == "mps":
        torch.mps.synchronize()


def mem_gb(device):
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return float("nan")


def load_policy(repo, device, dtype, rtc_horizon=None, cameras=None):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(repo)
    cfg.device = device
    if cameras is not None:
        # Keep only the first N camera inputs: fewer image tokens, like a one-iPhone setup.
        image_keys = [k for k in cfg.input_features if "image" in k]
        for k in image_keys[cameras:]:
            del cfg.input_features[k]
    if rtc_horizon:
        if not hasattr(cfg, "rtc_config"):
            sys.exit(f"{cfg.type} has no RTC support (flow-matching policies only: smolvla, pi0, pi05)")
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        cfg.rtc_config = RTCConfig(execution_horizon=rtc_horizon)  # guided: Jacobian guidance per step
    if hasattr(cfg, "compile_model"):
        cfg.compile_model = False  # torch.compile has no MPS support for these models
    if dtype and hasattr(cfg, "dtype"):
        cfg.dtype = getattr(torch, dtype)
    policy = get_policy_class(cfg.type).from_pretrained(repo, config=cfg)
    policy.to(device).eval()
    if not (Path(repo) / "policy_preprocessor.json").exists() and Path(repo).exists():
        # Older checkpoints (e.g. the ACT one) ship no processor files; ACT needs no tokenizer.
        print("  no saved processors; feeding raw tensors")
        return policy, None, None
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=repo,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


class FrameSource:
    """iPhone camera, an image file, or a grey test frame; yields HxWx3 RGB uint8."""

    def __init__(self, camera, image, device_name):
        self.cap = None
        if camera:
            import cv2
            sys.path.insert(0, str(Path(__file__).parent))
            from iphone_camera import ensure_camera_access
            from phone_camera import PhoneCamera, PhoneNotFound, find_phone

            ensure_camera_access()
            try:
                dev = find_phone(device_name)  # by device ID: an OpenCV index can open the Mac's own camera
            except PhoneNotFound as exc:
                sys.exit(str(exc))
            self.cap = PhoneCamera(dev, 1280, 720, 30)
            print(f"Camera: {dev.localizedName()}")
            self.cv2 = cv2
        elif image:
            import cv2
            bgr = cv2.imread(image)
            if bgr is None:
                sys.exit(f"Could not read {image}")
            self.still = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            print(f"Image: {image}")
        else:
            self.still = np.full((720, 1280, 3), 128, np.uint8)
            print("Image: grey test frame (pass --camera or --image for real input)")

    def read(self):
        if self.cap is None:
            return self.still
        for _ in range(100):
            ok, bgr = self.cap.read()
            if ok and bgr.mean() > 1:
                return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
        sys.exit("Camera stopped delivering frames.")


def build_observation(policy, rgb):
    """Every camera input gets the one iPhone frame; state is zeros."""
    import cv2

    obs = {}
    for key, feat in policy.config.image_features.items():
        _, h, w = feat.shape
        obs[key] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    if policy.config.robot_state_feature is not None:
        obs["observation.state"] = np.zeros(policy.config.robot_state_feature.shape, np.float32)
    return obs


def run_once(policy, pre, post, obs_np, device, task, rtc_kwargs=None):
    """Returns (chunk in model space, chunk in robot units)."""
    from lerobot.policies.utils import prepare_observation_for_inference

    obs = prepare_observation_for_inference(dict(obs_np), torch.device(device), task=task)
    if pre is not None:
        batch = pre(obs)
    else:
        batch = {k: v for k, v in obs.items() if isinstance(v, torch.Tensor)}
    policy.reset()
    raw = policy.predict_action_chunk(batch, **(rtc_kwargs or {}))
    chunk = post(raw) if post is not None else raw
    mps_sync(device)
    return raw, chunk


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=POLICIES, default="smolvla")
    p.add_argument("--repo", help="Hugging Face repo or local path, overrides --policy")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], help="pi0.5 only: weight precision")
    p.add_argument("--runs", type=int, default=10, help="timed chunks after 2 warm-up chunks")
    p.add_argument("--task", default="pick up the cup and put it in the bowl")
    p.add_argument("--camera", action="store_true", help="read the iPhone (run from Terminal.app)")
    p.add_argument("--camera-name", default="iPhone")
    p.add_argument("--image", help="use this image file instead of the camera")
    p.add_argument("--cameras", type=int, help="use only the first N camera inputs (default: all)")
    p.add_argument("--hz", type=float, default=50, help="control rate the actions are played at")
    p.add_argument("--rtc", action="store_true",
                   help="time guided real-time chunking: each chunk is inpainted onto the previous one")
    p.add_argument("--rtc-horizon", type=int, default=25,
                   help="RTC execution horizon s: actions played from each chunk before the next starts")
    p.add_argument("--rtc-delay", type=int, default=10, help="RTC inference delay d in control steps")
    args = p.parse_args()

    repo = args.repo or resolve(args.policy)
    print(f"torch {torch.__version__}, device {args.device}" + (
        f", RTC guided s={args.rtc_horizon} d={args.rtc_delay}" if args.rtc else ""))
    print(f"Loading {repo} ...")
    t0 = time.time()
    policy, pre, post = load_policy(repo, args.device, args.dtype,
                                    args.rtc_horizon if args.rtc else None, args.cameras)
    n_params = sum(p.numel() for p in policy.parameters()) / 1e6
    print(f"  loaded in {time.time() - t0:.1f} s: {n_params:,.0f} M params, "
          f"{next(policy.parameters()).dtype}, MPS memory {mem_gb(args.device):.1f} GB")
    print(f"  cameras {list(policy.config.image_features)}, "
          f"state {getattr(policy.config.robot_state_feature, 'shape', None)}, "
          f"action {policy.config.action_feature.shape}")

    frames = FrameSource(args.camera, args.image, args.camera_name)

    times, prev_raw = [], None
    for i in range(args.runs + 2):
        obs = build_observation(policy, frames.read())
        rtc_kwargs = None
        if args.rtc and prev_raw is not None:
            # What's left of the previous chunk once s actions have been played.
            rtc_kwargs = {"prev_chunk_left_over": prev_raw[:, args.rtc_horizon:],
                          "inference_delay": args.rtc_delay,
                          "execution_horizon": args.rtc_horizon}
        t = time.perf_counter()
        prev_raw, chunk = run_once(policy, pre, post, obs, args.device, args.task, rtc_kwargs)
        dt = time.perf_counter() - t
        if i >= 2:
            times.append(dt)
        tag = "warm-up" if i < 2 else f"run {i - 1}"
        print(f"  {tag:8s} {dt * 1000:7.0f} ms  chunk {tuple(chunk.shape)}  "
              f"first action {np.round(chunk[0, 0, :6].float().cpu().numpy(), 3)}")

    med = statistics.median(times)
    steps = chunk.shape[1]
    print(f"\n{repo} on {args.device}: median {med * 1000:.0f} ms per {steps}-step chunk "
          f"(min {min(times) * 1000:.0f}, max {max(times) * 1000:.0f}), "
          f"peak MPS memory {mem_gb(args.device):.1f} GB")
    dt_ctrl = 1 / args.hz
    d = int(np.ceil(med / dt_ctrl))
    print(f"  at {args.hz:.0f} Hz: one control step is {dt_ctrl * 1000:.0f} ms, so inference spans d = {d} steps; "
          f"a {steps}-step chunk lasts {steps * dt_ctrl:.2f} s")
    print(f"  per-step replanning needs d = 1: {'fits' if d <= 1 else 'does not fit'}; "
          f"chunked/RTC with s = {args.rtc_horizon} needs d <= s and d <= {steps} - s: "
          f"{'fits' if d <= min(args.rtc_horizon, steps - args.rtc_horizon) else 'does not fit'}")


if __name__ == "__main__":
    main()
