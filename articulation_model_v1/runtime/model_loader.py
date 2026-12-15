import hashlib
import json
import logging
import math
import os
from pathlib import Path
import threading
import time

import cv2
import torch

from .._defaults import ASSETS_ROOT, CHANNEL_NAMES
from .model import ArticulationModel

logger = logging.getLogger(__name__)
_runtime = None
_lock = threading.Lock()
_threads_configured = False


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_config(config):
    expected = {"backbone": "resnet34", "pool_size": 4, "shared_dim": 512,
                "hidden_dim": 256, "rotation_representation": "quaternion"}
    if config.get("format_version") != 1 or config.get("architecture") != expected:
        raise ValueError("Unsupported inference architecture")
    if config.get("channel_names") != CHANNEL_NAMES:
        raise ValueError("Unsupported input channels")
    for key in ("depth_scale_mm", "translation_scale_mm"):
        if not isinstance(config.get(key), (float, int)) or not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"Invalid {key}")
    p = config.get("projection")
    expected_projection_keys = {
        "bits_per_channel", "height", "width", "max_level", "level_stride",
        "mm_per_level", "origin_z_mm",
    }
    if not isinstance(p, dict) or set(p) != expected_projection_keys:
        raise ValueError("Unsupported projection fields")
    if (p["height"], p["width"], p["bits_per_channel"], p["max_level"], p["level_stride"]) != (640, 640, 16, 65535, 32):
        raise ValueError("Unsupported projection")
    for key in ("mm_per_level", "origin_z_mm"):
        if not math.isfinite(p[key]) or p[key] <= 0:
            raise ValueError("Invalid projection scale")


def verify_assets(root):
    root = Path(root)
    info = json.loads((root / "model_info.json").read_text(encoding="utf-8"))
    checkpoint = root / "checkpoints/checkpoint.pt"
    with checkpoint.open("rb") as stream:
        if stream.read(128).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError("Checkpoint is a Git LFS pointer; fetch the actual weights")
    if sha256(checkpoint) != info["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA256 mismatch")
    config_path = root / "config/inference_config.json"
    if sha256(config_path) != info["config_sha256"]:
        raise ValueError("Inference config SHA256 mismatch")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    return config, info, checkpoint


def configure_threads():
    global _threads_configured
    if _threads_configured:
        return
    # Leave intra-op parallelism at PyTorch's environment-dependent default.
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    _threads_configured = True


class Runtime:
    def __init__(self, root):
        self.config, self.info, checkpoint = verify_assets(root)
        self.model = ArticulationModel(self.config["translation_scale_mm"])
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self, image):
        with torch.autocast(device_type="cpu", enabled=False):
            q, t, invalid = self.model(image.unsqueeze(0))
        return {"quaternion": dict(zip("wxyz", q[0].tolist())),
                "translation": dict(zip("xyz", t[0].tolist())),
                "moving_jaw": "upper", "translation_unit": "mm",
                "diagnostics": {"degenerate_rotation": bool(invalid[0])}}


def get_runtime():
    global _runtime
    with _lock:
        if _runtime is None:
            started = time.perf_counter()
            configure_threads()
            _runtime = Runtime(os.environ.get("MODEL_ASSETS_ROOT", ASSETS_ROOT))
            logger.info(json.dumps({"event": "model_loaded", "device": "cpu", "precision": "fp32",
                                    "duration_ms": (time.perf_counter() - started) * 1000}))
    return _runtime
