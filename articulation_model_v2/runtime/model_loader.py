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

from .._defaults import ASSETS_ROOT, CHANNEL_NAMES, MODEL_ID
from .image_io import build_xy
from .model import ArticulationModel


logger = logging.getLogger(__name__)
_runtime = None
_lock = threading.Lock()
_threads_configured = False


EXPECTED_ARCHITECTURE = {
    "type": "dual_jaw_conv_xy",
    "backbone": "resnet34",
    "stride16_channels": 256,
    "stride32_input_channels": 512,
    "interaction_dim": 256,
    "pooling": "spatial_masked_avg",
    "pool_size": 4,
    "shared_dim": 512,
    "hidden_dim": 256,
    "rotation_representation": "quaternion",
    "xy_mlp": [2, 64, 256],
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _positive_number(config, key):
    value = config.get(key)
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid {key}")


def validate_config(config):
    if config.get("format_version") != 2:
        raise ValueError("Unsupported inference-config version")
    if config.get("architecture") != EXPECTED_ARCHITECTURE:
        raise ValueError("Unsupported inference architecture")
    if config.get("channel_names") != CHANNEL_NAMES:
        raise ValueError("Unsupported input channels")
    for key in ("depth_scale_mm", "xy_scale_mm", "translation_scale_mm"):
        _positive_number(config, key)

    projection = config.get("projection")
    expected_keys = {
        "bits_per_channel",
        "height",
        "width",
        "max_level",
        "level_stride",
        "mm_per_level",
        "mm_per_pixel",
        "origin_x_mm",
        "origin_y_mm",
        "origin_z_mm",
    }
    if not isinstance(projection, dict) or set(projection) != expected_keys:
        raise ValueError("Unsupported projection fields")
    if (
        projection["height"],
        projection["width"],
        projection["bits_per_channel"],
        projection["max_level"],
        projection["level_stride"],
    ) != (640, 640, 16, 65535, 32):
        raise ValueError("Unsupported projection")
    for key in (
        "mm_per_level",
        "mm_per_pixel",
        "origin_x_mm",
        "origin_y_mm",
        "origin_z_mm",
    ):
        _positive_number(projection, key)
    expected_x = projection["width"] * projection["mm_per_pixel"] / 2
    expected_y = projection["height"] * projection["mm_per_pixel"] / 2
    if not math.isclose(projection["origin_x_mm"], expected_x, rel_tol=1e-6):
        raise ValueError("Unsupported X origin")
    if not math.isclose(projection["origin_y_mm"], expected_y, rel_tol=1e-6):
        raise ValueError("Unsupported Y origin")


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
    # Preserve PyTorch's environment-dependent intra-op default, as in v1.
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    _threads_configured = True


class Runtime:
    def __init__(self, root):
        self.config, self.info, checkpoint = verify_assets(root)
        self.xy = build_xy(self.config)
        self.model = ArticulationModel(self.config["translation_scale_mm"])
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self, batch):
        expected = {"image", "xy", "upper_mask", "lower_mask"}
        if set(batch) != expected:
            raise RuntimeError("Invalid internal model input")
        batched = {key: value.unsqueeze(0) for key, value in batch.items()}
        with torch.autocast(device_type="cpu", enabled=False):
            quaternion, translation, degenerate = self.model(batched)
        return {
            "quaternion": dict(zip("wxyz", quaternion[0].tolist())),
            "translation": dict(zip("xyz", translation[0].tolist())),
            "moving_jaw": "upper",
            "translation_unit": "mm",
            "diagnostics": {"degenerate_rotation": bool(degenerate[0])},
        }


def get_runtime():
    global _runtime
    with _lock:
        if _runtime is None:
            started = time.perf_counter()
            configure_threads()
            _runtime = Runtime(os.environ.get("MODEL_ASSETS_ROOT", ASSETS_ROOT))
            logger.info(
                json.dumps(
                    {
                        "event": "model_loaded",
                        "model_id": MODEL_ID,
                        "device": "cpu",
                        "duration_ms": round(
                            (time.perf_counter() - started) * 1000, 3
                        ),
                    }
                )
            )
    return _runtime
