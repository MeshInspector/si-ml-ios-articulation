import base64
import binascii
import struct

import cv2
import numpy as np
import torch

from ..schemas import ClientInputError


def decode_base64(value):
    if not isinstance(value, str) or not value:
        raise ClientInputError("image_png_b64 must be a nonempty base64 string")
    try:
        return base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise ClientInputError(
            "image_png_b64 must contain strict base64, without a data URL"
        ) from None


def decode_png(raw, expected_size=(640, 640)):
    if (
        len(raw) < 33
        or raw[:8] != b"\x89PNG\r\n\x1a\n"
        or raw[8:16] != b"\x00\x00\x00\x0dIHDR"
    ):
        raise ClientInputError("Input is not a valid PNG")
    width, height, bits, color, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", raw[16:29]
    )
    if (height, width) != tuple(expected_size):
        raise ClientInputError(f"Expected a {expected_size[1]}x{expected_size[0]} image")
    if (
        bits != 16
        or color != 2
        or compression != 0
        or filtering != 0
        or interlace not in (0, 1)
    ):
        raise ClientInputError("Expected RGB PNG with 16 bits per channel")
    try:
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        raise ClientInputError("Cannot decode PNG") from None
    if image is None or image.dtype != np.uint16 or image.shape != (height, width, 3):
        raise ClientInputError("Cannot decode RGB16 PNG")
    return image


def build_xy(config):
    projection = config["projection"]
    height, width = projection["height"], projection["width"]
    x = (
        (np.arange(width, dtype=np.float32) + 0.5) * projection["mm_per_pixel"]
        - projection["origin_x_mm"]
    )
    y = (
        (height - np.arange(height, dtype=np.float32) - 0.5)
        * projection["mm_per_pixel"]
        - projection["origin_y_mm"]
    )
    xx, yy = np.meshgrid(x, y)
    xy = np.stack((xx, yy)).astype(np.float32) / config["xy_scale_mm"]
    return torch.from_numpy(xy)


def preprocess(image, config, xy=None):
    projection = config["projection"]
    expected = (projection["height"], projection["width"], 3)
    if image.dtype != np.uint16 or image.shape != expected:
        raise ClientInputError("PNG dimensions or type disagree with the model contract")

    # OpenCV returns BGR. Red is deliberately ignored by this model version.
    upper_raw, lower_raw = image[..., 0], image[..., 1]
    upper_mask = upper_raw != 0
    lower_mask = lower_raw != 0
    for side, depth, mask in (
        ("upper", upper_raw, upper_mask),
        ("lower", lower_raw, lower_mask),
    ):
        if not mask.any():
            raise ClientInputError(f"Empty {side} surface")
        if np.any(
            depth[mask] % projection["level_stride"]
            != projection["max_level"] % projection["level_stride"]
        ):
            raise ClientInputError(f"Invalid {side} depth quantization")

    factor = projection["mm_per_level"] / projection["level_stride"]
    origin_z = projection["origin_z_mm"]
    depth_scale = config["depth_scale_mm"]
    upper_depth = np.where(
        upper_mask,
        ((projection["max_level"] - upper_raw.astype(np.float32)) * factor - origin_z)
        / depth_scale,
        0,
    )
    lower_depth = np.where(
        lower_mask,
        ((projection["max_level"] - lower_raw.astype(np.float32)) * factor - origin_z)
        / depth_scale,
        0,
    )
    image_tensor = torch.from_numpy(
        np.stack((upper_depth, lower_depth, upper_mask, lower_mask)).astype(np.float32)
    )
    upper_mask_tensor = torch.from_numpy(upper_mask[None].copy())
    lower_mask_tensor = torch.from_numpy(lower_mask[None].copy())
    coordinates = build_xy(config) if xy is None else xy
    return {
        "image": image_tensor,
        "xy": coordinates,
        "upper_mask": upper_mask_tensor,
        "lower_mask": lower_mask_tensor,
    }
