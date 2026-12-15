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
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise ClientInputError("image_png_b64 must contain strict base64, without a data URL") from None
    return raw


def decode_png(raw, expected_size=(640, 640)):
    if (len(raw) < 33 or raw[:8] != b"\x89PNG\r\n\x1a\n"
            or raw[8:16] != b"\x00\x00\x00\x0dIHDR"):
        raise ClientInputError("Input is not a valid PNG")
    width, height, bits, color, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", raw[16:29])
    if (height, width) != tuple(expected_size):
        raise ClientInputError(f"Expected a {expected_size[1]}x{expected_size[0]} image")
    if bits != 16 or color != 2 or compression != 0 or filtering != 0 or interlace not in (0, 1):
        raise ClientInputError("Expected RGB PNG with 16 bits per channel")
    try:
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        raise ClientInputError("Cannot decode PNG") from None
    if image is None or image.dtype != np.uint16 or image.shape != (height, width, 3):
        raise ClientInputError("Cannot decode RGB16 PNG")
    return image


def preprocess(image, config):
    p = config["projection"]
    if image.dtype != np.uint16 or image.shape != (p["height"], p["width"], 3):
        raise ClientInputError("PNG dimensions or type disagree with the model contract")
    # OpenCV returns the RGB PNG as BGR.  This model consumes only the blue
    # (upper depth) and green (lower depth) channels.  The red channel is not
    # an input feature and is deliberately ignored.
    upper, lower = image[..., 0], image[..., 1]
    masks = [upper != 0, lower != 0]
    for side, depth, mask in zip(("upper", "lower"), (upper, lower), masks):
        if not mask.any():
            raise ClientInputError(f"Empty {side} surface")
        if np.any(depth[mask] % p["level_stride"] != p["max_level"] % p["level_stride"]):
            raise ClientInputError(f"Invalid {side} depth quantization")
    # Preserve the exact float32 operation order of the training implementation.
    factor = p["mm_per_level"] / p["level_stride"]
    origin_z = p["origin_z_mm"]
    channels = [np.where(mask, ((p["max_level"] - depth.astype(np.float32)) * factor
                               - origin_z) / config["depth_scale_mm"], 0)
                for depth, mask in zip((upper, lower), masks)]
    return torch.from_numpy(np.stack(channels + masks).astype(np.float32))
