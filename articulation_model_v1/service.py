import json
import logging
import os
import time

from ._defaults import ADAPTER_ID, MODEL_ID
from .runtime.image_io import decode_base64, decode_png, preprocess
from .runtime.model_loader import get_runtime
from .schemas import validate_request

logger = logging.getLogger(__name__)


def predict_request(payload, request_id="local"):
    started = time.perf_counter()
    validate_request(payload)
    image = decode_png(decode_base64(payload["image_png_b64"]))
    runtime = get_runtime()
    tensor = preprocess(image, runtime.config)
    prediction = runtime.predict(tensor)
    if prediction["diagnostics"]["degenerate_rotation"]:
        logger.warning(json.dumps({"event": "degenerate_rotation", "request_id": request_id}))
    response = {"schema_version": 1,
                "request": {k: v for k, v in payload.items() if k != "image_png_b64"},
                "model": {"id": MODEL_ID, "adapter": ADAPTER_ID}, "prediction": prediction}
    logger.info(json.dumps({"event": "request_done", "request_id": request_id,
                            "duration_ms": (time.perf_counter() - started) * 1000}))
    return response


if os.environ.get("ML_ARTICULATION_SKIP_PRELOAD") != "1":
    get_runtime()

