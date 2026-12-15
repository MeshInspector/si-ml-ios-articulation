import json
import logging
import os
import time

from ._defaults import ADAPTER_ID, MODEL_ID
from .runtime.image_io import decode_base64, decode_png, preprocess
from .runtime.model_loader import get_runtime
from .schemas import validate_request


logger = logging.getLogger(__name__)


def _elapsed_ms(started, finished):
    return round((finished - started) * 1000, 3)


def predict_request(payload, request_id="local", first_invocation=False):
    started = time.perf_counter()
    validate_request(payload)

    decode_started = time.perf_counter()
    image = decode_png(decode_base64(payload["image_png_b64"]))
    decode_finished = time.perf_counter()

    runtime = get_runtime()

    preprocess_started = time.perf_counter()
    batch = preprocess(image, runtime.config, runtime.xy)
    preprocess_finished = time.perf_counter()

    inference_started = time.perf_counter()
    prediction = runtime.predict(batch)
    inference_finished = time.perf_counter()
    if prediction["diagnostics"]["degenerate_rotation"]:
        logger.warning(
            json.dumps({"event": "degenerate_rotation", "request_id": request_id})
        )
    response = {
        "schema_version": 1,
        "request": {key: value for key, value in payload.items() if key != "image_png_b64"},
        "model": {"id": MODEL_ID, "adapter": ADAPTER_ID},
        "prediction": prediction,
    }
    logger.info(
        json.dumps(
            {
                "event": "request_done",
                "request_id": request_id,
                "model_id": MODEL_ID,
                "first_invocation": first_invocation,
                "decode_ms": _elapsed_ms(decode_started, decode_finished),
                "preprocess_ms": _elapsed_ms(
                    preprocess_started, preprocess_finished
                ),
                "inference_ms": _elapsed_ms(inference_started, inference_finished),
                "duration_ms": _elapsed_ms(started, time.perf_counter()),
                "degenerate_rotation": prediction["diagnostics"][
                    "degenerate_rotation"
                ],
            }
        )
    )
    return response


if os.environ.get("ML_ARTICULATION_SKIP_PRELOAD") != "1":
    get_runtime()
