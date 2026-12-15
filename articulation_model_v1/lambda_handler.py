import base64
import binascii
import json
import logging
import os
import uuid

from .schemas import ClientInputError

logging.getLogger().setLevel(getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO))

_record_factory = logging.getLogRecordFactory()


def _add_log_fields(*args, **kwargs):
    record = _record_factory(*args, **kwargs)
    record.__dict__["service.name"] = os.environ.get("SERVICE_NAME")
    record.environment = os.environ.get("ENVIRONMENT")
    return record


logging.setLogRecordFactory(_add_log_fields)

logger = logging.getLogger(__name__)

from .service import predict_request  # noqa: E402 -- configure logging before preload


def _case_id(event):
    return event.get("case_id") if isinstance(event, dict) else None


def parse_event(event):
    if not isinstance(event, dict):
        raise ClientInputError("Lambda event must be a JSON object")
    if "body" not in event:
        return event
    body = event["body"]
    if isinstance(body, dict):
        return body
    try:
        if not isinstance(body, (str, bytes, bytearray)):
            raise ValueError()
        if event.get("isBase64Encoded", False):
            body = base64.b64decode(body, validate=True)
        if isinstance(body, (bytes, bytearray)):
            body = body.decode("utf-8")
        result = json.loads(body)
        if not isinstance(result, dict):
            raise ValueError()
        return result
    except (ValueError, UnicodeError, binascii.Error):
        raise ClientInputError("event.body must decode to a JSON object") from None


def handler(event, context):
    request_id = str(getattr(context, "aws_request_id", None) or uuid.uuid4())
    logger.info(json.dumps({"event": "request_start", "request_id": request_id, "case_id": _case_id(event)}))
    try:
        return predict_request(parse_event(event), request_id=request_id)
    except ClientInputError as exc:
        logger.warning(json.dumps({"event": "client_input_error", "request_id": request_id,
                                    "message": str(exc)}))
        return {"error": {"type": "ClientInputError", "message": str(exc)}}
    except Exception:
        # Exception messages may contain request data: do not log arbitrary exceptions.
        logger.error(json.dumps({"event": "server_error", "request_id": request_id, "case_id": _case_id(event)}))
        return {"error": {"type": "ServerError", "message": "internal inference error"}}

