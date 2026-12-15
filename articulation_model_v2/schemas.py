from jsonschema import Draft202012Validator


class ClientInputError(ValueError):
    """Safe, static client-facing error; never include supplied data."""


REQUEST_SCHEMA = {
    "type": "object",
    "required": ["image_png_b64"],
    "properties": {
        "image_png_b64": {"type": "string", "minLength": 1},
    },
    "additionalProperties": True,
}


def _vector(keys):
    return {
        "type": "object",
        "required": list(keys),
        "properties": {key: {"type": "number"} for key in keys},
        "additionalProperties": False,
    }


RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "request", "model", "prediction"],
    "properties": {
        "schema_version": {"const": 1},
        "request": {"type": "object"},
        "model": {
            "type": "object",
            "required": ["id", "adapter"],
            "properties": {
                "id": {"const": "articulation_model_v2"},
                "adapter": {"const": "articulation_model_v2_aws"},
            },
            "additionalProperties": False,
        },
        "prediction": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "quaternion",
                "translation",
                "moving_jaw",
                "translation_unit",
                "diagnostics",
            ],
            "properties": {
                "quaternion": _vector("wxyz"),
                "translation": _vector("xyz"),
                "moving_jaw": {"const": "upper"},
                "translation_unit": {"const": "mm"},
                "diagnostics": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["degenerate_rotation"],
                    "properties": {"degenerate_rotation": {"type": "boolean"}},
                },
            },
        },
    },
}


def validate_request(payload):
    if not isinstance(payload, dict):
        raise ClientInputError("Request must be a JSON object")
    if "image_png_b64" not in payload:
        raise ClientInputError(
            "Required field: image_png_b64 (image_png is not an alias)"
        )
    if not Draft202012Validator(REQUEST_SCHEMA).is_valid(payload):
        raise ClientInputError("image_png_b64 must be a nonempty base64 string")

