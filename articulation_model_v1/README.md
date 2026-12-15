# IOS Jaw Articulation

Independent AWS Lambda container for rigid jaw articulation from 640 x 640
occlusal depth images. The model runs on CPU, is loaded once when the Lambda
execution environment starts, and is reused by warm requests.

## Model

```text
model id:          articulation_model_v1
adapter:           articulation_model_v1_aws
backbone:          ResNet34
rotation:          quaternion (wxyz)
input channels:    upper depth, lower depth, upper mask, lower mask
device:            cpu
precision:         fp32
training size:     640 x 640
```

The backbone is a ResNet34 initialized from ImageNet weights during training
and then trained end to end for articulation. Its first convolution was
adapted from three RGB inputs to four geometric input channels. The deployed
runtime constructs the same architecture without downloading ImageNet weights
and strictly loads the trained state dict from the exported checkpoint.

```text
4 x 640 x 640 input tensor
  -> ResNet34 backbone
  -> 512 x 20 x 20 feature map
  -> adaptive average pooling to 4 x 4
  -> flatten: 8192 values
  -> Linear(8192, 512) + ReLU + Dropout(0.1)
  -> shared 512-dimensional feature
       |-> rotation head:    512 -> 256 -> 4
       `-> translation head: 512 -> 256 -> 3
```

The four inputs are normalized upper/lower depth and two independently derived
surface-presence masks. The rotation output is normalized to a unit quaternion
in `wxyz` order. The three translation outputs are multiplied by the saved
10 mm scale. The network contains approximately 25.7 million parameters.

Dropout is active only during training and is disabled by `eval()` for
inference. FDI embeddings, gap, XY channels, alternative backbones, and 6D
rotation are not part of this release.

The exported checkpoint is stored at:

```text
model_assets/checkpoints/checkpoint.pt
```

Its expected SHA-256 is:

```text
e7d05ee5924beda3636861be73c04c6a16c849e1fdaf6f7a2caa015eb71ef7a9
```

At cold start, the runtime verifies:

1. The checkpoint is not a Git LFS pointer.
2. Checkpoint and inference-configuration SHA-256 values match `model_info.json`.
3. The configuration describes the supported architecture, model inputs, and
   depth conversion.
4. All state-dict keys and tensor shapes match the fixed model.

The checkpoint contains only inference tensors and is loaded with
`weights_only=True`. Release asset hashes are recorded in `model_assets/model_info.json`. Configuration hashes cover exact
file bytes; `.gitattributes` disables line-ending conversion for that JSON.

## Expected Image

```text
width:             640 px
height:            640 px
format:            RGB PNG, 16 bits per channel
background depth:  0 (no surface)
```

Other sizes are rejected before inference. There is no resizing, cropping,
padding, ImageNet normalization, or automatic physical-scale detection.
8-bit, grayscale, palette, and RGBA PNGs are not supported.

The generator's channel contract is:

| Logical PNG channel | Content | OpenCV index |
|---|---|---:|
| B | Upper-jaw depth | 0 |
| G | Lower-jaw depth | 1 |
| R | Ignored by this model version | 2 |

The red channel is neither validated nor passed to the CNN. The two CNN masks
are derived directly from the depth channels (`B != 0` and `G != 0`); they are
not tooth-number embeddings. Both depth channels must contain a nonempty
surface, and their nonzero values must satisfy the stored quantization.

### Physical Projection

The depth conversion used by inference is stored in
`model_assets/config/inference_config.json`:

```text
max_level:         65535
level_stride:      32
mm_per_level:      0.014655593782663345
origin_z_mm:       15.0
depth_scale_mm:    15.0
```

The training images were rendered at `0.12999999523162842 mm/pixel`, with the
canvas centre at `(320, 320)` pixels. These XY values are documented generator
requirements rather than runtime calculations because this model has no XY
input channels. Input images must follow the same rendering convention and
physical scales as training. Pixel values alone cannot establish whether that
contract was actually used. A PNG with a different depth or XY scale may pass
all format checks and still produce an incorrect transform.

## Request

The only required field is:

```json
{
  "image_png_b64": "<base64-encoded PNG bytes>"
}
```

One image is accepted per request. Base64 must be strict, without a
`data:image/...` prefix. Paths, URLs, S3 references, and the alias `image_png`
are not supported.

Additional fields are opaque to the model and copied into `response.request`:

```json
{
  "image_png_b64": "<base64-encoded PNG bytes>",
  "case_id": "example-case",
  "metadata": {
    "source": "local-test"
  },
  "future_field": "preserved"
}
```


The handler accepts a direct JSON object, an object or JSON/UTF-8 text in
`body`, or a base64-encoded body with `isBase64Encoded: true`. The result is a
plain Lambda object, not an API Gateway proxy response.

Client contract errors return `ClientInputError`. Internal failures return a
generic `ServerError` without exposing paths or checkpoint details:

```json
{
  "error": {
    "type": "ClientInputError",
    "message": "Expected a 640x640 image"
  }
}
```

Clients must respect their transport's complete request/response size limits,
including any additional metadata echoed in the response.

## Response

Successful response:

```json
{
  "schema_version": 1,
  "request": {
    "case_id": "example-case",
    "metadata": {
      "source": "local-test"
    },
    "future_field": "preserved"
  },
  "model": {
    "id": "articulation_model_v1",
    "adapter": "articulation_model_v1_aws"
  },
  "prediction": {
    "quaternion": {
      "w": 1.0,
      "x": 0.0,
      "y": 0.0,
      "z": 0.0
    },
    "translation": {
      "x": 0.0,
      "y": 0.0,
      "z": 0.0
    },
    "moving_jaw": "upper",
    "translation_unit": "mm",
    "diagnostics": {
      "degenerate_rotation": false
    }
  }
}
```

### Predicted Values And Contract Metadata

| Field | Source and meaning |
|---|---|
| `quaternion` | Neural-network output, normalized to unit length in `wxyz` order; sign canonicalized to `w >= 0`. |
| `translation` | Translation-head output multiplied by the saved scale of 10 mm. |
| `moving_jaw` | Fixed server value `upper`: the training targets describe movement of the upper jaw. |
| `translation_unit` | Fixed server value `mm`: the returned translation is expressed in millimetres. |
| `diagnostics.degenerate_rotation` | Computed from the raw rotation prediction before fallback. |

`moving_jaw` and `translation_unit` are inserted by `Runtime.predict()` in
`runtime/model_loader.py`. They do not need to arrive in the request, are not
inferred from the image, and are not read from client metadata. The response
schema fixes them to `upper` and `mm`.

### Rotation Fallback Diagnostic

`diagnostics.degenerate_rotation` means:

- `false`: no emergency rotation replacement was needed. This is **not a
  confidence score or a guarantee of accuracy**.
- `true`: the raw quaternion was finite but had a norm below `1e-8`. The
  runtime replaced it with identity `[1, 0, 0, 0]`. **Predicted translation is
  retained, not reset to zero.** Clients should flag the result for review
  rather than interpret it as a reliable prediction of no rotation.

The flag is computed before fallback. A normal identity prediction does not
set it. NaN/Inf outputs produce a server error rather than a successful fallback.
No pixel-count statistics, percentile warnings, or confidence estimates are
included in the response.

## Processing

The request remains in memory:

```text
base64 JSON field
-> validated PNG bytes
-> OpenCV uint16 BGR image
-> depth validation
-> depth normalization and surface masks
-> CPU FP32 ResNet34
-> quaternion normalization and translation scaling
-> JSON transform and diagnostic
```

No temporary input/output directory is created for requests.

Preprocessing is fixed by the model assets: B/G values are converted to
millimetres using the stored projection, shifted by `origin_z`, divided by the
15 mm depth scale, and set to zero where the corresponding raw depth is zero.
The two surface masks (`raw != 0`) distinguish background from a valid
normalized depth of zero. There is no per-image min/max or ImageNet
normalization, and XY coordinates are not model inputs.

## Logging

Logs are structured JSON records. Main events:

```text
model_loaded
request_start
request_done
degenerate_rotation
client_input_error
server_error
```

`model_loaded` records CPU/FP32 mode and initialization duration.
`request_done` includes request ID and total service duration:

```json
{
  "event": "request_done",
  "request_id": "...",
  "duration_ms": 314.0
}
```

`degenerate_rotation` is also logged when fallback occurs. Images, base64,
arbitrary client metadata, and pixel-count statistics are not logged.

## Build And Run Locally

Run commands from the common workspace root that contains the
`ml-ios-articulation` directory. The commands use
the same layout throughout this section. The image uses Python 3.12 on the AWS
Lambda `linux/amd64` base. `requirements.txt` pins runtime dependencies, while
`requirements-torch.txt` selects the pinned CPU Torch and torchvision wheels.
The full transitive dependency tree is not locked. The Docker build checks
dependency consistency and versions, verifies assets, and loads the model on
CPU.

After cloning an LFS-backed repository, run `git lfs pull` before building.

```powershell
docker build --platform linux/amd64 `
  -t articulation-model-v1:local `
  ml-ios-articulation/articulation_model_v1

docker run --rm --name articulation-model-v1 `
  -p 9000:8080 `
  articulation-model-v1:local
```

Invoke the Runtime Interface Emulator from another terminal:

```powershell
curl.exe -X POST `
  "http://localhost:9000/2015-03-31/functions/function/invocations" `
  -H "Content-Type: application/json" `
  --data-binary "@D:\path\to\request.json" `
  -o "D:\path\to\response.json"
```

```powershell
curl.exe -X POST `
  "http://localhost:9000/2015-03-31/functions/function/invocations" `
  -H "Content-Type: application/json" `
  --data-binary "@ml-ios-articulation\tests\request.json" `
  -o "ml-ios-articulation\tests\response.json"


```
The initial container invocation includes initialization; later requests reuse
the loaded model. Docker copies runtime and model assets, not tests, private
PNGs, or training runs.

## Directory Layout

```text
articulation_model_v1/
  __init__.py
  _defaults.py
  lambda_handler.py
  schemas.py
  service.py
  runtime/
    image_io.py
    model.py
    model_loader.py
  model_assets/
    checkpoints/checkpoint.pt
    config/inference_config.json
    model_info.json
  Dockerfile
  requirements.txt
  requirements-torch.txt
  README.md
```
