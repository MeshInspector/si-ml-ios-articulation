# IOS Jaw Articulation V2

Independent AWS Lambda container for rigid jaw articulation from 640 x 640 occlusal depth images. The model runs on CPU, is loaded once when the Lambda execution environment starts, and is reused by warm requests.

## Model

```text
model id:          articulation_model_v2
adapter:           articulation_model_v2_aws
architecture:      dual-jaw convolutional interaction network
backbone:          shared ResNet34
rotation:          quaternion (wxyz)
translation:       millimetres
device:            CPU
precision:         FP32
input size:        640 x 640
parameters:        26,046,151
```

Each jaw has an independent two-channel stem receiving its normalized depth and
surface-presence mask. Both branches then use the same ResNet34 residual trunk.
The model fuses upper/lower features convolutionally at stride 16 and stride 32.
Physical XY positional features are added after the two feature projections.

```text
upper [depth, mask] -> independent stem --\
                                            shared ResNet34
lower [depth, mask] -> independent stem --/

stride 16: layer3 256x40x40 -> proj16 256->256
stride 32: layer4 512x20x20 -> proj32 512->256

XY -> Linear(2,64) -> GELU -> Linear(64,256)
   -> added to both jaws at both spatial scales

upper/lower stride-16 -> convolution fusion -> 256x40x40
upper/lower stride-32 -> convolution fusion -> 256x20x20
coarse upsample + fine -> convolution fusion -> 256x40x40
masked spatial pooling in sixteen 10x10 regions -> 4096
+ upper/lower 4x4 occupancy fractions -> 4128
-> Linear(4128,512) -> ReLU -> Dropout(0.1)
   |-> rotation head:    512 -> 256 -> 4
   `-> translation head: 512 -> 256 -> 3
```

## Expected Image

```text
width:             640 px
height:            640 px
format:            RGB PNG, 16 bits per channel
background depth:  0
```

OpenCV decodes the PNG in BGR order:

| PNG channel | Meaning | OpenCV index |
|---|---|---:|
| B | Upper-jaw depth | 0 |
| G | Lower-jaw depth | 1 |
| R | Ignored by this release | 2 |

Both nonzero depth channels must obey the quantization saved in the model
assets. The runtime derives independent upper/lower masks using `raw != 0`.
Each mask is passed both as a float CNN channel and as a separate bool tensor
for valid-region masking, masked pooling and occupancy calculation.

There is no resize, crop, padding, per-image normalization, or ImageNet input
normalization.

## Physical Projection

The fixed projection is stored in
`model_assets/config/inference_config.json`:

```text
mm_per_pixel:      0.12999999523162842
origin_x_mm:       41.599998474121094
origin_y_mm:       41.599998474121094
origin_z_mm:       15.0
mm_per_level:      0.014655593782663345
level_stride:      32
max_level:         65535
depth_scale_mm:    15.0
xy_scale_mm:       41.6
```

XY coordinates use pixel centres:

```python
x = ((column + 0.5) * mm_per_pixel - origin_x) / xy_scale_mm
y = ((640 - row - 0.5) * mm_per_pixel - origin_y) / xy_scale_mm
```

The XY tensor is built once at cold start and reused. Projection values sent by
a client are opaque metadata: they are copied into `response.request`, but are
not validated or used. The generator must therefore produce the same physical
projection as training. A PNG alone cannot prove its physical scale.

## Request And Response

The only required field is:

```json
{
  "image_png_b64": "<base64-encoded PNG bytes>"
}
```

Base64 must be strict and must not contain a data URL prefix. Paths, URLs, S3
references and `image_png` are not supported. Additional fields are returned
unchanged under `request` and do not affect inference.

Successful response:

```json
{
  "schema_version": 1,
  "request": {},
  "model": {
    "id": "articulation_model_v2",
    "adapter": "articulation_model_v2_aws"
  },
  "prediction": {
    "quaternion": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
    "translation": {"x": 0.0, "y": 0.0, "z": 0.0},
    "moving_jaw": "upper",
    "translation_unit": "mm",
    "diagnostics": {"degenerate_rotation": false}
  }
}
```

`diagnostics.degenerate_rotation=true` means a finite raw quaternion with norm
below `1e-8` was replaced by identity rotation. Translation is retained. It is
an emergency diagnostic, not a confidence score. NaN or infinity produces a
generic server error instead of a successful response.

Client input errors use:

```json
{
  "error": {
    "type": "ClientInputError",
    "message": "Expected a 640x640 image"
  }
}
```

Internal errors do not expose tracebacks, paths, images or client metadata.

## Assets

At cold start the runtime verifies:

1. The checkpoint is not a Git LFS pointer.
2. Checkpoint and configuration SHA-256 values match `model_info.json`.
3. The configuration describes the one supported architecture and projection.
4. All checkpoint keys and shapes load with `strict=True`.

The checkpoint contains inference tensors only and is loaded with
`weights_only=True`.

## Build And Run Locally

Run from the common workspace root containing `ml-ios-articulation`:

`requirements.txt` pins runtime dependencies, while
`requirements-torch.txt` selects the pinned CPU Torch and torchvision wheels.
The full transitive dependency tree is not locked. During the build, Docker
runs dependency and version checks, verifies asset hashes, and strictly loads
the model on CPU.

```powershell
docker build --platform linux/amd64 `
  -t articulation-model-v2:local `
  ml-ios-articulation/articulation_model_v2

docker run --rm --name articulation-model-v2 `
  -p 9000:8080 `
  articulation-model-v2:local
```

Invoke from another terminal:

```powershell
curl.exe -X POST `
  "http://localhost:9000/2015-03-31/functions/function/invocations" `
  -H "Content-Type: application/json" `
  --data-binary "@ml-ios-articulation\tests\request.json" `
  -o "ml-ios-articulation\tests\response_v2.json"
```

The first request includes cold-start initialization. Warm requests reuse the
same model and precomputed XY tensor.

## Directory Layout

```text
articulation_model_v2/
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
