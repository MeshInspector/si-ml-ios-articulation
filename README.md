# ML IOS Articulation Releases

This repository contains independent AWS Lambda container releases:

- `articulation_model_v1`
- `articulation_model_v2`

The release predicts a rigid transform for the upper jaw from paired occlusal
depth maps of intraoral scans. It contains its own inference code, checkpoint,
inference configuration, dependency files, tests, and Dockerfile.

V1 uses a ResNet34 backbone. It uses upper/lower depth and surface masks, with a
quaternion rotation head. It does not use FDI embeddings, gap, or XY channels.

V2 uses a dual-jaw ResNet34. It encodes the jaws separately, uses a
shared residual trunk, convolutional multi-scale interaction and physical XY
position encoding.

## Runtime Dependencies

The image uses:

- Python 3.12 on the AWS Lambda Amazon Linux 2023 base image;
- CPU PyTorch `2.8.0+cpu` and torchvision `0.23.0+cpu`;
- exact runtime dependencies in `requirements.txt`;
- CPU Torch dependencies in `requirements-torch.txt`.

Direct and compatibility-critical versions are pinned. The complete transitive
dependency tree is not locked, so rebuilding later can resolve newer compatible
transitive packages. The Docker build runs `pip check`, verifies package
versions and model assets, and fully loads the model on CPU.

Inference runs on CPU. The model is loaded once at cold start and
reused by warm requests. Model files are included in the image; inference does
not download weights or import the training project.

Do not add an unpinned `pip --upgrade`. Updating the base image or either
requirements file requires rebuilding and smoke-testing the release. The base
image tag itself is not a digest lock.

## Adding a new model variant

1. Create the directory at the repo root with its own code and `model_assets/`.
2. Add its `checkpoint.pt` to `.gitattributes` for Git LFS.
3. Add an entry to `models.yaml` with `variant`, `type`, `name`, `description`.
4. To make it the default, change `default_by_type`.
5. Mark the old variant `deprecated: true` and leave it deployed for rollback.

The variant name is the directory, the ECR repository, the Lambda function name
and the `model_id` clients pass — renaming one is a migration, not an edit, so
it is also what `_defaults.MODEL_ID` reports back in a response.

# License

The source code in this repository is licensed under the GNU General Public License v3.0 only (`GPL-3.0-only`). The full text is in [LICENSE](LICENSE).
