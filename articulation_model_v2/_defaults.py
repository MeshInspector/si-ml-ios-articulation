from pathlib import Path


MODEL_ID = "articulation_model_v2"
ADAPTER_ID = "articulation_model_v2_aws"
ASSETS_ROOT = Path(__file__).parent / "model_assets"
CHANNEL_NAMES = ["upper_depth", "lower_depth", "upper_mask", "lower_mask"]

