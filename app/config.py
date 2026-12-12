from pathlib import Path
import torch
from PIL import Image

# Allow 143MP (10200x14039) scanner images without Pillow warnings
Image.MAX_IMAGE_PIXELS = None

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "weights"
STATIC_DIR = BASE_DIR / "static"
OUTPUTS_DIR = STATIC_DIR / "outputs"
UPLOADS_DIR = OUTPUTS_DIR / "uploads"
CROPS_DIR = OUTPUTS_DIR / "crops"
EXPORTS_DIR = OUTPUTS_DIR / "exports"
INBOX_DIR = BASE_DIR / "scanner_inbox"
DATA_DIR = BASE_DIR / "data"

for d in (WEIGHTS_DIR, UPLOADS_DIR, CROPS_DIR, EXPORTS_DIR, INBOX_DIR, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

INFERENCE_MODE = "per_grain"  # "per_grain" or "whole_image"
INPUT_SIZE = 224
BATCH_SIZE = 32
DEFAULT_DPI = 600.0

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PURE_THRESHOLD = 95.0
LOW_CONFIDENCE_THRESHOLD = 0.70

# Calibrated for 10200x14039 scans (auto-scales for smaller images in cv_pipeline)
MIN_GRAIN_AREA_RATIO = 0.00002   # ~2,860 px on 143MP scan
MAX_GRAIN_AREA_RATIO = 0.0015    # ~215,000 px on 143MP scan
CROP_PADDING = 12