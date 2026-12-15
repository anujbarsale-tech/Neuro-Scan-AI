"""
config.py - ONE place for all the settings of NeuroScan AI.

If you need to change something (image size, class names, where the model file
lives), change it here. Other files import these values.

IMPORTANT: IMAGE_SIZE, NORMALIZE_MEAN/STD and CLASS_NAMES must be EXACTLY the
same as what you used when you trained the model, otherwise predictions will be wrong.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------- Upload rules (used by utils/validation.py and the web page) ----------
MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG"}     # checked on the real file content, not just the name
MIN_IMAGE_SIDE = 64                       # pixels
MAX_IMAGE_SIDE = 8000                     # pixels (protects the server from huge images)

# ---------- Preprocessing (must match training!) ----------
IMAGE_SIZE = 224                          # model input is IMAGE_SIZE x IMAGE_SIZE
NORMALIZE_MEAN = (0.485, 0.456, 0.406)    # ImageNet statistics (common default)
NORMALIZE_STD = (0.229, 0.224, 0.225)
COLORFULNESS_WARN = 0.20                  # mean saturation above this -> "may not be an MRI" warning

# ---------- Model ----------
# Where the trained weights file must be placed (see README, "Connecting your model").
MODEL_WEIGHTS_PATH = BASE_DIR / "model" / "weights" / "neuroscan_model.pth"

# Real evaluation results written by training/train.py (shown on the About page if present).
METRICS_PATH = BASE_DIR / "model" / "weights" / "metrics.json"

# Order matters: index 0 and index 1 of the model output.
# With torchvision's ImageFolder, folders are sorted alphabetically, so
# "no_tumor" -> 0 and "tumor" -> 1.
CLASS_NAMES = ["Tumor Absent", "Tumor Present"]
TUMOR_CLASS_INDEX = 1

# ---------- Grad-CAM ----------
# Name of the layer Grad-CAM should "look at". It should be the LAST layer that
# still has spatial (height x width) feature maps, e.g. your fusion block output.
# Find names with:  for n, _ in model.named_modules(): print(n)
GRADCAM_TARGET_LAYER = "fusion"
GRADCAM_HOT_THRESHOLD = 0.6               # heatmap values above this count as "high attention"

# ---------- Sample gallery ("Samples" page) ----------
# Put real MRI images from YOUR dataset in these folders (see README, "Adding sample images").
SAMPLES_DIR = BASE_DIR / "static" / "img" / "samples"
SAMPLE_CLASSES = {"tumor": "Tumor", "no_tumor": "No tumor"}   # folder name -> label shown on the site
MAX_SAMPLES_PER_CLASS = 40
