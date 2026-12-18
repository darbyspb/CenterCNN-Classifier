from pathlib import Path

IMAGE_SIZE = 64
INPUT_SCALE = 60.0
RANDOM_SEED = 42
TEST_SIZE = 0.20
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 0.0002
DROPOUT = 0.30
L2_REG = 0.0005
EARLY_STOPPING_PATIENCE = 15
REDUCE_LR_PATIENCE = 6

# Gaussian target map for each annotated center.
HEATMAP_SIGMA = 1.5
MAX_OBJECTS = 4

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
ZIP_PATH = DATA_DIR / "R0_S64_only.zip"
LABELS_PATH = DATA_DIR / "image_labels.csv"
CENTERS_PATH = DATA_DIR / "centers.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "multitask_v1.keras"

CLASS_TO_ID = {"Single": 0, "United": 1}
ID_TO_CLASS = {0: "Single", 1: "United"}
