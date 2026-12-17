from pathlib import Path

IMAGE_SIZE = 64
# У попередній версії ділення на 30 з обрізанням до 1 втрачало частину
# високих значень. У цій версії використовуємо ділення на 60.
INPUT_SCALE = 60.0

RANDOM_SEED = 42
TEST_SIZE = 0.20
BATCH_SIZE = 16
EPOCHS = 80
LEARNING_RATE = 0.0003

DROPOUT = 0.35
L2_REG = 0.0005
EARLY_STOPPING_PATIENCE = 12
REDUCE_LR_PATIENCE = 5

# Поріг можна змінювати під час predict.py:
DEFAULT_THRESHOLD = 0.50

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
ZIP_PATH = DATA_DIR / "R0_S64_only.zip"
LABELS_PATH = DATA_DIR / "image_labels.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "classifier_v3.keras"

CLASS_TO_ID = {"Single": 0, "United": 1}
ID_TO_CLASS = {0: "Single", 1: "United"}
