"""
Configuration file for the Mel Spectrogram Transfer Learning Pipeline.
All hyperparameters and paths are centralized here.
"""
import os
import torch

# ─────────────────────────── Paths ───────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")
MEL_SPEC_DIR = os.path.join(BASE_DIR, "mel_spectrograms")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_SAVE_DIR = os.path.join(OUTPUT_DIR, "saved_models")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

# ─────────────────────────── Classes ───────────────────────────
CLASS_NAMES = ["F", "FC", "M", "MC"]
NUM_CLASSES = len(CLASS_NAMES)

# ─────────────────────────── Audio Processing ───────────────────────────
SAMPLE_RATE = 16000          # Resample all audio to this rate
N_FFT = 2048                 # FFT window size
HOP_LENGTH = 512             # Hop length for STFT
N_MELS = 128                 # Number of Mel filter banks
FMAX = 8000                  # Max frequency for Mel filter bank

# ─────────────────────────── Image Settings ───────────────────────────
IMG_SIZE = 224               # Input size for pretrained models (224x224)
DURATION_SEC = 3.0           # Pad/truncate audio to this duration

# ─────────────────────────── Training ───────────────────────────
BATCH_SIZE = 32
NUM_EPOCHS = 25
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 7                 # Early stopping patience
NUM_WORKERS = 0              # DataLoader workers (0 for Windows compatibility)
PIN_MEMORY = True

# ─────────────────────────── Data Split ───────────────────────────
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ─────────────────────────── Device ───────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────── Random Seed ───────────────────────────
SEED = 42

# ─────────────────────────── Model Names ───────────────────────────
MODEL_NAMES = ["ResNet50", "EfficientNet_B0", "MobileNetV2"]

# Create directories
for d in [MEL_SPEC_DIR, OUTPUT_DIR, MODEL_SAVE_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)
for cls in CLASS_NAMES:
    os.makedirs(os.path.join(MEL_SPEC_DIR, cls), exist_ok=True)
