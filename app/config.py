import os

import torch

from app.constants import MAX_CHARS, MAX_FILE_SIZE_MB

MODEL_ID = "facebook/mms-tts-tur"
# Shared cache directory for models
CACHE_DIR = "cache/models"

# Directory for caching synthesized audio files
CACHE_AUDIO_DIR = "cache/audio"
MAX_CACHE_SIZE_MB = 500  # Maximum size of the audio cache in MB

os.makedirs(CACHE_DIR, exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN", "")  # Set in HF Space secrets.
os.makedirs(CACHE_AUDIO_DIR, exist_ok=True)  # Ensure audio cache directory exists
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

__all__ = [
    "CACHE_AUDIO_DIR",
    "CACHE_DIR",
    "DEVICE",
    "HF_TOKEN",
    "MAX_CACHE_SIZE_MB",
    "MAX_CHARS",
    "MAX_FILE_SIZE_MB",
    "MODEL_ID",
]

