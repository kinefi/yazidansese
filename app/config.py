import os

import torch

from app.constants import MAX_FILE_SIZE_MB

MODEL_ID = "facebook/mms-tts-tur"
# Shared cache directory for models
CACHE_DIR = "cache/models"

# One sub-directory of MP3 files per synthesis job
CACHE_JOBS_DIR = "cache/jobs"
MAX_CACHE_SIZE_MB = 1000  # Maximum size of the audio cache in MB

os.makedirs(CACHE_DIR, exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN", "")  # Set in HF Space secrets.
os.makedirs(CACHE_JOBS_DIR, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

__all__ = [
    "CACHE_JOBS_DIR",
    "CACHE_DIR",
    "DEVICE",
    "HF_TOKEN",
    "MAX_CACHE_SIZE_MB",
    "MAX_FILE_SIZE_MB",
    "MODEL_ID",
]

