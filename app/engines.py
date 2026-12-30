"""The TTS engines the app offers. All run locally and are free to use.

Each engine imports its library only when first used, so a missing or broken
one does not stop the others.
"""

from functools import lru_cache

import numpy as np

from app.config import DEVICE, MODEL_ID


def turkish_lower(text: str) -> str:
    """Lowercases with Turkish rules: str.lower() turns "I" into "i" instead of "ı"."""
    return text.replace("I", "ı").replace("İ", "i").lower()


class MmsEngine:
    label = "MMS (Meta) — küçük ve hızlı, ticari kullanım yasak (CC-BY-NC)"
    voices = {"varsayılan": "default"}

    def __init__(self):
        from app.model_service import load_model

        self.model, self.tokenizer = load_model(MODEL_ID)
        self.sample_rate = self.model.config.sampling_rate

    def speak(self, text: str, voice: str) -> np.ndarray | None:
        import torch

        inputs = self.tokenizer(turkish_lower(text), return_tensors="pt")
        # The tokenizer drops unknown characters; an empty input would crash the model.
        if inputs["input_ids"].shape[-1] == 0:
            return None
        with torch.no_grad():
            return self.model(**inputs.to(DEVICE)).waveform.squeeze().cpu().numpy()


class PocketEngine:
    label = "Pocket TTS — altı ses (CC-BY 4.0)"
    voices = {
        **{f"Kadın {n}": f"female_{n}" for n in (1, 2, 3)},
        **{f"Erkek {n}": f"male_{n}" for n in (1, 2, 3)},
    }

    def __init__(self):
        from pocket_tts_turkish import TurkishTTS

        self.tts = TurkishTTS.from_pretrained()
        self.sample_rate = self.tts.sample_rate

    def speak(self, text: str, voice: str) -> np.ndarray | None:
        return self.tts.generate(text, voice=voice)


ENGINES = {"mms": MmsEngine, "pocket": PocketEngine}
DEFAULT_ENGINE = "mms"


@lru_cache(maxsize=len(ENGINES))
def load_engine(name: str):
    return ENGINES[name]()
