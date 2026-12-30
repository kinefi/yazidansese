"""The TTS engines the app offers. All are free; Edge TTS is online, the others run locally.

Each engine imports its library only when first used, so a missing or broken
one does not stop the others.
"""

import subprocess
from functools import lru_cache

import numpy as np
from pydub import AudioSegment
from tenacity import retry, stop_after_attempt, wait_exponential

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
    default_voice = "female_3"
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


class EdgeEngine:
    label = "Edge TTS (Microsoft, çevrim içi)"
    voices = {"Emel (kadın)": "tr-TR-EmelNeural", "Ahmet (erkek)": "tr-TR-AhmetNeural"}
    sample_rate = 24_000
    max_chars = 2000  # Fewer requests and fewer artificial breaks between chunks.
    default_speed = 10  # Percent faster than the voice's normal pace.
    # Shortens long silences while keeping commas and full stops distinguishable.
    PAUSE_FILTER = "silenceremove=stop_periods=-1:stop_duration=0.35:stop_threshold=-50dB:stop_silence=0.3"

    def __init__(self, speed: int = default_speed):
        self.speed = speed

    def speak(self, text: str, voice: str) -> np.ndarray | None:
        mp3 = self._download(text, voice)
        command = [
            AudioSegment.converter, "-loglevel", "error", "-i", "pipe:0",
            "-af", self.PAUSE_FILTER, "-f", "s16le", "-ar", str(self.sample_rate), "-ac", "1", "pipe:1",
        ]  # fmt: skip
        pcm = subprocess.run(command, input=mp3, capture_output=True, check=True).stdout
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, max=10), reraise=True)
    def _download(self, text: str, voice: str) -> bytes:
        import edge_tts

        stream = edge_tts.Communicate(text, voice, rate=f"{self.speed:+d}%").stream_sync()
        return b"".join(part["data"] for part in stream if part["type"] == "audio")


ENGINES = {"mms": MmsEngine, "edge": EdgeEngine, "pocket": PocketEngine}
DEFAULT_ENGINE = "mms"


@lru_cache(maxsize=len(ENGINES))
def load_engine(name: str):
    return ENGINES[name]()
