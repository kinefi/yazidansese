"""Synthesizes text chunks and streams the audio straight into an MP3 file."""

import os
import subprocess
import tempfile
from collections.abc import Iterator

import numpy as np
import torch
from pydub import AudioSegment
from transformers import AutoTokenizer, VitsModel

from app.logger import logger

from .config import DEVICE


def synthesize_to_mp3(
    chunks: list[str],
    model: VitsModel,
    tokenizer: AutoTokenizer,
    seed: int,
    output_path: str,
) -> Iterator[int]:
    """
    Writes the chunks to output_path as MP3, yielding the number of chunks done.

    Audio is never held in memory as a whole. The file appears at output_path only
    when it is complete, so an interrupted run leaves no half-written MP3 behind.
    """
    sample_rate = model.config.sampling_rate
    pause = np.zeros(int(sample_rate * 0.2), dtype=np.int16).tobytes()
    handle, part_path = tempfile.mkstemp(suffix=".part", dir=os.path.dirname(output_path) or ".")
    os.close(handle)
    command = [
        AudioSegment.converter, "-y", "-loglevel", "error",
        "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
        "-f", "mp3", part_path,
    ]  # fmt: skip
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    torch.manual_seed(seed)

    try:
        written = 0
        for done, chunk in enumerate(chunks, start=1):
            # The tokenizer drops unknown characters; punctuation-only chunks would crash the model.
            inputs = tokenizer(chunk, return_tensors="pt")
            if any(character.isalpha() for character in chunk) and inputs["input_ids"].shape[-1] > 0:
                with torch.no_grad():
                    output = model(**inputs.to(DEVICE))
                audio = np.clip(output.waveform.squeeze().cpu().numpy(), -1.0, 1.0)
                encoder.stdin.write((audio * 32767).astype(np.int16).tobytes())
                encoder.stdin.write(pause)
                written += 1
            yield done

        if not written:
            raise RuntimeError("Seslendirilecek metin bulunamadı.")
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("MP3 dosyası oluşturulamadı (ffmpeg hatası).")
        os.replace(part_path, output_path)
    except torch.cuda.OutOfMemoryError:
        logger.error("GPU Out of Memory during synthesis.")
        raise RuntimeError("GPU belleği doldu.") from None
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        if not encoder.stdin.closed:
            try:
                encoder.stdin.close()
            except OSError:
                pass
        if os.path.exists(part_path):
            os.remove(part_path)
