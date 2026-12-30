"""Synthesizes text chunks and streams the audio straight into an MP3 file."""

import os
import subprocess
import tempfile
from collections.abc import Iterator

import numpy as np
import torch
from pydub import AudioSegment

from app.logger import logger


def synthesize_to_mp3(
    chunks: list[str],
    engine,
    voice: str,
    seed: int,
    output_path: str,
    max_seconds: float | None = None,
) -> Iterator[int]:
    """
    Writes the chunks to output_path as MP3, yielding the number of chunks done.

    With max_seconds, stops after the first chunk that reaches that length.

    Audio is never held in memory as a whole. The file appears at output_path only
    when it is complete, so an interrupted run leaves no half-written MP3 behind.
    """
    sample_rate = engine.sample_rate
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
        written = samples = 0
        for done, chunk in enumerate(chunks, start=1):
            audio = engine.speak(chunk, voice) if any(c.isalpha() for c in chunk) else None
            if audio is not None and len(audio):
                audio = np.clip(audio, -1.0, 1.0)
                encoder.stdin.write((audio * 32767).astype(np.int16).tobytes())
                encoder.stdin.write(pause)
                written += 1
                samples += len(audio) + len(pause) // 2
            yield done
            if max_seconds and samples >= max_seconds * sample_rate:
                break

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
