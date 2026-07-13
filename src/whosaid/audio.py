"""Audio processing utilities for whosaid."""

from pathlib import Path
from typing import Union

import av
import numpy as np

SAMPLE_RATE = 16000

def decode_audio(path: Union[str, Path]) -> np.ndarray:
    """Decode any container/codec (webm/opus, wav, ...) to 16 kHz mono float32."""
    container = av.open(str(path))
    resampler = av.audio.resampler.AudioResampler(
        format="s16", layout="mono", rate=SAMPLE_RATE
    )
    chunks = []
    for frame in container.decode(audio=0):
        for out in resampler.resample(frame):
            chunks.append(out.to_ndarray())
    for out in resampler.resample(None):  # flush
        chunks.append(out.to_ndarray())
    container.close()
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    pcm = np.concatenate(chunks, axis=1).ravel()
    return pcm.astype(np.float32) / 32768.0

def _voiced(audio: np.ndarray, frame: int = 1600, threshold: float = 0.01) -> np.ndarray:
    """Drop near-silent 100ms frames (simple energy VAD)."""
    frames = audio[: len(audio) // frame * frame].reshape(-1, frame)
    rms = np.sqrt((frames**2).mean(axis=1))
    return frames[rms >= threshold].ravel()
