"""Model management and downloading utilities for whosaid."""

import tarfile
import urllib.request
from pathlib import Path

_SHERPA_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

def download_sherpa_models(models_dir: Path, segmentation_model: Path, embedding_model: Path):
    """Fetch the sherpa-onnx speaker models (~110MB) into the models dir if missing."""
    models_dir.mkdir(parents=True, exist_ok=True)
    if not segmentation_model.is_file():
        tar = models_dir / "seg.tar.bz2"
        try:
            urllib.request.urlretrieve(
                f"{_SHERPA_RELEASES}/speaker-segmentation-models/"
                "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
                str(tar),
            )
            with tarfile.open(tar) as f:
                f.extractall(models_dir)
        except Exception as e:
            if tar.exists():
                tar.unlink()
            raise RuntimeError(f"Failed to download segmentation model: {e}")
        if tar.exists():
            tar.unlink()
            
    if not embedding_model.is_file():
        try:
            urllib.request.urlretrieve(
                f"{_SHERPA_RELEASES}/speaker-recongition-models/nemo_en_titanet_large.onnx",
                str(embedding_model),
            )
        except Exception as e:
            if embedding_model.exists():
                embedding_model.unlink()
            raise RuntimeError(f"Failed to download embedding model: {e}")
