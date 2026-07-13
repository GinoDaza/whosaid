# whosaid

A lightweight Python library for speaker-attributed transcription using enrolled voice profiles.

It combines `faster-whisper` for transcription and `sherpa-onnx` for segmentation and voice embeddings, performing entirely on CPU without heavy PyTorch dependencies.

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from whosaid import VoiceEngine

# Initialize the engine (models download automatically on first use)
engine = VoiceEngine(whisper_model="small")

# Enroll speaker profiles
engine.enroll_profile("Alice", "alice_sample.wav")
engine.enroll_profile("Bob", "bob_sample.wav")

# Transcribe a conversation
result = engine.transcribe_file("conversation.wav", log=print)

# Print the final transcript
print(result["text"])
```
