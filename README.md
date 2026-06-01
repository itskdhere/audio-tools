# audio-tools

## Features

- [`check.py`](/check.py): Check System Status.
- [`stt.py`](/stt.py): Speech-to-Text Transcription using OpenAI Whisper.

## Requirements

- [Python](https://www.python.org/downloads)
- [UV](https://docs.astral.sh/uv/getting-started/installation)
- [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
- [FFmpeg](https://ffmpeg.org/download.html)

## Instructions

```bash
uv venv .venv
uv pip install -U openai-whisper
uv pip uninstall torch
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
```

```bash
mkdir input
mkdir output
```

```bash
python check.py
```

```bash
python stt.py
```

<br>
<p align="center">
  <a href="https://youtu.be/dQw4w9WgXcQ">🎛️</a>
</p>
