# Speech-to-Text Transcription using OpenAI Whisper

import os
import sys
import torch
import whisper

# Reconfigure stdout/stderr to support unicode characters in filenames
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

input_folder = "input"
output_folder = "output"
model_name = "turbo"  # Options: "tiny", "base", "small", "medium", "large", "turbo"

SUPPORTED_EXTENSIONS = (
    ".mp3",
    ".wav",
    ".m4a",
    ".flac",
    ".ogg",
    ".opus",
    ".mp4",
    ".mkv",
    ".webm",
)


def select_device():
    if torch.cuda.is_available():
        print("GPU Available: True (CUDA)")
        print("Using GPU:", torch.cuda.get_device_name(0))
        return "cuda"

    if torch.backends.mps.is_available():
        print("GPU Available: True (MPS)")
        print("Using GPU: Apple Silicon GPU (MPS)")
        return "mps"

    raise RuntimeError("No supported GPU device found. This script requires CUDA or MPS.")


def load_model_strict(name, preferred_device):
    return whisper.load_model(name, device=preferred_device), preferred_device


def main():
    device = select_device()
    model, device = load_model_strict(model_name, device)

    os.makedirs(output_folder, exist_ok=True)

    valid_files = [
        f
        for f in os.listdir(input_folder)
        if os.path.isfile(os.path.join(input_folder, f))
        and f.lower().endswith(SUPPORTED_EXTENSIONS)
    ]

    total_files = len(valid_files)

    for i, filename in enumerate(valid_files, start=1):
        file_path = os.path.join(input_folder, filename)

        print(f"\n[File {i} of {total_files}]\nTranscribing {filename}...")

        try:
            # Pass fp16=False if running on CPU to avoid warnings
            transcribe_args = {"fp16": False} if device == "cpu" else {}
            result = model.transcribe(file_path, **transcribe_args)

            output_filename = os.path.splitext(filename)[0] + ".txt"
            output_path = os.path.join(output_folder, output_filename)

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(result["text"])

            print(f"Saved transcription to {output_path}")
        except Exception as e:
            print(f"Failed to transcribe {filename}. Error: {e}")


if __name__ == "__main__":
    main()
