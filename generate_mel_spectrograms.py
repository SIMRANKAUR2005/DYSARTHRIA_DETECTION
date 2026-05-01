"""
Step 1: Generate Mel Spectrogram images from raw WAV audio files.

This script:
  - Recursively walks through Data/{F, FC, M, MC}/**/*.wav
  - Converts each WAV file to a Mel Spectrogram image (saved as PNG)
  - Handles variable-length audio via padding/truncation
  - Saves images in mel_spectrograms/{class_name}/ for easy ImageFolder loading
"""

import os
import glob
import librosa
import librosa.display
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import (
    DATA_DIR, MEL_SPEC_DIR, CLASS_NAMES,
    SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS, FMAX,
    IMG_SIZE, DURATION_SEC
)


def load_and_preprocess_audio(filepath, sr=SAMPLE_RATE, duration=DURATION_SEC):
    """
    Load an audio file, resample, and pad/truncate to a fixed duration.

    Args:
        filepath: Path to the WAV file.
        sr: Target sample rate.
        duration: Target duration in seconds.

    Returns:
        Numpy array of audio samples with fixed length.
    """
    y, _ = librosa.load(filepath, sr=sr, mono=True)

    target_length = int(sr * duration)

    if len(y) < target_length:
        # Pad with zeros
        y = np.pad(y, (0, target_length - len(y)), mode="constant")
    else:
        # Truncate
        y = y[:target_length]

    return y


def generate_mel_spectrogram(y, sr=SAMPLE_RATE):
    """
    Compute Mel Spectrogram (in dB scale) from audio waveform.

    Args:
        y: Audio waveform numpy array.
        sr: Sample rate.

    Returns:
        Mel spectrogram in dB scale (numpy array).
    """
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmax=FMAX
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db


def save_mel_spectrogram_image(mel_spec_db, save_path, sr=SAMPLE_RATE):
    """
    Save a Mel Spectrogram as a PNG image (no axes, no borders).

    Args:
        mel_spec_db: Mel spectrogram in dB scale.
        save_path: Output file path.
        sr: Sample rate for display.
    """
    fig, ax = plt.subplots(1, 1, figsize=(2.24, 2.24), dpi=100)
    librosa.display.specshow(
        mel_spec_db, sr=sr,
        hop_length=HOP_LENGTH,
        x_axis=None, y_axis=None,
        ax=ax, cmap="magma"
    )
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(save_path, bbox_inches="tight", pad_inches=0, dpi=100)
    plt.close(fig)


def collect_audio_files(data_dir, class_names):
    """
    Recursively collect all WAV files organized by class.

    Args:
        data_dir: Root data directory.
        class_names: List of class folder names.

    Returns:
        List of (filepath, class_name) tuples.
    """
    audio_files = []
    for cls in class_names:
        cls_dir = os.path.join(data_dir, cls)
        if not os.path.isdir(cls_dir):
            print(f"[WARNING] Class directory not found: {cls_dir}")
            continue

        # Recursively find all .wav files
        wav_files = glob.glob(os.path.join(cls_dir, "**", "*.wav"), recursive=True)
        for wav_path in wav_files:
            audio_files.append((wav_path, cls))

    return audio_files


def main():
    """Main function to generate all Mel Spectrogram images."""

    print("=" * 60)
    print("  MEL SPECTROGRAM GENERATION")
    print("=" * 60)

    # Collect all audio files
    audio_files = collect_audio_files(DATA_DIR, CLASS_NAMES)
    print(f"\nTotal audio files found: {len(audio_files)}")

    # Print per-class counts
    class_counts = {}
    for _, cls in audio_files:
        class_counts[cls] = class_counts.get(cls, 0) + 1
    for cls, count in sorted(class_counts.items()):
        print(f"  {cls}: {count} files")

    # Generate Mel Spectrograms
    print(f"\nGenerating Mel Spectrograms → {MEL_SPEC_DIR}")
    print(f"  Sample Rate: {SAMPLE_RATE} Hz")
    print(f"  Duration: {DURATION_SEC} s")
    print(f"  N_FFT: {N_FFT}, Hop: {HOP_LENGTH}, N_Mels: {N_MELS}")

    skipped = 0
    errors = 0

    for filepath, cls in tqdm(audio_files, desc="Generating Mel Spectrograms"):
        # Create a unique filename from the relative path
        rel_path = os.path.relpath(filepath, os.path.join(DATA_DIR, cls))
        # Replace path separators and extension
        img_name = rel_path.replace(os.sep, "_").replace(".wav", ".png")
        save_path = os.path.join(MEL_SPEC_DIR, cls, img_name)

        # Skip if already generated
        if os.path.exists(save_path):
            skipped += 1
            continue

        try:
            # Load and preprocess
            y = load_and_preprocess_audio(filepath)

            # Generate Mel Spectrogram
            mel_spec_db = generate_mel_spectrogram(y)

            # Save as image
            save_mel_spectrogram_image(mel_spec_db, save_path)

        except Exception as e:
            errors += 1
            print(f"\n[ERROR] Failed to process {filepath}: {e}")

    print(f"\nDone!")
    print(f"  Generated: {len(audio_files) - skipped - errors}")
    print(f"  Skipped (already exist): {skipped}")
    print(f"  Errors: {errors}")

    # Verify output
    print(f"\nOutput verification:")
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(MEL_SPEC_DIR, cls)
        if os.path.isdir(cls_dir):
            n = len([f for f in os.listdir(cls_dir) if f.endswith(".png")])
            print(f"  {cls}: {n} images")


if __name__ == "__main__":
    main()
