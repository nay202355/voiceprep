"""VoicePrep: local batch audio preparation extending OpenVPI Audio Slicer.

The upstream slicer2.py and its original MIT license are retained unchanged.
New pipeline: FFmpeg decoding, dataset presets, bounded peak gain, WAV export,
quality filtering, and JSON reports. This is not a speech detector.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

from slicer2 import Slicer

VERSION = "0.1.0"
FORMATS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".aiff", ".aif"}
PRESETS = {
    "speech": {"rate": 24000, "threshold": -40.0, "interval": 350, "min_length": 1500, "keep": 200},
    "longform": {"rate": 24000, "threshold": -40.0, "interval": 600, "min_length": 5000, "keep": 350},
}


def dbfs(value: float) -> float | None:
    return round(20 * math.log10(value), 2) if value > 0 else None


def measurements(samples: np.ndarray, rate: int) -> dict:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
    return {"duration_seconds": round(samples.size / rate, 4),
            "peak_dbfs": dbfs(peak), "rms_dbfs": dbfs(rms)}


def decode(path: Path, rate: int, max_seconds: int) -> np.ndarray:
    # Decode at most max_seconds + 1, so overlong files can be rejected
    # instead of silently truncated or consuming unbounded memory.
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path.resolve()),
               "-map", "0:a:0", "-t", str(max_seconds + 1), "-ac", "1",
               "-ar", str(rate), "-f", "f32le", "pipe:1"]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or "FFmpeg decode failed")
    data = np.frombuffer(result.stdout, dtype="<f4").copy()
    if data.size > rate * max_seconds:
        raise ValueError(f"Audio exceeds {max_seconds} seconds; split the source first")
    if not data.size or not np.isfinite(data).all():
        raise ValueError("Empty or non-finite audio")
    return data


def normalize_peak(samples: np.ndarray, target_db: float, max_gain_db: float):
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak == 0:
        return samples.copy(), 0.0
    target = 10 ** (target_db / 20)
    gain = min(target / peak, 10 ** (max_gain_db / 20))
    return (samples * gain).astype(np.float32), round(20 * math.log10(gain), 2)


def write_wav(path: Path, samples: np.ndarray, rate: int):
    # PCM16 mono, with symmetric peak bound; never overwrite input files.
    values = np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(values.tobytes())


def discover(source: Path) -> list[tuple[Path, Path]]:
    if source.is_file():
        return [(source, Path(source.name))] if source.suffix.lower() in FORMATS else []
    if source.is_dir():
        return [(p, p.relative_to(source)) for p in sorted(source.rglob("*"))
                if p.is_file() and p.suffix.lower() in FORMATS]
    raise ValueError(f"Input not found: {source}")


def process(source: Path, output: Path, preset: str = "speech",
            rate: int | None = None, target_db: float = -3.0,
            max_gain_db: float = 18.0, min_rms_db: float = -55.0,
            min_seconds: float = 0.25, max_seconds: int = 1800) -> dict:
    if not shutil.which("ffmpeg"):
        raise ValueError("FFmpeg not found on PATH")
    if preset not in PRESETS:
        raise ValueError("Unknown preset")
    settings = PRESETS[preset]
    rate = settings["rate"] if rate is None else rate
    if not (8000 <= rate <= 96000 and -60 <= target_db <= 0
            and 0 <= max_gain_db <= 60 and -100 <= min_rms_db < 0
            and 0 < min_seconds <= max_seconds and 1 <= max_seconds <= 3600):
        raise ValueError("Invalid processing parameters")
    source, output = source.resolve(), output.resolve()
    if source.is_dir() and (output == source or source in output.parents):
        raise ValueError("Output must be outside the input directory")
    files = discover(source)
    if not files:
        raise ValueError("No supported audio files found")
    # Refuse to overwrite any existing output directory or original source.
    output.mkdir(parents=True, exist_ok=False)
    report = {"version": VERSION, "preset": preset, "sample_rate": rate,
              "target_peak_dbfs": target_db, "max_gain_db": max_gain_db,
              "min_rms_dbfs": min_rms_db, "min_clip_seconds": min_seconds,
              "files": [], "accepted_clips": 0, "failed_files": 0}
    for src, relative in files:
        record = {"source": relative.as_posix(), "clips": []}
        report["files"].append(record)
        try:
            audio = decode(src, rate, max_seconds)
            record["input"] = measurements(audio, rate)
            slicer = Slicer(sr=rate, threshold=settings["threshold"],
                            min_length=settings["min_length"], min_interval=settings["interval"],
                            hop_size=10, max_sil_kept=settings["keep"])
            for i, chunk in enumerate(slicer.slice(audio)):
                before = measurements(chunk, rate)
                clip = {"index": i, "before": before}
                record["clips"].append(clip)
                rms = before["rms_dbfs"]
                if before["duration_seconds"] < min_seconds or rms is None or rms < min_rms_db:
                    clip.update(status="rejected", reason="too short or too quiet")
                    continue
                prepared, gain = normalize_peak(chunk, target_db, max_gain_db)
                # Include the original extension in the directory name to avoid stem collisions.
                destination = output / "clips" / relative.parent / (relative.name + ".clips") / f"{i:04d}.wav"
                destination.parent.mkdir(parents=True, exist_ok=True)
                write_wav(destination, prepared, rate)
                clip.update(status="accepted", output=destination.relative_to(output).as_posix(),
                            gain_db=gain, after=measurements(prepared, rate))
                report["accepted_clips"] += 1
            record["status"] = "processed"
        except (ValueError, OSError) as exc:
            record.update(status="failed", error=str(exc))
            report["failed_files"] += 1
    (output / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


class SmokeTests(unittest.TestCase):
    def test_gain_limit_and_peak(self):
        signal = np.array([0.01, -0.01], dtype=np.float32)
        out, gain = normalize_peak(signal, -3, 6)
        self.assertLessEqual(gain, 6.01)
        self.assertAlmostEqual(float(np.max(np.abs(out))), 0.0199526, places=6)

    def test_peak_reduction(self):
        result, gain = normalize_peak(np.array([1.0, -1.0], dtype=np.float32), -6, 18)
        self.assertAlmostEqual(float(np.max(np.abs(result))), 10 ** (-6 / 20), places=6)
        self.assertAlmostEqual(gain, -6, places=2)

    def test_silence(self):
        self.assertIsNone(measurements(np.zeros(100), 100)["rms_dbfs"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_real_batch_with_upstream_slicer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "input"
            inputs.mkdir()
            rate = 24000
            tone = (0.1 * np.sin(2 * np.pi * 173 * np.arange(2 * rate) / rate)).astype(np.float32)
            audio = np.concatenate([tone, np.zeros(rate, dtype=np.float32), tone])
            original = inputs / "sample.wav"
            write_wav(original, audio, rate)
            write_wav(inputs / "silent.wav", np.zeros(rate * 3), rate)
            (inputs / "invalid.wav").write_bytes(b"not an audio file")
            original_bytes = original.read_bytes()
            output = root / "output"
            report = process(inputs, output)
            self.assertEqual(report["failed_files"], 1)
            bad = next(item for item in report["files"] if item["source"] == "invalid.wav")
            self.assertEqual(bad["status"], "failed")
            self.assertGreaterEqual(report["accepted_clips"], 2)
            self.assertEqual(original.read_bytes(), original_bytes)
            silent = next(item for item in report["files"] if item["source"] == "silent.wav")
            self.assertFalse(any(c["status"] == "accepted" for c in silent["clips"]))
            for path in (output / "clips").rglob("*.wav"):
                with wave.open(str(path), "rb") as result:
                    self.assertEqual(result.getframerate(), rate)
                    self.assertEqual(result.getnchannels(), 1)
                    self.assertEqual(result.getsampwidth(), 2)
            with self.assertRaises(FileExistsError):
                process(inputs, output)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_output_inside_input_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "outside"):
                process(Path(directory), Path(directory) / "out")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="Input file or directory")
    parser.add_argument("--output", "-o", type=Path, help="New output directory")
    parser.add_argument("--preset", choices=PRESETS, default="speech")
    parser.add_argument("--sample-rate", type=int)
    parser.add_argument("--target-peak", type=float, default=-3.0)
    parser.add_argument("--max-gain", type=float, default=18.0)
    parser.add_argument("--min-rms", type=float, default=-55.0)
    parser.add_argument("--min-seconds", type=float, default=0.25)
    parser.add_argument("--max-seconds", type=int, default=1800)
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SmokeTests))
        return 0 if result.wasSuccessful() else 1
    if args.input is None or args.output is None:
        parser.error("input and --output required, or use --self-test")
    try:
        report = process(args.input, args.output, args.preset, args.sample_rate,
                         args.target_peak, args.max_gain, args.min_rms,
                         args.min_seconds, args.max_seconds)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(f"Accepted clips: {report['accepted_clips']}; failed files: {report['failed_files']}")
    print(f"Report: {args.output / 'manifest.json'}")
    return 1 if report["failed_files"] or not report["accepted_clips"] else 0


if __name__ == "__main__":
    sys.exit(main())
