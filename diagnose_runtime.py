"""Local dependency/device diagnostics; optional camera probe saves no images/audio."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import time


def diagnose(camera=None):
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "platform": platform.system(), "packages": {}, "camera": "Not probed"}
    for name in ("numpy", "opencv-python", "Pillow", "mediapipe", "customtkinter", "SpeechRecognition", "sounddevice", "edge-tts", "gTTS", "pyttsx3"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = "Not installed"
    report["hand_model_present"] = Path(__file__).with_name("hand_landmarker.task").is_file()
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        report["input_device_count"] = sum(d["max_input_channels"] > 0 for d in devices)
        report["output_device_count"] = sum(d["max_output_channels"] > 0 for d in devices)
    except Exception as exc:
        report["audio_device_error"] = str(exc)
    if camera is not None:
        from vision_runtime import CameraPipeline
        from ethio_sign_bridge import MediaPipeHandsAdapter
        pipeline = CameraPipeline(camera, MediaPipeHandsAdapter).start()
        samples = []
        deadline = time.monotonic() + 12
        try:
            while time.monotonic() < deadline and len(samples) < 30:
                packet = pipeline.latest()
                if packet:
                    samples.append(packet)
                if not pipeline.thread.is_alive():
                    break
                time.sleep(0.03)
            report["camera"] = {"index": camera, "status": pipeline.status, "processed_frames": len(samples),
                                "median_pipeline_ms": statistics.median(p["latency_ms"] for p in samples) if samples else None,
                                "median_fps": statistics.median(p["fps"] for p in samples) if samples else None,
                                "median_capture_ms": statistics.median(p["capture_ms"] for p in samples) if samples else None,
                                "median_inference_ms": statistics.median(p["inference_ms"] for p in samples) if samples else None,
                                "detector_working": bool(samples and all(p["detector_ok"] for p in samples))}
        finally:
            report["camera"]["worker_stopped"] = pipeline.stop(timeout=1)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, help="Probe this camera index locally; nothing is recorded")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    report = diagnose(args.camera)
    data = json.dumps(report, indent=2, ensure_ascii=False)
    print(data)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data, encoding="utf-8")
