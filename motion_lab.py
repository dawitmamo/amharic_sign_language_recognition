"""Offline few-shot gesture recognition and auditable, clip-level evaluation.

Only 2-D hand landmarks are stored. Distances/margins are heuristics, never
probabilities. This module has no camera, GUI, network or speech dependencies.
"""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import os
import platform
import re
import time
import uuid

import numpy as np

VERSION = "motion-lab-1.0"
ABSTAIN = "[uncertain]"
MAX_LABELS = 64
MAX_CLIPS = 1000


@dataclass(frozen=True)
class Settings:
    frames: int = 32
    band: int = 8
    max_distance: float = 0.45
    min_margin: float = 0.12
    position_weight: float = 0.0

    def __post_init__(self):
        if not 8 <= self.frames <= 64 or not 0 <= self.band < self.frames:
            raise ValueError("Invalid temporal settings.")
        if not 0 < self.max_distance <= 10 or not 0 <= self.min_margin < 1:
            raise ValueError("Invalid rejection thresholds.")
        if not 0 <= self.position_weight <= 2:
            raise ValueError("Invalid position weight.")


def pack_hands(hands, handedness):
    """MediaPipe on a mirrored frame: anatomical Left/Right slots, never list order."""
    packed = np.full((2, 21, 2), np.nan, dtype=np.float32)
    scores = [-1.0, -1.0]
    for hand, category in zip(hands or [], handedness or []):
        if hasattr(category, "classification"):
            category = category.classification[0]
        elif isinstance(category, (list, tuple)):
            category = category[0]
        name = getattr(category, "label", getattr(category, "category_name", ""))
        score = float(getattr(category, "score", 0.0))
        if name not in ("Left", "Right") or score < 0.5:
            continue
        slot = 0 if name == "Left" else 1
        if score > scores[slot]:
            packed[slot] = [(p.x, p.y) for p in hand.landmark]
            scores[slot] = score
    return packed


def prepare_sequence(raw, timestamps=None, settings=Settings()):
    """Normalize translation/scale, retain shape + trajectory + presence, resample.

    Missing slots are NaN; long gaps reject a live take. One absent hand is valid.
    No rotation or reflection invariance: those can change a gesture's meaning.
    """
    a = np.asarray(raw, dtype=np.float32)
    if a.ndim != 4 or a.shape[1:] != (2, 21, 2) or not 8 <= len(a) <= 10000:
        raise ValueError("Record at least 8 frames of hand landmarks.")
    if np.isinf(a).any():
        raise ValueError("Invalid infinite coordinates.")
    t = np.arange(len(a), dtype=float) if timestamps is None else np.asarray(timestamps, dtype=float)
    if t.shape != (len(a),) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Frame times must be finite and strictly increasing.")
    present = np.isfinite(a).all(axis=(2, 3))
    lengths = np.linalg.norm(a[:, :, 9] - a[:, :, 0], axis=-1)
    present &= lengths > 0.005
    visible = present.any(axis=1)
    coverage = float(visible.mean())
    if coverage < 0.70:
        raise ValueError(f"Hands visible in only {coverage:.0%} of frames. Keep hands in view.")
    indices = np.flatnonzero(visible)
    if timestamps is not None:
        if t[-1] - t[0] < 0.6:
            raise ValueError("Take too short. Sign for at least 0.6 seconds.")
        if np.max(np.diff(t[indices])) > 0.45:
            raise ValueError("Tracking gap over 0.45 seconds. Retake with hands visible.")
    valid_points = a[present]
    clipped = float(np.mean(np.any((valid_points < 0.015) | (valid_points > 0.985), axis=(1, 2))))
    if clipped > 0.25:
        raise ValueError("Hands are cut off at the camera edge. Move back and retake.")
    scale = float(np.median(lengths[present]))
    # One constant anchor preserves relative two-hand positions and motion.
    first = indices[0]
    origin = a[first, present[first], 0].mean(axis=0)
    features = np.zeros((len(a), 2, 45), dtype=np.float32)
    for slot in range(2):
        mask = present[:, slot]
        wrist = a[mask, slot, 0]
        features[mask, slot, :42] = ((a[mask, slot] - wrist[:, None]) / scale).reshape(-1, 42)
        features[mask, slot, 42:44] = (wrist - origin) / scale + settings.position_weight * (origin - 0.5) * 3
        features[mask, slot, 44] = 3.0
        # Fill only short internal tracking gaps. Presence still marks missing data.
        good = np.flatnonzero(mask)
        for left, right in zip(good[:-1], good[1:]):
            gap_limit = 0.25 if timestamps is not None else 3
            if right > left + 1 and t[right] - t[left] <= gap_limit:
                for dim in range(44):
                    features[left + 1:right, slot, dim] = np.interp(
                        t[left + 1:right], t[[left, right]], features[[left, right], slot, dim])
    flat = features.reshape(len(a), 90)
    target = np.linspace(t[indices[0]], t[indices[-1]], settings.frames)
    output = np.stack([np.interp(target, t, flat[:, d]) for d in range(90)], axis=1)
    return output.astype(np.float32), {"coverage": coverage, "edge_fraction": clipped,
                                       "source_frames": len(a), "palm_scale": scale}


def dtw_distance(a, b, band=8):
    """Banded DTW, minimum accumulated RMS cost / selected path length."""
    a, b = np.asarray(a), np.asarray(b)
    costs = np.sqrt(np.mean((a[:, None, :] - b[None, :, :]) ** 2, axis=2))
    n, m = costs.shape
    window = max(band, abs(n - m))
    dp = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1), dtype=int)
    dp[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - window), min(m, i + window) + 1):
            options = ((i - 1, j - 1), (i - 1, j), (i, j - 1))
            p, q = min(options, key=lambda cell: dp[cell])
            dp[i, j] = costs[i - 1, j - 1] + dp[p, q]
            steps[i, j] = steps[p, q] + 1
    return float(dp[n, m] / max(1, steps[n, m]))


def classify(sequence, training, settings=Settings(), method="dtw"):
    started = time.perf_counter()
    by_label = {}
    for clip in training:
        reference = np.asarray(clip["features"], dtype=np.float32)
        if method == "dtw":
            distance = dtw_distance(sequence, reference, settings.band)
        elif method == "mean":
            distance = float(np.sqrt(np.mean((np.mean(sequence, axis=0) - reference.mean(axis=0)) ** 2)))
        else:
            raise ValueError("Unknown matching method.")
        by_label[clip["label"]] = min(by_label.get(clip["label"], float("inf")), distance)
    ranked = sorted(by_label.items(), key=lambda pair: (pair[1], pair[0]))
    if len(ranked) < 2:
        return {"prediction": ABSTAIN, "reason": "Teach at least two different gestures.",
                "candidates": [], "distance": None, "margin": 0.0, "latency_ms": 0.0}
    best, distance = ranked[0]
    margin = (ranked[1][1] - distance) / max(ranked[1][1], 1e-8)
    reason = ("Too far from enrolled examples" if distance > settings.max_distance else
              "Top two gestures are too similar" if margin < settings.min_margin else "Accepted")
    return {"prediction": best if reason == "Accepted" else ABSTAIN, "reason": reason,
            "candidates": [{"label": label, "distance": value} for label, value in ranked[:3]],
            "distance": distance, "margin": float(margin),
            "latency_ms": (time.perf_counter() - started) * 1000}


def metrics(rows, labels):
    """Abstentions are false negatives; missing test classes remain explicit."""
    matrix = np.zeros((len(labels), len(labels) + 1), dtype=int)
    for row in rows:
        i = labels.index(row["actual"])
        j = labels.index(row["prediction"]) if row["prediction"] in labels else len(labels)
        matrix[i, j] += 1
    per_class = {}
    for i, label in enumerate(labels):
        tp, support = int(matrix[i, i]), int(matrix[i].sum())
        fp = int(matrix[:, i].sum()) - tp
        fn = support - tp
        per_class[label] = {"support": support, "recall": tp / support if support else None,
                            "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0}
    n = len(rows)
    complete = all(item["support"] for item in per_class.values())
    return {"clips": n, "accuracy": float(np.trace(matrix[:, :-1]) / n) if n else None,
            "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])) if n else None,
            "balanced_accuracy": float(np.mean([v["recall"] for v in per_class.values()])) if complete else None,
            "abstention_rate": float(matrix[:, -1].sum() / n) if n else None,
            "per_class": per_class, "confusion_columns": labels + [ABSTAIN],
            "confusion_matrix": matrix.tolist(), "all_classes_tested": complete}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class MotionStudy:
    """Atomic JSON storage; enrollment freezes on the first saved test take."""
    def __init__(self, path):
        self.path = Path(path)
        # Personal studies retain location to distinguish head/chest gestures.
        # The algorithm's default Settings() remains translation-invariant for
        # research comparisons and for loading older studies.
        self.settings = Settings(position_weight=1.0)
        self.clips = []
        self.rejected_tests = []
        self.translations = {}
        self.frozen_at = None
        self.created_at = utc_now()
        if self.path.exists():
            self._load()

    @property
    def training(self):
        return [clip for clip in self.clips if clip["split"] == "train"]

    @property
    def labels(self):
        return sorted({clip["label"] for clip in self.training})

    def _load(self):
        if self.path.stat().st_size > 100_000_000:
            raise ValueError("Study exceeds the 100 MB size limit.")
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("version") != VERSION:
            raise ValueError("Unsupported study version.")
        self.settings = Settings(**data["settings"])
        self.translations = data.get("translations", {})
        if not isinstance(self.translations, dict) or len(self.translations) > MAX_LABELS:
            raise ValueError("Invalid custom translation map.")
        for label, texts in self.translations.items():
            if not isinstance(label, str) or not isinstance(texts, dict) or any(not isinstance(v, str) or len(v) > 300 for v in texts.values()):
                raise ValueError("Invalid custom translation text.")
        clips = data["clips"]
        if not isinstance(clips, list) or len(clips) > MAX_CLIPS:
            raise ValueError("Invalid study clip count.")
        ids, fingerprints = set(), set()
        for clip in clips:
            a = np.asarray(clip["features"], dtype=np.float32)
            if a.shape != (self.settings.frames, 90) or not np.isfinite(a).all():
                raise ValueError("Invalid stored sequence.")
            if clip["split"] not in ("train", "test") or not isinstance(clip["label"], str):
                raise ValueError("Invalid clip metadata.")
            if clip["id"] in ids or clip["fingerprint"] in fingerprints:
                raise ValueError("Duplicate recording in study.")
            ids.add(clip["id"])
            fingerprints.add(clip["fingerprint"])
        self.clips = clips
        self.rejected_tests = data.get("rejected_tests", [])
        if not isinstance(self.rejected_tests, list) or len(self.rejected_tests) > 200:
            raise ValueError("Invalid rejected take log.")
        for take in self.rejected_tests:
            if not all(isinstance(take.get(key), str) for key in ("id", "label", "signer", "session", "reason")):
                raise ValueError("Invalid rejected take metadata.")
            if take["label"] not in self.labels:
                raise ValueError("Rejected test label must be enrolled.")
        self.frozen_at = data.get("frozen_at")
        if (self.rejected_tests or any(c["split"] == "test" for c in clips)) and not self.frozen_at:
            raise ValueError("Test data requires frozen enrollment.")
        if any(c["label"] not in self.labels for c in clips):
            raise ValueError("Test labels must belong to enrolled vocabulary.")
        self.created_at = data["created_at"]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": VERSION, "created_at": self.created_at, "frozen_at": self.frozen_at,
                "settings": asdict(self.settings), "clips": self.clips, "rejected_tests": self.rejected_tests,
                "translations": self.translations}
        temp = self.path.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            os.replace(temp, self.path)
        finally:
            if temp.exists():
                temp.unlink()

    def add(self, sequence, label, signer, session, split, quality):
        label, signer, session = label.strip(), signer.strip(), session.strip()
        if not label or len(label) > 60 or label == ABSTAIN:
            raise ValueError("Enter a gesture label (1–60 characters).")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", value) for value in (signer, session)):
            raise ValueError("Use codes such as P01 and S01 (letters, numbers, _ or -).")
        if split not in ("train", "test"):
            raise ValueError("Choose enrollment or held-out test.")
        if split == "train" and self.frozen_at:
            raise ValueError("Enrollment is frozen. Create a new study to teach more gestures.")
        if split == "test" and (len(self.labels) < 2 or label not in self.labels):
            raise ValueError("Teach at least two labels, then test one of those labels.")
        if len(self.clips) >= MAX_CLIPS:
            raise ValueError("Study full (1000 clips). Start another study.")
        if split == "train" and (len(self.labels) >= MAX_LABELS and label not in self.labels or
                                 sum(c["label"] == label for c in self.training) >= 12):
            raise ValueError("Use up to 64 labels and 12 enrollment takes per label.")
        a = np.asarray(sequence, dtype=np.float32)
        if a.shape != (self.settings.frames, 90) or not np.isfinite(a).all():
            raise ValueError("Invalid feature sequence.")
        fingerprint = hashlib.sha256(np.round(a, 5).tobytes()).hexdigest()
        if any(c["fingerprint"] == fingerprint for c in self.clips):
            raise ValueError("Duplicate recording. Record a fresh take to prevent leakage.")
        clip = {"id": uuid.uuid4().hex, "label": label, "signer": signer, "session": session,
                "split": split, "created_at": utc_now(), "fingerprint": fingerprint,
                "quality": quality, "features": a.tolist()}
        previous_frozen = self.frozen_at
        if split == "test" and not self.frozen_at:
            self.frozen_at = utc_now()
        self.clips.append(clip)
        try:
            self.save()
        except Exception:
            self.clips.pop()
            self.frozen_at = previous_frozen
            raise
        return clip

    def set_translations(self, label, texts):
        from sign_text import LANGUAGES
        label = label.strip()
        if self.frozen_at:
            raise ValueError("Translations are frozen with enrollment; start a new study to change them.")
        if not label or len(label) > 60 or (label not in self.translations and len(self.translations) >= MAX_LABELS):
            raise ValueError("Use a label of 1–60 characters and up to 64 translation entries.")
        cleaned = {lang: str(texts.get(lang, "")).strip() for lang in LANGUAGES}
        if any(len(v) > 300 for v in cleaned.values()):
            raise ValueError("Keep each translation under 300 characters.")
        cleaned["English"] = cleaned["English"] or label
        previous = dict(self.translations)
        self.translations[label] = cleaned
        try:
            self.save()
        except Exception:
            self.translations = previous
            raise

    def reject_test(self, label, signer, session, reason):
        """Keep failed test captures in the denominator instead of hiding them."""
        label, signer, session = label.strip(), signer.strip(), session.strip()
        if len(self.labels) < 2 or label not in self.labels:
            raise ValueError("Choose an enrolled label for testing.")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", value) for value in (signer, session)):
            raise ValueError("Use participant/session codes such as P01 and S01.")
        if len(self.rejected_tests) >= 200:
            raise ValueError("Rejected take log is full. Start another study.")
        prior = self.frozen_at
        self.frozen_at = self.frozen_at or utc_now()
        self.rejected_tests.append({"id": uuid.uuid4().hex, "label": label, "signer": signer,
                                    "session": session, "reason": str(reason), "created_at": utc_now()})
        try:
            self.save()
        except Exception:
            self.rejected_tests.pop()
            self.frozen_at = prior
            raise

    def evaluate(self):
        tests = [clip for clip in self.clips if clip["split"] == "test"]
        if not tests and not self.rejected_tests:
            raise ValueError("Record held-out test takes before exporting results.")
        rows = []
        enrollment_pairs = {(c["signer"], c["session"]) for c in self.training}
        enrollment_signers = {c["signer"] for c in self.training}
        for clip in tests + self.rejected_tests:
            condition = ("same_session" if (clip["signer"], clip["session"]) in enrollment_pairs else
                         "later_session" if clip["signer"] in enrollment_signers else "unseen_signer")
            for method in ("dtw", "mean"):
                result = (classify(np.asarray(clip["features"]), self.training, self.settings, method)
                          if "features" in clip else {"prediction": ABSTAIN, "reason": "Capture rejected: " + clip["reason"],
                                                      "candidates": [], "distance": None, "margin": 0.0, "latency_ms": None})
                rows.append({"clip_id": clip["id"], "actual": clip["label"], "signer": clip["signer"],
                             "session": clip["session"], "condition": condition, "method": method, **result})
        summary = {}
        for method in ("dtw", "mean"):
            selected = [r for r in rows if r["method"] == method]
            summary[method] = {"overall": metrics(selected, self.labels),
                               "by_condition": {c: metrics([r for r in selected if r["condition"] == c], self.labels)
                                                for c in sorted({r["condition"] for r in selected})},
                               "by_signer": {s: metrics([r for r in selected if r["signer"] == s], self.labels)
                                             for s in sorted({r["signer"] for r in selected})}}
        return {"version": VERSION, "generated_at": utc_now(), "settings": asdict(self.settings),
                "python": platform.python_version(), "numpy": np.__version__,
                "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                  for name in ("motion_lab.py", "motion_lab_ui.py")
                                  if Path(__file__).with_name(name).is_file()},
                "frozen_at": self.frozen_at, "labels": self.labels,
                "train_clips": len(self.training), "test_clips": len(tests) + len(self.rejected_tests),
                "quality_rejected_tests": len(self.rejected_tests),
                "test_signers": len({c["signer"] for c in tests + self.rejected_tests}),
                "study_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                "summary": summary, "predictions": rows,
                "limitations": "User-labelled gestures; no language validation. Heuristic rejection thresholds. "
                                "Mean baseline uses identical thresholds, not separately tuned. "
                                "Later-session status is based on entered codes, not verified elapsed time. "
                                "No population-level accuracy claim or confidence interval from this small study."}

    def export(self, directory):
        report = self.evaluate()
        out = Path(directory) / ("motion_report_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6])
        out.mkdir(parents=True)
        (out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        columns = ["clip_id", "actual", "prediction", "signer", "session", "condition", "method", "distance", "margin", "latency_ms", "reason"]
        with (out / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in report["predictions"]:
                # Labels are user input; prevent spreadsheet formula execution.
                writer.writerow({k: "'" + v if isinstance(v, str) and v[:1] in "=+-@" else v for k, v in row.items()})
        lines = ["# Motion Lab: measured held-out results", "", report["limitations"], "",
                 f"Enrollment clips: {report['train_clips']} · Test clips: {report['test_clips']} · Test signers: {report['test_signers']}",
                 "", "| Method | Accuracy | Macro-F1 | Balanced accuracy | Abstentions |",
                 "|---|---:|---:|---:|---:|"]
        for method, summary in report["summary"].items():
            m = summary["overall"]
            values = ["Not measured" if m[k] is None else f"{m[k]:.3f}" for k in ("accuracy", "macro_f1", "balanced_accuracy", "abstention_rate")]
            lines.append("| " + method + " | " + " | ".join(values) + " |")
        lines += ["", "Abstentions count as errors. Balanced accuracy requires every enrolled class in the test set.",
                  f"Quality-rejected test takes included above: {report['quality_rejected_tests']}.",
                  "Full confusion matrices, condition/signer breakdowns, settings and the study hash are in results.json.",
                  "", "Study SHA-256: `" + report["study_sha256"] + "`"]
        def table_label(label):
            return label.replace("|", "\\|").replace("\n", " ").replace("\r", " ")
        for method, summary in report["summary"].items():
            m = summary["overall"]
            lines += ["", f"## {method}: confusion matrix", "", "Rows are actual labels; columns are predictions.", "",
                      "| Actual / predicted | " + " | ".join(table_label(v) for v in m["confusion_columns"]) + " |",
                      "|---|" + "---:|" * len(m["confusion_columns"])]
            for label, counts in zip(report["labels"], m["confusion_matrix"]):
                lines.append("| " + table_label(label) + " | " + " | ".join(map(str, counts)) + " |")
        (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
        return out, report
