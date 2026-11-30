"""Motion Lab desktop panel. Camera frames arrive from the existing app loop."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import time
import re
import tkinter as tk
from tkinter import filedialog, messagebox
import uuid

import customtkinter as ctk
import numpy as np
from PIL import Image

from motion_lab import ABSTAIN, MotionStudy, classify, pack_hands, prepare_sequence
from sign_text import LANGUAGES, motion_token


class MotionLabWindow:
    def __init__(self, parent, controller, data_dir=None):
        self.controller = controller
        self.data_dir = Path(data_dir or Path(__file__).resolve().parent / "motion_studies")
        self.study = MotionStudy(self.data_dir / "default_study.json")
        self.window = ctk.CTkToplevel(parent)
        self.window.title("Motion Lab | Teach • Compare • Measure")
        self.window.geometry("1080x740")
        self.window.minsize(850, 620)
        self.window.configure(fg_color="#0B1220")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.recording = None
        self.pending = None
        self.last_frame_at = 0.0
        self.last_sample_at = 0.0
        self.after_id = None
        self.closed = False
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="motion-lab")
        self.future = None
        self.on_result = None
        self.last_prediction = None
        self.translation_window = None
        self.signer = tk.StringVar(value="P01")
        self.session = tk.StringVar(value="S01")
        self.label = tk.StringVar(value="Wave")
        self.action = tk.StringVar(value="Teach")
        self.status = tk.StringVar(value="Teach 3–5 takes each of at least two gestures, then try a fresh take.")
        self.inventory = tk.StringVar()
        self._build()
        self._refresh()
        self._tick()

    def _build(self):
        header = ctk.CTkFrame(self.window, fg_color="#122239", corner_radius=12)
        header.pack(fill="x", padx=16, pady=(16, 10))
        ctk.CTkLabel(header, text="MOTION LAB", font=("Segoe UI", 24, "bold"), text_color="#67E8F9").pack(anchor="w", padx=16, pady=(10, 0))
        ctk.CTkLabel(header, text="Teach your gestures. Follow the motion. Measure what works.", text_color="#CBD5E1").pack(anchor="w", padx=16, pady=(0, 10))
        body = ctk.CTkFrame(self.window, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=16)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)
        left = ctk.CTkFrame(body, fg_color="#111C2E")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = ctk.CTkScrollableFrame(body, fg_color="#111C2E", width=360)
        right.grid(row=0, column=1, sticky="nsew")
        self.preview = ctk.CTkLabel(left, text="Camera preview\nConnect a camera to record gestures.", height=220)
        self.preview.pack(fill="both", expand=True, padx=12, pady=12)
        self.quality_label = ctk.CTkLabel(left, text="No camera frames yet", text_color="#FBBF24")
        self.quality_label.pack(anchor="w", padx=14)
        self.progress = ctk.CTkProgressBar(left, progress_color="#22D3EE")
        self.progress.pack(fill="x", padx=14, pady=8)
        self.progress.set(0)
        ctk.CTkLabel(left, text="WRIST TRAJECTORY · left cyan / right amber", text_color="#94A3B8", font=("Segoe UI", 11)).pack(anchor="w", padx=14)
        self.canvas = tk.Canvas(left, height=110, bg="#091220", highlightthickness=0)
        self.canvas.pack(fill="x", padx=14, pady=(4, 10))
        self.result_label = ctk.CTkLabel(left, text="Ready to learn", font=("Segoe UI", 20, "bold"), text_color="#67E8F9", wraplength=440)
        self.result_label.pack(padx=12)
        self.result_detail = ctk.CTkLabel(left, text="Similarity distance is not a probability of correctness.", wraplength=440, justify="left", text_color="#CBD5E1")
        self.result_detail.pack(padx=12, pady=(2, 12))
        ctk.CTkLabel(right, text="1  SET UP A TAKE", font=("Segoe UI", 15, "bold"), text_color="#67E8F9").pack(anchor="w", pady=(6, 4))
        for caption, variable in (("Participant code (no names)", self.signer), ("Session code (change next session)", self.session), ("Gesture label / expected test label", self.label)):
            ctk.CTkLabel(right, text=caption, text_color="#CBD5E1").pack(anchor="w")
            ctk.CTkEntry(right, textvariable=variable).pack(fill="x", pady=(0, 5))
        known = [item["english"] for item in getattr(self.controller, "sign_database", [])]
        if known:
            ctk.CTkOptionMenu(right, values=["Choose a vocabulary meaning…"] + known,
                              command=lambda value: self.label.set(value) if value in known else None).pack(fill="x", pady=4)
        self.translation_button = ctk.CTkButton(right, text="Custom translations · 5 languages", command=self.edit_translations, fg_color="#334155")
        self.translation_button.pack(fill="x", pady=4)
        ctk.CTkSegmentedButton(right, values=["Teach", "Try", "Test"], variable=self.action).pack(fill="x", pady=8)
        ctk.CTkLabel(right, text="Teach: enroll examples. Try: recognize without saving.\nTest: save a fresh labelled take; freezes enrollment.", justify="left", wraplength=350, text_color="#94A3B8").pack(anchor="w")
        self.record_button = ctk.CTkButton(right, text="Record take · 2 seconds", command=self.start_recording, height=38, fg_color="#087E96")
        self.record_button.pack(fill="x", pady=(10, 5))
        self.cancel_button = ctk.CTkButton(right, text="Cancel take", command=self.cancel_recording, fg_color="#334155", state="disabled")
        self.cancel_button.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(right, text="1 second to get ready, then sign for 2 seconds.\nAll accepted takes save automatically in Teach/Test.", justify="left", wraplength=350, text_color="#94A3B8").pack(anchor="w")
        ctk.CTkLabel(right, text="2  YOUR STUDY", font=("Segoe UI", 15, "bold"), text_color="#67E8F9").pack(anchor="w", pady=(16, 4))
        ctk.CTkLabel(right, textvariable=self.inventory, justify="left", wraplength=350).pack(anchor="w")
        self.study_buttons = []
        for caption, command in (("Use this study in live camera", self.activate_live),
                                 ("Export measured results", self.export_results), ("Open saved study…", self.open_study), ("New study (keeps previous files)", self.new_study)):
            button = ctk.CTkButton(right, text=caption, command=command, fg_color="#334155")
            button.pack(fill="x", pady=4)
            self.study_buttons.append(button)
        self.speak_button = ctk.CTkButton(right, text="Speak accepted label", command=self.speak_result, state="disabled", fg_color="#13674D")
        self.speak_button.pack(fill="x", pady=(10, 4))
        ctk.CTkLabel(right, text="Local landmarks only; no video or audio saved.\nLandmarks are still body data. Follow your approved\nparticipant protocol before collecting study takes.\nCustom gestures are not validated sign-language translations.", text_color="#94A3B8", wraplength=350, justify="left").pack(anchor="w", pady=10)
        ctk.CTkLabel(self.window, textvariable=self.status, text_color="#CBD5E1", wraplength=1020, justify="left").pack(fill="x", padx=20, pady=12)

    def _refresh(self):
        train, tests = len(self.study.training), sum(c["split"] == "test" for c in self.study.clips) + len(self.study.rejected_tests)
        counts = ", ".join(f"{label}: {sum(c['label'] == label for c in self.study.training)}" for label in self.study.labels)
        self.inventory.set(f"{self.study.path.name}\n{train} enrolled · {tests} held-out · {len(self.study.labels)} labels\n"
                           f"{'FROZEN — test takes only' if self.study.frozen_at else 'Enrollment open'}\n{counts or 'No examples yet'}")

    def _busy(self, busy):
        state = "disabled" if busy else "normal"
        self.record_button.configure(state=state)
        self.translation_button.configure(state=state)
        for button in self.study_buttons:
            button.configure(state=state)
        self.cancel_button.configure(state="normal" if self.recording else "disabled")

    def start_recording(self):
        if self.recording or self.future:
            return
        if time.monotonic() - self.last_frame_at > 0.6:
            self.status.set("No live camera frames. Connect the webcam and wait for a preview.")
            return
        mode = self.action.get()
        if mode != "Try" and (not self.label.get().strip() or self.label.get().strip() == ABSTAIN or len(self.label.get().strip()) > 60 or
                              any(not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", v.get().strip()) for v in (self.signer, self.session))):
            self.status.set("Enter a gesture label (1–60 characters) and codes such as P01 / S01 before recording.")
            return
        if mode == "Teach" and self.study.frozen_at:
            self.status.set("Enrollment is frozen. Use Try/Test, or start a new study.")
            return
        if mode in ("Try", "Test") and len(self.study.labels) < 2:
            self.status.set("Teach at least two different gestures first.")
            return
        if mode == "Test" and self.label.get().strip() not in self.study.labels:
            self.status.set("For Test, enter the expected label from your enrolled vocabulary.")
            return
        self.recording = {"mode": mode, "label": self.label.get(), "signer": self.signer.get(),
                          "session": self.session.get(), "start": time.monotonic() + 1.0,
                          "frames": [], "times": []}
        self.last_prediction = None
        self.speak_button.configure(state="disabled")
        self.result_label.configure(text="Get ready…", text_color="#FBBF24")
        self._busy(True)

    def cancel_recording(self):
        self.recording = None
        self.progress.set(0)
        self.status.set("Take cancelled. Nothing saved.")
        self._busy(False)

    def on_camera_frame(self, frame, hands, handedness, timestamp=None):
        if self.closed:
            return
        now = time.monotonic()
        capture_time = now if timestamp is None else timestamp
        self.last_frame_at = now
        packed = pack_hands(hands, handedness)
        count = int(np.isfinite(packed).all(axis=(1, 2)).sum())
        self.quality_label.configure(text=f"TRACKING · {count} hand(s) · keep fingers inside frame",
                                     text_color="#6EE7B7" if count else "#FBBF24")
        # A thumbnail never leaves RAM. Sampling is capped independently of inference FPS.
        if now - self.last_sample_at < 1 / 15:
            return
        self.last_sample_at = now
        rgb = Image.fromarray(frame[:, :, ::-1])
        width = max(280, min(560, self.preview.winfo_width()))
        height = max(140, min(280, self.preview.winfo_height()))
        rgb.thumbnail((width, height))
        self.preview_image = ctk.CTkImage(light_image=rgb, dark_image=rgb, size=rgb.size)
        self.preview.configure(image=self.preview_image, text="")
        take = self.recording
        if take and take["start"] <= capture_time <= take["start"] + 2:
            take["frames"].append(packed)
            take["times"].append(capture_time)
            self._draw_trajectory(take["frames"])

    def _draw_trajectory(self, frames):
        self.canvas.delete("all")
        w, h = max(300, self.canvas.winfo_width()), 110
        for slot, color in enumerate(("#22D3EE", "#FBBF24")):
            previous = None
            for frame in frames:
                p = frame[slot, 0]
                if not np.isfinite(p).all():
                    previous = None
                    continue
                current = (float(p[0]) * w, float(p[1]) * h)
                if previous:
                    self.canvas.create_line(*previous, *current, fill=color, width=2)
                previous = current
            if previous:
                x, y = previous
                self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline="")

    def _submit(self, worker, callback):
        self._busy(True)
        self.on_result = callback
        self.future = self.executor.submit(worker)

    def _finish_take(self):
        take, self.recording = self.recording, None
        self.cancel_button.configure(state="disabled")
        self.status.set("Checking tracking quality and comparing motion…")
        study = self.study

        def worker():
            try:
                sequence, quality = prepare_sequence(take["frames"], take["times"], study.settings)
            except ValueError as exc:
                if take["mode"] == "Test":
                    study.reject_test(take["label"], take["signer"], take["session"], str(exc))
                    raise ValueError(f"{exc} Test failure counted as an abstention.") from exc
                raise
            prediction = classify(sequence, study.training, study.settings) if take["mode"] != "Teach" else None
            if take["mode"] != "Try":
                study.add(sequence, take["label"], take["signer"], take["session"],
                          "train" if take["mode"] == "Teach" else "test", quality)
            return take, quality, prediction

        self._submit(worker, self._show_take)

    def _show_take(self, result):
        take, quality, prediction = result
        self._refresh()
        if prediction is None:
            self.result_label.configure(text=f"Learned: {take['label']}", text_color="#6EE7B7")
            self.result_detail.configure(text="Enrollment example saved. Repeat with natural variation.")
        else:
            accepted = prediction["prediction"] != ABSTAIN
            self.result_label.configure(text=prediction["prediction"] if accepted else "Uncertain — try again", text_color="#6EE7B7" if accepted else "#FBBF24")
            candidates = "\n".join(f"{r['label']}: distance {r['distance']:.3f}" for r in prediction["candidates"])
            self.result_detail.configure(text=f"{prediction['reason']} · margin {prediction['margin']:.2f}\n{candidates}\nMatch time {prediction['latency_ms']:.0f} ms · lower distance is closer")
            self.last_prediction = prediction["prediction"] if accepted else None
            self.speak_button.configure(state="normal" if accepted else "disabled")
            if accepted and hasattr(self.controller, "accept_motion_text"):
                self.controller.accept_motion_text(self.last_prediction, self.study.translations.get(self.last_prediction))
        self.status.set(f"{take['mode']} complete · hand visibility {quality['coverage']:.0%} · " +
                        ("No recording saved." if take["mode"] == "Try" else "Landmarks saved locally."))

    def _tick(self):
        if self.closed:
            return
        if self.recording:
            elapsed = time.monotonic() - self.recording["start"]
            self.progress.set(max(0, min(1, elapsed / 2)))
            if elapsed < 0:
                self.status.set("Get ready… recording starts in one second.")
            elif elapsed < 2:
                self.status.set(f"RECORDING · {2 - elapsed:.1f}s remaining · perform the whole gesture")
            else:
                self._finish_take()
        if self.future and self.future.done():
            future, callback = self.future, self.on_result
            self.future, self.on_result = None, None
            try:
                callback(future.result())
            except Exception as exc:
                self._refresh()
                self.status.set(f"Could not complete action: {exc}")
                self.result_label.configure(text="Action not completed", text_color="#FBBF24")
            self._busy(False)
        if time.monotonic() - self.last_frame_at > 1:
            self.quality_label.configure(text="NO LIVE CAMERA · recording requires fresh frames", text_color="#FBBF24")
        self.after_id = self.window.after(50, self._tick)

    def export_results(self):
        if self.recording or self.future:
            return
        self.status.set("Evaluating DTW and the temporal-mean baseline on held-out takes…")
        self._submit(lambda: self.study.export(self.data_dir / "reports"), self._show_export)

    def _show_export(self, result):
        path, report = result
        m = report["summary"]["dtw"]["overall"]
        self.result_label.configure(text=f"Measured macro-F1: {m['macro_f1']:.3f}", text_color="#67E8F9")
        self.result_detail.configure(text=f"{report['test_clips']} held-out clips · {report['test_signers']} test signer(s)\n"
                                         f"Accuracy {m['accuracy']:.1%} · abstentions {m['abstention_rate']:.1%}\n"
                                         "JSON + CSV + report include the baseline and confusion matrices.")
        self.status.set(f"Saved report: {path}")
        messagebox.showinfo("Results exported", f"Report, predictions and full metrics saved to:\n{path}", parent=self.window)

    def new_study(self):
        if self.recording or self.future:
            return
        name = "study_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6] + ".json"
        self.study = MotionStudy(self.data_dir / name)
        self.last_prediction = None
        self.speak_button.configure(state="disabled")
        self._refresh()
        self.status.set("New study ready. Previous recordings remain in their original file.")

    def activate_live(self):
        if self.future or self.recording:
            return
        try:
            self.controller.activate_motion_study(self.study)
            self.close()
        except ValueError as exc:
            self.status.set(str(exc))

    def open_study(self):
        if self.recording or self.future:
            return
        path = filedialog.askopenfilename(parent=self.window, title="Open Motion Lab study", initialdir=str(self.data_dir), filetypes=[("Motion study", "*.json")])
        if path:
            try:
                study = MotionStudy(path)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.status.set(f"Could not open study: {exc}")
                return
            self.study = study
            self.last_prediction = None
            self.speak_button.configure(state="disabled")
            self._refresh()
            self.status.set("Study loaded. Use new session codes for later-session testing.")

    def speak_result(self):
        if self.last_prediction:
            token = motion_token(self.last_prediction, getattr(self.controller, "sign_database", []),
                                 self.study.translations.get(self.last_prediction))
            if hasattr(self.controller, "speak_text_token"):
                self.controller.speak_text_token(token)
            else:
                self.controller.audio_engine.speak(self.last_prediction, self.last_prediction, self.last_prediction, "English")

    def edit_translations(self):
        if self.recording or self.future:
            return
        if self.study.frozen_at:
            self.status.set("Translations are frozen with the test protocol. Start a new study to edit.")
            return
        if self.translation_window and self.translation_window.winfo_exists():
            self.translation_window.lift()
            return
        label = self.label.get().strip()
        dialog = self.translation_window = ctk.CTkToplevel(self.window)
        dialog.title("Translations for " + label)
        dialog.geometry("560x450")
        ctk.CTkLabel(dialog, text="Enter reviewed text for this gesture; blank = unavailable.", wraplength=500).pack(padx=15, pady=12)
        token = motion_token(label, getattr(self.controller, "sign_database", []), self.study.translations.get(label))
        entries = {}
        for lang in LANGUAGES:
            ctk.CTkLabel(dialog, text=lang).pack(anchor="w", padx=20)
            variable = tk.StringVar(value=token.texts.get(lang, ""))
            ctk.CTkEntry(dialog, textvariable=variable).pack(fill="x", padx=20, pady=(0, 3))
            entries[lang] = variable
        def save():
            if self.future or self.recording:
                self.status.set("Finish the active take before changing translations.")
                return
            try:
                self.study.set_translations(label, {lang: var.get() for lang, var in entries.items()})
                self.status.set("Translations saved. Accepted gestures now use the main output-language selector.")
                dialog.destroy()
            except (ValueError, OSError) as exc:
                self.status.set(str(exc))
        ctk.CTkButton(dialog, text="Save translations", command=save).pack(pady=12)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.recording = None
        if self.after_id:
            self.window.after_cancel(self.after_id)
        self.executor.shutdown(wait=False, cancel_futures=True)
        if self.translation_window and self.translation_window.winfo_exists():
            self.translation_window.destroy()
        self.window.destroy()
