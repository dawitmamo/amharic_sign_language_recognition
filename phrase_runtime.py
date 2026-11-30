"""Continuous personal-phrase matching, bounded to one background job at a time."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import time
import numpy as np
from motion_lab import ABSTAIN, classify, prepare_sequence


class LivePhraseMatcher:
    def __init__(self, study):
        if len(study.labels) < 2:
            raise ValueError("Enroll at least two different phrases before live recognition.")
        self.training = copy.deepcopy(study.training)
        self.translations = copy.deepcopy(study.translations)
        self.settings = study.settings
        self.labels = list(study.labels)
        self.frames = deque(maxlen=100)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="personal-phrases")
        self.future = None
        self.generation = 0
        self.submitted_at = 0.0
        self.last_hand_at = None
        self.closed = False

    def reset(self):
        self.frames.clear()
        self.generation += 1
        self.last_hand_at = None

    def push(self, points, timestamp):
        if self.closed:
            return
        present = np.isfinite(points).all(axis=(1, 2)).any()
        if present:
            self.last_hand_at = timestamp
        elif self.last_hand_at is None or timestamp - self.last_hand_at > 0.45:
            if self.frames:
                self.reset()
            return
        self.frames.append((timestamp, points.copy()))
        while self.frames and timestamp - self.frames[0][0] > 2.2:
            self.frames.popleft()
        if self.future is not None or len(self.frames) < 8 or timestamp - self.frames[0][0] < 1.8:
            return
        if timestamp - self.submitted_at < 0.4:
            return
        times, raw = zip(*self.frames)
        generation = self.generation
        self.submitted_at = timestamp
        def worker():
            try:
                features, quality = prepare_sequence(raw, times, self.settings)
                result = classify(features, self.training, self.settings)
                result["coverage"] = quality["coverage"]
            except ValueError as exc:
                result = {"prediction": ABSTAIN, "reason": str(exc), "candidates": [], "latency_ms": 0}
            return {**result, "generation": generation, "captured_at": timestamp}
        self.future = self.executor.submit(worker)

    def poll(self):
        if self.future is None or not self.future.done():
            return None
        future, self.future = self.future, None
        result = future.result()
        if result["generation"] != self.generation or time.monotonic() - result["captured_at"] > 1.5:
            return None
        return result

    def close(self):
        self.closed = True
        self.reset()
        self.executor.shutdown(wait=False, cancel_futures=True)
