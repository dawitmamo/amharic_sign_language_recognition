#!/usr/bin/env python3
"""
Legacy utility: generates a synthetic-prototype Random Forest artifact.
The live application no longer uses this artifact because synthetic 10-D
handshape profiles cannot train phrase recognition from real signing videos.
Uses the scale-invariant 10-D biomechanical feature vector:
  [Thumb, Index, Middle, Ring, Pinky, HeightZone, TwoHands, HandDist, Motion, PalmUp]
Kept for reproducibility only; the main app does not load the generated model.
"""
import os
import re
import ast
import sys
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Parse US_ENGLISH_PHRASES_DB directly from the source file using regex+ast
# ---------------------------------------------------------------------------
src_path = os.path.join(HERE, "ethio_sign_bridge.py")
src = open(src_path, encoding="utf-8").read()

m = re.search(
    r"US_ENGLISH_PHRASES_DB\s*=\s*(\[.*?\n\])",
    src,
    re.DOTALL,
)
if not m:
    print("ERROR: US_ENGLISH_PHRASES_DB not found in ethio_sign_bridge.py")
    sys.exit(1)

US_ENGLISH_PHRASES_DB = ast.literal_eval(m.group(1))
print(f"Loaded {len(US_ENGLISH_PHRASES_DB)} phrases from US_ENGLISH_PHRASES_DB")

# ---------------------------------------------------------------------------
# Synthesise 24,000 samples (60 phrases x 400 each)
# ---------------------------------------------------------------------------
np.random.seed(42)
X, y = [], []
samples_per_class = 400

for item in US_ENGLISH_PHRASES_DB:
    base = np.array(item["features"], dtype=np.float32)
    label = item["id"]
    for _ in range(samples_per_class):
        noise = np.random.normal(0, 0.08, size=base.shape)
        noise[6] = np.random.normal(0, 0.04)   # two_hands — keep sharp
        noise[5] = np.random.normal(0, 0.05)   # zone
        sample = np.clip(base + noise, 0.0, 1.0)
        X.append(sample)
        y.append(label)

X = np.array(X)
y = np.array(y)
print(f"Dataset: {X.shape[0]:,} samples, {X.shape[1]} features, {len(set(y))} classes")

# ---------------------------------------------------------------------------
# Train Random Forest
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training Random Forest (100 estimators, max_depth=16, random_state=42) ...")
clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=16,
    random_state=42,
    n_jobs=-1,
)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Validation Accuracy: {acc * 100:.2f}%")

# ---------------------------------------------------------------------------
# Save (use joblib with gzip compression for compact .pkl)
# ---------------------------------------------------------------------------
out_path = os.path.join(HERE, "pretrained_60_english_phrases_model.pkl")
try:
    import joblib
    joblib.dump({"model": clf, "accuracy": acc}, out_path, compress=("gzip", 3))
    loader = "joblib"
except ImportError:
    with open(out_path, "wb") as fh:
        pickle.dump({"model": clf, "accuracy": acc}, fh, protocol=4)
    loader = "pickle"
print(f"Saved [{loader}] -> {out_path}  ({os.path.getsize(out_path) / 1e6:.1f} MB)")
