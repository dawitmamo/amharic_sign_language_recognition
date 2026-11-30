#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================
ETHIO-SIGN BRIDGE v4.0: AI TWO-WAY SIGN LANGUAGE & SPEECH COMMUNICATION SYSTEM
Addis Ababa National STEM Centers Competition Prototype (Ubuntu Linux Python 3.14 Ready)
=========================================================================================
WHAT'S FIXED & UPGRADED IN v4.0:
  1. Amharic speech files use the Ethiopic phrases (am_sign_01.wav .. am_sign_30.wav):
     - No more "only 1 mp3 file"! On startup, the engine automatically synthesizes 30
       separate, distinct voice files (`tts_cache/sign_01_Selam.wav` through `sign_30_Dehna_Hun.wav`)
       for all 30 phrases so every sign speaks Amharic instead of English transliteration.
  2. DUAL-ENGINE HAND & FINGER DETECTOR (Works in Dark, Bright, or Any Background!):
     - Combines Background-Subtraction Silhouette Tracking + Face-Masked Skin Segmentation
       + Convex Hull Finger Counting.
     - Includes a "Lock Background (Press B)" button and "Calibrate Hand (Press C)" button
       so your hand and fingers (0, 1, 2, 3, 4, 5) are detected cleanly every time!
=========================================================================================
"""

import os
import sys
import time
import math
import queue
import threading
import subprocess
import urllib.request
from collections import deque, Counter

import numpy as np
import cv2
from PIL import Image

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import ImageTk
    TKINTER_AVAILABLE = True
except ImportError as e:
    TKINTER_AVAILABLE = False
    TK_ERR = str(e)

try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except ImportError:
    SR_AVAILABLE = False

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

try:
    # MediaPipe's audio package imports sounddevice even though this app only
    # uses vision. On machines without a PortAudio device, mark that optional
    # audio module unavailable so the hand vision tasks can still load.
    try:
        import sounddevice  # noqa: F401
    except Exception:
        sys.modules["sounddevice"] = None
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except Exception as e:
    MEDIAPIPE_AVAILABLE = False
    MEDIAPIPE_IMPORT_ERROR = str(e)
else:
    MEDIAPIPE_IMPORT_ERROR = ""


# =========================================================================================
# 1. THE 30 PRE-TRAINED EVERYDAY EXPRESSIONS LIBRARY (EACH HAS ITS OWN VOICE FILE #01..#30)
# =========================================================================================
SIGN_DATABASE = [
    # --- GROUP A: ONE-HAND HIGH ZONE (Top Zone - Head / Forehead Level: zone = 0) ---
    {
        "id": 0,
        "amharic": "ሰላም (Selam)",
        "english": "Hello / Peace",
        "voice_script": "Selam! Hello, peace be with you.",
        "how_to_sign": "HIGH ZONE (Top): 1 Hand, 5 Fingers Open",
        "zone": 0, "hands": 1, "fingers": 5
    },
    {
        "id": 1,
        "amharic": "አውቃለሁ (Awkalehu)",
        "english": "I know / I understand",
        "voice_script": "Awkalehu! I know, I understand.",
        "how_to_sign": "HIGH ZONE (Top): 1 Hand, 1 Finger (Index)",
        "zone": 0, "hands": 1, "fingers": 1
    },
    {
        "id": 2,
        "amharic": "አላውቅም (Alawkim)",
        "english": "I don't know",
        "voice_script": "Alawkim! I do not know.",
        "how_to_sign": "HIGH ZONE (Top): 1 Hand, 2 Fingers (V-sign)",
        "zone": 0, "hands": 1, "fingers": 2
    },
    {
        "id": 3,
        "amharic": "አዎ (Awo)",
        "english": "Yes / Correct",
        "voice_script": "Awo! Yes, that is correct.",
        "how_to_sign": "HIGH ZONE (Top): 1 Hand, Closed Fist (0 Fingers)",
        "zone": 0, "hands": 1, "fingers": 0
    },
    {
        "id": 4,
        "amharic": "ትምህርት ቤት (Timhirt Bet)",
        "english": "School / University",
        "voice_script": "Timhirt Bet! School and University.",
        "how_to_sign": "HIGH ZONE (Top): 1 Hand, 3 Fingers Open",
        "zone": 0, "hands": 1, "fingers": 3
    },
    {
        "id": 5,
        "amharic": "ጥያቄ አለኝ (Tiyake Alegn)",
        "english": "I have a question",
        "voice_script": "Tiyake Alegn! I have a question.",
        "how_to_sign": "HIGH ZONE (Top): 1 Hand, 4 Fingers Open",
        "zone": 0, "hands": 1, "fingers": 4
    },
    {
        "id": 6,
        "amharic": "አይደለም (Aydelem)",
        "english": "No / Not correct",
        "voice_script": "Aydelem! No, that is not correct.",
        "how_to_sign": "HIGH ZONE: 2 hands apart, both closed (0 fingers)",
        "zone": 0, "hands": 2, "fingers": 0
    },
    {
        "id": 7,
        "amharic": "ስልክ ቁጥር (Silk Kutir)",
        "english": "Phone Number / Call me",
        "voice_script": "Silk Kutir! Phone number, please call me.",
        "how_to_sign": "HIGH ZONE: 2 hands apart, 1 finger open on each hand",
        "zone": 0, "hands": 2, "fingers": 1
    },

    # --- GROUP B: ONE-HAND MID ZONE (Middle Zone - Chest / Chin Level: zone = 1) ---
    {
        "id": 8,
        "amharic": "አመሰግናለሁ (Ameseginalehu)",
        "english": "Thank you very much",
        "voice_script": "Ameseginalehu! Thank you very much.",
        "how_to_sign": "MID ZONE (Chest): 1 Hand, 5 Fingers Open",
        "zone": 1, "hands": 1, "fingers": 5
    },
    {
        "id": 9,
        "amharic": "ደህና ነኝ (Dehna Negn)",
        "english": "I am fine / Doing well",
        "voice_script": "Dehna Negn! I am fine, doing well.",
        "how_to_sign": "MID ZONE (Chest): 1 Hand, 1 Finger / Thumbs Up",
        "zone": 1, "hands": 1, "fingers": 1
    },
    {
        "id": 10,
        "amharic": "እይ / ተመልከት (Temelket)",
        "english": "Look / See",
        "voice_script": "Temelket! Look at this.",
        "how_to_sign": "MID ZONE (Chest): 1 Hand, 2 Fingers (V-sign)",
        "zone": 1, "hands": 1, "fingers": 2
    },
    {
        "id": 11,
        "amharic": "ውሃ እፈልጋለሁ (Wiha Efeligalehu)",
        "english": "I want water",
        "voice_script": "Wiha Efeligalehu! I want water please.",
        "how_to_sign": "MID ZONE (Chest): 1 Hand, 3 Fingers ('W' sign)",
        "zone": 1, "hands": 1, "fingers": 3
    },
    {
        "id": 12,
        "amharic": "ይቅርታ (Yikirta)",
        "english": "Excuse me / Sorry",
        "voice_script": "Yikirta! Excuse me, I am sorry.",
        "how_to_sign": "MID ZONE (Chest): 1 Hand, Closed Fist (0 Fingers)",
        "zone": 1, "hands": 1, "fingers": 0
    },
    {
        "id": 13,
        "amharic": "እወድሃለሁ / ክብር (Ewedihalehu)",
        "english": "I love you / Respect",
        "voice_script": "Ewedihalehu! I love and respect you.",
        "how_to_sign": "MID ZONE (Chest): 1 Hand, 4 Fingers Open",
        "zone": 1, "hands": 1, "fingers": 4
    },
    {
        "id": 14,
        "amharic": "እኔ (Ene)",
        "english": "I / Me",
        "voice_script": "Ene! I, myself.",
        "how_to_sign": "LOW ZONE: 2 hands apart, both closed (0 fingers)",
        "zone": 2, "hands": 2, "fingers": 0
    },
    {
        "id": 15,
        "amharic": "ምግብ / መብላት (Migib)",
        "english": "Food / To eat",
        "voice_script": "Migib! I want food to eat.",
        "how_to_sign": "LOW ZONE: 2 hands apart, 1 finger open on each hand",
        "zone": 2, "hands": 2, "fingers": 1
    },

    # --- GROUP C: ONE-HAND LOW ZONE (Bottom Zone - Lower Chest / Waist Level: zone = 2) ---
    {
        "id": 16,
        "amharic": "ቁም / ጠብቅ (Koum / Tebik)",
        "english": "Please wait / Stop",
        "voice_script": "Tebik! Please wait a moment.",
        "how_to_sign": "LOW ZONE (Bottom): 1 Hand, 5 Fingers Open",
        "zone": 2, "hands": 1, "fingers": 5
    },
    {
        "id": 17,
        "amharic": "አንድ ደቂቃ (And Dekika)",
        "english": "One minute please",
        "voice_script": "And Dekika! One minute please.",
        "how_to_sign": "LOW ZONE (Bottom): 1 Hand, 1 Finger Up",
        "zone": 2, "hands": 1, "fingers": 1
    },
    {
        "id": 18,
        "amharic": "አብረን እንሂድ (Abren Enhid)",
        "english": "Let's go together",
        "voice_script": "Abren Enhid! Let us go together.",
        "how_to_sign": "LOW ZONE (Bottom): 1 Hand, 2 Fingers Open",
        "zone": 2, "hands": 1, "fingers": 2
    },
    {
        "id": 19,
        "amharic": "ጥሩ ነው (Tiru New)",
        "english": "It is good / Great",
        "voice_script": "Tiru New! It is very good.",
        "how_to_sign": "LOW ZONE (Bottom): 1 Hand, Closed Fist (0 Fingers)",
        "zone": 2, "hands": 1, "fingers": 0
    },
    {
        "id": 20,
        "amharic": "ችግር የለም (Chigir Yelem)",
        "english": "No problem at all",
        "voice_script": "Chigir Yelem! There is no problem at all.",
        "how_to_sign": "LOW ZONE (Bottom): 1 Hand, 4 Fingers Open",
        "zone": 2, "hands": 1, "fingers": 4
    },
    {
        "id": 21,
        "amharic": "እሺ / ተስማምቻለሁ (Eshi)",
        "english": "Okay / Agreed",
        "voice_script": "Eshi! Okay, I agree.",
        "how_to_sign": "LOW ZONE (Bottom): 1 Hand, 3 Fingers Open",
        "zone": 2, "hands": 1, "fingers": 3
    },

    # --- GROUP D: TWO-HAND SIGNS (Both Hands Active: hands = 2) ---
    {
        "id": 22,
        "amharic": "እግዚአብሔር ይመስገን (Egziabher Yimesgen)",
        "english": "Thank God / Praise be to God",
        "voice_script": "Egziabher Yimesgen! Praise be to God, Thank God.",
        "how_to_sign": "TWO HANDS HIGH: Both Hands Raised High",
        "zone": 0, "hands": 2, "fingers": 5
    },
    {
        "id": 23,
        "amharic": "ደህና ነህ? / እንዴት ነህ? (Dehna Neh?)",
        "english": "How are you?",
        "voice_script": "Dehna Neh? Endet Neh? How are you doing today?",
        "how_to_sign": "TWO HANDS MID: Both Hands Open at Chest (5 Fingers)",
        "zone": 1, "hands": 2, "fingers": 5
    },
    {
        "id": 24,
        "amharic": "እባክህ / እባክዎ (Ebakih)",
        "english": "Please (Polite request)",
        "voice_script": "Ebakih! Please help me.",
        "how_to_sign": "TWO HANDS MID: Both Hands with 4 Fingers",
        "zone": 1, "hands": 2, "fingers": 4
    },
    {
        "id": 25,
        "amharic": "እርዳታ እፈልጋለሁ (Irdata Efeligalehu)",
        "english": "I need help",
        "voice_script": "Irdata Efeligalehu! I need assistance please.",
        "how_to_sign": "TWO HANDS MID: Both Hands with 1 Finger / Thumbs Up",
        "zone": 1, "hands": 2, "fingers": 1
    },
    {
        "id": 26,
        "amharic": "ስምህ ማን ነው? (Simih Man New?)",
        "english": "What is your name?",
        "voice_script": "Simih Man New? What is your name?",
        "how_to_sign": "TWO HANDS MID: Both Hands with 2 Fingers",
        "zone": 1, "hands": 2, "fingers": 2
    },
    {
        "id": 27,
        "amharic": "ቤተሰብ / ማህበረሰብ (Beteseb)",
        "english": "Family / Community",
        "voice_script": "Beteseb! Family and community.",
        "how_to_sign": "TWO HANDS MID: Both Hands with 3 Fingers",
        "zone": 1, "hands": 2, "fingers": 3
    },
    {
        "id": 28,
        "amharic": "ስራ / ፕሮጀክት (Sira / Project)",
        "english": "Work / STEM Project",
        "voice_script": "Sira! This is our STEM innovation project.",
        "how_to_sign": "TWO HANDS MID: Both Hands Closed Fists (0 Fingers)",
        "zone": 1, "hands": 2, "fingers": 0
    },
    {
        "id": 29,
        "amharic": "ደህና ሁን / ቻው (Dehna Hun)",
        "english": "Goodbye / See you later",
        "voice_script": "Dehna Hun! Goodbye, see you later.",
        "how_to_sign": "TWO HANDS LOW: Both Hands in Bottom Zone",
        "zone": 2, "hands": 2, "fingers": 5
    }
]

# The count alone is not enough: different one- or two-finger shapes must not
# be treated as the same phrase. Each count maps to the standard upright pose
# shown in the guide; the mid-zone "I am fine" entry also accepts thumbs-up.
FINGER_PATTERN_BY_COUNT = {
    0: (False, False, False, False, False),
    1: (False, True, False, False, False),
    2: (False, True, True, False, False),
    3: (False, True, True, True, False),
    4: (False, True, True, True, True),
    5: (True, True, True, True, True),
}
for _sign in SIGN_DATABASE:
    _sign["finger_patterns"] = [FINGER_PATTERN_BY_COUNT[_sign["fingers"]]]
    if _sign["id"] == 9:
        _sign["finger_patterns"].append((True, False, False, False, False))

# Static ASL fingerspelling shapes supported by the current landmark features.
# This is a small alphabet subset, not continuous ASL word or sentence recognition.
ASL_LETTERS = [
    {"id": 0, "letter": "B", "pattern": (False, True, True, True, True), "pose": "Four fingers up together, thumb folded across palm"},
    {"id": 1, "letter": "I", "pattern": (False, False, False, False, True), "pose": "Pinky up, other fingers closed"},
    {"id": 2, "letter": "L", "pattern": (True, True, False, False, False), "pose": "Thumb and index extended in an L"},
    {"id": 3, "letter": "V", "pattern": (False, True, True, False, False), "pose": "Index and middle extended and spread", "min_index_middle_spread": 0.32},
    {"id": 4, "letter": "W", "pattern": (False, True, True, True, False), "pose": "Index, middle, and ring extended"},
    {"id": 5, "letter": "Y", "pattern": (True, False, False, False, True), "pose": "Thumb and pinky extended"},
]


# =========================================================================================
# 2. 30-FILE VOICE GENERATOR & PLAYER (BUILDS ALL 30 AUDIO FILES AUTOMATICALLY!)
# =========================================================================================
class MultiFileUbuntuAudioEngine:
    """
    Builds Amharic speech from the Ethiopic-script phrases. It creates local WAV
    files with eSpeak NG and optionally caches gTTS MP3s in the background.
    """
    def __init__(self):
        self.tts_queue = queue.Queue()
        self.audio_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tts_cache")
        os.makedirs(self.audio_cache_dir, exist_ok=True)

        # Unmute Ubuntu speaker automatically
        try:
            subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "90%"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

        # Pre-generate all 30 distinct audio files right now!
        self.prebuild_all_30_audio_files()

        # Optional background thread to also cache high-quality gTTS MP3s for all 30 phrases
        if GTTS_AVAILABLE:
            threading.Thread(target=self._background_build_30_mp3s, daemon=True).start()

        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()

    def get_wav_path(self, sign_id):
        # Keep these separate from the old English cache so stale files cannot
        # override the corrected Amharic speech.
        return os.path.join(self.audio_cache_dir, f"am_sign_{sign_id+1:02d}.wav")

    def get_mp3_path(self, sign_id):
        return os.path.join(self.audio_cache_dir, f"am_sign_{sign_id+1:02d}.mp3")

    @staticmethod
    def get_amharic_text(item):
        # The display field includes romanization and sometimes alternatives;
        # speak only the first Ethiopic-script phrase.
        return item["amharic"].split(" (", 1)[0].split(" / ", 1)[0].strip()

    def prebuild_all_30_audio_files(self):
        """Creates Amharic WAV files (`am_sign_01.wav` .. `am_sign_30.wav`) on startup."""
        print("[AUDIO ENGINE] Building all 30 individual voice files in tts_cache/ ...")
        espeak_cmd = None
        for candidate in ["espeak-ng", "espeak"]:
            try:
                res = subprocess.run([candidate, "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if res.returncode == 0:
                    espeak_cmd = candidate
                    break
            except Exception:
                continue

        created_count = 0
        for item in SIGN_DATABASE:
            sid = item["id"]
            wav_path = self.get_wav_path(sid)
            script_text = self.get_amharic_text(item)

            if espeak_cmd:
                try:
                    subprocess.run(
                        [espeak_cmd, "-s", "145", "-p", "55", "-v", "am", "-w", wav_path, script_text],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    if os.path.exists(wav_path) and os.path.getsize(wav_path) > 200:
                        created_count += 1
                        continue
                except Exception:
                    pass

            # Do not create a tone pretending to be spoken language. Playback
            # will try the online Amharic MP3 or speech-dispatcher instead.

        print(f"[AUDIO ENGINE] Ready! {created_count}/30 distinct audio files saved in {self.audio_cache_dir}")

    def _background_build_30_mp3s(self):
        """If online, downloads all 30 Amharic MP3 files in the background."""
        for item in SIGN_DATABASE:
            sid = item["id"]
            mp3_path = self.get_mp3_path(sid)
            if not os.path.exists(mp3_path) or os.path.getsize(mp3_path) < 500:
                try:
                    tts = gTTS(text=self.get_amharic_text(item), lang="am")
                    tts.save(mp3_path)
                    time.sleep(0.25)
                except Exception:
                    break

    def speak_sign_by_id(self, sign_id):
        self.tts_queue.put(sign_id)

    @staticmethod
    def speak_english_text(text):
        def speak():
            for cmd in (["espeak-ng", "-v", "en", text], ["espeak", "-v", "en", text], ["spd-say", "-l", "en", text]):
                try:
                    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
                    if result.returncode == 0:
                        return
                except Exception:
                    continue
        threading.Thread(target=speak, daemon=True).start()

    def _tts_worker(self):
        while True:
            sign_id = self.tts_queue.get()
            if sign_id is None:
                break
            try:
                # Avoid backlog if many signs triggered rapidly
                while not self.tts_queue.empty():
                    sign_id = self.tts_queue.get_nowait()
                    self.tts_queue.task_done()

                mp3_path = self.get_mp3_path(sign_id)
                wav_path = self.get_wav_path(sign_id)
                phrase_text = self.get_amharic_text(SIGN_DATABASE[sign_id])

                played = False
                # 1. If the high-quality MP3 for THIS specific sign exists, play it
                if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 500:
                    played = self._play_file(mp3_path)

                # 2. Play the pre-built Amharic WAV file for this sign.
                if not played and os.path.exists(wav_path):
                    played = self._play_file(wav_path)

                # 3. Direct speech-dispatcher fallback
                if not played:
                    subprocess.run(
                        ["spd-say", "-l", "am", phrase_text],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
            except Exception as e:
                print(f"[AUDIO] Playback info: {e}")
            finally:
                self.tts_queue.task_done()

    @staticmethod
    def _play_file(filepath):
        players = [
            ["paplay", filepath],
            ["aplay", "-q", filepath],
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", filepath],
            ["mpg123", "-q", filepath],
            ["mpv", "--no-video", filepath]
        ]
        for cmd in players:
            try:
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=7)
                if res.returncode == 0:
                    return True
            except Exception:
                continue
        return False


# =========================================================================================
# 3. HYBRID HAND & FINGER DETECTOR (SKIN + BACKGROUND DIFFERENCE + 3 TARGET ZONES)
# =========================================================================================
class HybridHandDetector:
    """
    Combines:
      1. Face Masking (Haar Cascade) so your face is NEVER detected as a hand.
      2. Dual Segmentation: Adaptive YCrCb Skin Mask + Background Difference Mask (if you press 'B'
         to lock background, ANY hand held in front of the camera stands out 100% crystal clear!).
      3. 3 Interactive Zone Boxes on the Right & Left of the frame + Convexity Defect Finger Counting.
    """
    def __init__(self):
        # Some OpenCV builds (including the installed 5.x Python wheel) omit
        # the legacy Haar cascade API. Face masking is optional, so keep the
        # hand detector usable when that API is unavailable.
        self.face_cascade = None
        cascade_type = getattr(cv2, "CascadeClassifier", None)
        cascade_data = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if cascade_type is not None and cascade_data:
            try:
                cascade_path = os.path.join(cascade_data, "haarcascade_frontalface_default.xml")
                cascade = cascade_type(cascade_path)
                if not cascade.empty():
                    self.face_cascade = cascade
            except Exception:
                self.face_cascade = None
        if self.face_cascade is None:
            print("[VISION] Haar face masking unavailable in this OpenCV build; continuing without it.")
        self.ycrcb_low = np.array([0, 128, 70], dtype=np.uint8)
        self.ycrcb_high = np.array([255, 185, 140], dtype=np.uint8)
        self.bg_frame_gray = None
        self.last_motion_percent = 0.0
        self.hand_landmarker = None
        self.landmarker_error = ""
        self._load_hand_landmarker()

    def _load_hand_landmarker(self):
        if not MEDIAPIPE_AVAILABLE:
            self.landmarker_error = MEDIAPIPE_IMPORT_ERROR or "MediaPipe is not installed."
            print(f"[VISION] Real hand tracking unavailable: {self.landmarker_error}")
            return
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
        model_url = (
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task"
        )
        try:
            if not os.path.exists(model_path):
                print("[VISION] Downloading the hand landmark model...")
                with urllib.request.urlopen(model_url, timeout=30) as response, open(model_path, "wb") as model_file:
                    model_file.write(response.read())
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.65,
                min_hand_presence_confidence=0.60,
                min_tracking_confidence=0.60,
            )
            self.hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
            print("[VISION] MediaPipe hand landmarks ready (two hands, full frame).")
        except Exception as exc:
            self.hand_landmarker = None
            self.landmarker_error = str(exc)
            print(f"[VISION] Landmark detector unavailable: {exc}")

    def calibrate_skin(self, frame):
        h, w, _ = frame.shape
        # Ask the user to hold a palm near the center while calibrating. Hand
        # recognition itself still runs across the full frame.
        x1, y1 = int(w * 0.40), int(h * 0.35)
        x2, y2 = int(w * 0.60), int(h * 0.65)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return
        ycrcb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        med = np.median(ycrcb_roi.reshape(-1, 3), axis=0)
        cr, cb = int(med[1]), int(med[2])
        self.ycrcb_low = np.array([0, max(95, cr - 28), max(55, cb - 28)], dtype=np.uint8)
        self.ycrcb_high = np.array([255, min(215, cr + 28), min(165, cb + 28)], dtype=np.uint8)

    def capture_background(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.bg_frame_gray = cv2.GaussianBlur(gray, (7, 7), 0)

    def clear_background(self):
        self.bg_frame_gray = None

    @staticmethod
    def _detect_landmarks(hand_landmarker, frame, language_mode="Amharic Phrases"):
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = hand_landmarker.detect(mp_image)
        if not result.hand_landmarks:
            cv2.putText(frame, "NO HAND LANDMARKS", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            return None, None

        connections = (
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
        )
        hands = []
        def joint_angle(a, b, c):
            left = a - b
            right = c - b
            denom = np.linalg.norm(left) * np.linalg.norm(right)
            if denom < 1e-6:
                return 0.0
            cosine = np.clip(np.dot(left, right) / denom, -1.0, 1.0)
            return math.degrees(math.acos(cosine))

        for landmarks in result.hand_landmarks[:2]:
            points = np.array([[lm.x * w, lm.y * h] for lm in landmarks], dtype=np.float32)
            points_3d = np.array(
                [[lm.x * w, lm.y * h, lm.z * w] for lm in landmarks], dtype=np.float32
            )
            for start, end in connections:
                cv2.line(frame, tuple(points[start].astype(int)), tuple(points[end].astype(int)),
                         (74, 222, 128), 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(frame, tuple(point.astype(int)), 3, (250, 204, 21), -1, cv2.LINE_AA)

            x_min, y_min = np.min(points, axis=0).astype(int)
            x_max, y_max = np.max(points, axis=0).astype(int)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (56, 189, 248), 2)

            palm_width = np.linalg.norm(points[5] - points[17]) + 1e-6
            thumb_open = np.linalg.norm(points[4] - points[17]) / palm_width > 1.25
            finger_states = [thumb_open]
            for mcp, pip, dip in ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)):
                finger_states.append(joint_angle(points_3d[mcp], points_3d[pip], points_3d[dip]) > 150.0)
            finger_pattern = tuple(finger_states)
            finger_count = sum(finger_states)
            index_is_open = finger_states[1]
            if index_is_open and finger_count == 1:
                tip = tuple(points[8].astype(int))
                cv2.circle(frame, tip, 10, (0, 0, 255), 2)
                cv2.putText(frame, "POINT", (tip[0] + 8, max(18, tip[1] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 2)

            area = max(1, (x_max - x_min) * (y_max - y_min))
            palm_y = float(np.mean(points[[0, 5, 9, 13, 17], 1])) / h
            index_middle_spread = float(np.linalg.norm(points[8] - points[12]) / palm_width)
            hands.append((area, finger_pattern, palm_y, index_middle_spread))

        hands.sort(reverse=True)
        _, finger_pattern, norm_y, index_middle_spread = hands[0]
        fingers = sum(finger_pattern)
        if norm_y < 0.38:
            zone_idx = 0
        elif norm_y < 0.68:
            zone_idx = 1
        else:
            zone_idx = 2
        num_hands = len(hands)
        same_two_hand_pose = num_hands == 1 or hands[0][1] == hands[1][1]
        sign_id = HybridHandDetector.match_phrase(
            num_hands, zone_idx, finger_pattern, language_mode, index_middle_spread
        ) if same_two_hand_pose else None
        zone_names = ["HIGH ZONE", "MID ZONE", "LOW ZONE"]
        cv2.putText(frame, f"HANDS:{num_hands} | FINGERS:{fingers} | {''.join('1' if x else '0' for x in finger_pattern)} | {zone_names[zone_idx]}",
                    (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (74, 222, 128), 2)
        return sign_id, {"hands": num_hands, "fingers": fingers, "zone": zone_names[zone_idx], "pattern": finger_pattern}

    def detect(self, frame, language_mode="Amharic Phrases"):
        if self.hand_landmarker is not None:
            return self._detect_landmarks(self.hand_landmarker, frame, language_mode)
        cv2.putText(frame, "REAL HAND MODEL REQUIRED", (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        return None, None
        # The contour detector below is retained as reference code only. It
        # must not emit phrases because it generated false hand detections.
        h, w, _ = frame.shape
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        ycrcb = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(ycrcb, self.ycrcb_low, self.ycrcb_high)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (7, 7), 0)

        background_locked = self.bg_frame_gray is not None and self.bg_frame_gray.shape == gray_blur.shape
        if background_locked:
            diff = cv2.absdiff(self.bg_frame_gray, gray_blur)
            _, fg_mask = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)
            # Require both movement from the locked background and skin-like
            # pixels. This rejects most moving non-hand objects in full-frame mode.
            mask = cv2.bitwise_and(fg_mask, skin_mask) if self.face_cascade is None else cv2.bitwise_or(skin_mask, fg_mask)
        else:
            mask = skin_mask if self.face_cascade is not None else np.zeros_like(skin_mask)

        # Automatically mask out Face + Neck so face never interferes with hand detection!
        faces = ()
        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=5, minSize=(55, 55)
            )
        for (fx, fy, fw, fh) in faces:
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 140, 0), 2)
            cv2.putText(frame, "FACE MASKED", (fx, max(16, fy - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 140, 0), 1)
            # Black out face and neck region in mask
            mask[max(0, fy - 25):min(h, fy + int(fh * 1.45)),
                 max(0, fx - int(fw * 0.15)):min(w, fx + int(fw * 1.15))] = 0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        self.last_motion_percent = 100.0 * cv2.countNonZero(mask) / float(w * h)

        # Show live binary HAND MASK in top-right corner of webcam
        mask_preview = cv2.resize(mask, (130, 96))
        mask_bgr = cv2.cvtColor(mask_preview, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(mask_bgr, (0, 0), (129, 95), (56, 189, 248), 2)
        cv2.putText(mask_bgr, "HAND MASK", (16, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (74, 222, 128), 1)
        frame[8:104, w - 138:w - 8] = mask_bgr

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = (w * h) * 0.004
        max_area = (w * h) * 0.65
        hand_contours = [c for c in contours if min_area < cv2.contourArea(c) < max_area]

        if not hand_contours:
            return None, None

        hand_contours.sort(key=cv2.contourArea, reverse=True)
        active_hands = [hand_contours[0]]
        if len(hand_contours) >= 2 and cv2.contourArea(hand_contours[1]) > min_area * 1.15:
            active_hands.append(hand_contours[1])

        primary = active_hands[0]
        x, y, bw, bh = cv2.boundingRect(primary)

        # Wrist crop so forearm doesn't distort finger count
        wrist_cut_y = y + int(min(bh, bw * 1.4))
        pts_cropped = np.array([pt for pt in primary if pt[0][1] <= wrist_cut_y])
        if len(pts_cropped) > 8:
            primary_hand = pts_cropped
            x, y, bw, bh = cv2.boundingRect(primary_hand)
        else:
            primary_hand = primary

        cx, cy = x + bw // 2, y + bh // 2
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (56, 189, 248), 2)
        hull_pts = cv2.convexHull(primary_hand)
        cv2.drawContours(frame, [hull_pts], -1, (74, 222, 128), 2)
        cv2.circle(frame, (cx, cy), 7, (250, 204, 21), -1)

        # Count fingers using Convexity Defects
        hull_idx = cv2.convexHull(primary_hand, returnPoints=False)
        defect_gaps = 0
        if hull_idx is not None and len(hull_idx) > 3:
            try:
                defects = cv2.convexityDefects(primary_hand, hull_idx)
                if defects is not None:
                    for i in range(defects.shape[0]):
                        s, e, f, d = defects[i, 0]
                        start = tuple(primary_hand[s][0])
                        end = tuple(primary_hand[e][0])
                        far = tuple(primary_hand[f][0])

                        a = math.dist(end, start)
                        b = math.dist(far, start)
                        c = math.dist(end, far)
                        if b * c > 0:
                            angle = math.acos(max(-1.0, min(1.0, (b**2 + c**2 - a**2) / (2 * b * c))))
                            if angle <= math.radians(98) and (d / 256.0) > (bh * 0.12):
                                defect_gaps += 1
                                cv2.circle(frame, far, 6, (239, 68, 68), -1)
                                cv2.circle(frame, start, 6, (74, 222, 128), -1)
                                cv2.circle(frame, end, 6, (74, 222, 128), -1)
            except Exception:
                pass

        solidity = float(cv2.contourArea(primary_hand)) / (cv2.contourArea(hull_pts) + 1e-6)
        aspect = float(bh) / (bw + 1e-6)

        if defect_gaps >= 4:
            fingers = 5
        elif defect_gaps == 3:
            fingers = 4
        elif defect_gaps == 2:
            fingers = 3
        elif defect_gaps == 1:
            fingers = 2
        else:
            fingers = 0 if (solidity > 0.81 and aspect < 1.32) else 1

        if fingers == 1:
            hull_xy = hull_pts.reshape(-1, 2)
            point_tip = tuple(hull_xy[np.argmin(hull_xy[:, 1])])
            cv2.circle(frame, point_tip, 9, (0, 0, 255), 2)
            cv2.putText(frame, "POINT", (point_tip[0] + 8, max(18, point_tip[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 2)

        # Determine vertical zone (0 = HIGH, 1 = MID, 2 = LOW)
        norm_y = cy / float(h)
        if norm_y < 0.38:
            zone_idx = 0
        elif norm_y < 0.68:
            zone_idx = 1
        else:
            zone_idx = 2

        num_hands = len(active_hands)
        if num_hands >= 2:
            x2, y2, bw2, bh2 = cv2.boundingRect(active_hands[1])
            cv2.rectangle(frame, (x2, y2), (x2 + bw2, y2 + bh2), (56, 189, 248), 2)

        zone_names = ["HIGH ZONE", "MID ZONE", "LOW ZONE"]
        cv2.putText(
            frame,
            f"HANDS:{num_hands} | FINGERS:{fingers} | {zone_names[zone_idx]}",
            (max(10, x - 5), max(24, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (74, 222, 128),
            2
        )

        # Match to one of our 30 phrases
        sign_id = self.match_phrase(num_hands, zone_idx, fingers)
        return sign_id, {
            "hands": num_hands,
            "fingers": fingers,
            "zone": zone_names[zone_idx]
        }

    @staticmethod
    def match_phrase(num_hands, zone_idx, finger_pattern, language_mode="Amharic Phrases", index_middle_spread=0.0):
        if language_mode == "ASL Letters":
            if num_hands != 1:
                return None
            matches = [
                item for item in ASL_LETTERS
                if item["pattern"] == finger_pattern
                and index_middle_spread >= item.get("min_index_middle_spread", 0.0)
            ]
            return matches[0]["id"] if len(matches) == 1 else None

        # These three measurements do not uniquely identify every entry in the
        # phrase list. Only report a phrase when the observed combination maps
        # to exactly one entry; otherwise speaking a guessed phrase is unsafe.
        matches = [
            item for item in SIGN_DATABASE
            if item["hands"] == num_hands
            and item["zone"] == zone_idx
            and finger_pattern in item["finger_patterns"]
        ]
        if len(matches) == 1:
            return matches[0]["id"]
        return None


# =========================================================================================
# 4. MAIN UBUNTU DESKTOP GUI APPLICATION
# =========================================================================================
class EthioSignBridgeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ETHIO-SIGN BRIDGE v4.0 | 30-Voice Pre-Built Sign Language & Speech Translator")
        self.root.geometry("1380x840")
        self.root.configure(bg="#0F172A")

        self.audio_engine = MultiFileUbuntuAudioEngine()
        self.hand_detector = HybridHandDetector()

        self.camera_running = False
        self.cap = None
        self.prediction_history = deque(maxlen=5)
        self.no_detection_frames = 0
        self.last_spoken_id = None
        self.last_spoken_time = 0.0
        self.speech_cooldown = 2.8
        self.auto_speak_var = tk.BooleanVar(value=True)
        self.voice_lang_var = tk.StringVar(value="Amharic (am-ET)")
        self.sign_language_var = tk.StringVar(value="Amharic Phrases")
        self.current_sign_language = "Amharic Phrases"
        self.is_listening = False
        self.last_frame = None

        self._build_ui()
        self.start_camera()
        self.root.bind("<Key>", self.on_hotkey_press)

    def _build_ui(self):
        header = tk.Frame(self.root, bg="#1E293B", height=68)
        header.pack(fill=tk.X, padx=10, pady=(8, 4))

        tk.Label(
            header,
            text="ETHIO-SIGN BRIDGE v4.0 (30 Distinct Pre-Built Audio Files Ready!)",
            font=("Ubuntu", 14, "bold"),
            fg="#38BDF8",
            bg="#1E293B"
        ).pack(side=tk.LEFT, padx=12, pady=12)

        tk.Button(
            header,
            text="🔊 TEST VOICE",
            command=self.test_speaker_now,
            bg="#F59E0B",
            fg="#0F172A",
            font=("Ubuntu", 10, "bold"),
            padx=10,
            pady=5
        ).pack(side=tk.RIGHT, padx=8, pady=10)

        tk.Button(
            header,
            text="✋ CALIBRATE HAND (Press 'C')",
            command=self.calibrate_hand_now,
            bg="#10B981",
            fg="#0F172A",
            font=("Ubuntu", 10, "bold"),
            padx=10,
            pady=5
        ).pack(side=tk.RIGHT, padx=6, pady=10)

        tk.Button(
            header,
            text="📷 LOCK BACKGROUND (Press 'B')",
            command=self.lock_background_now,
            bg="#38BDF8",
            fg="#0F172A",
            font=("Ubuntu", 10, "bold"),
            padx=10,
            pady=5
        ).pack(side=tk.RIGHT, padx=6, pady=10)

        tk.Button(
            header,
            text="✖ CLEAR BACKGROUND",
            command=self.clear_background_now,
            bg="#64748B",
            fg="white",
            font=("Ubuntu", 10, "bold"),
            padx=10,
            pady=5
        ).pack(side=tk.RIGHT, padx=6, pady=10)

        main_frame = tk.Frame(self.root, bg="#0F172A")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)

        left_panel = tk.Frame(main_frame, bg="#1E293B", bd=2, relief=tk.RIDGE)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        cam_header = tk.Frame(left_panel, bg="#1E293B")
        cam_header.pack(fill=tk.X, padx=10, pady=6)

        tk.Label(
            cam_header,
            text="1. DEAF -> HEARING (Camera Sign to 30 Voice Files)",
            font=("Ubuntu", 12, "bold"),
            fg="#F8FAFC",
            bg="#1E293B"
        ).pack(side=tk.LEFT)

        tk.Checkbutton(
            cam_header,
            text="Auto-Speak Detected Sign",
            variable=self.auto_speak_var,
            font=("Ubuntu", 10, "bold"),
            fg="#4ADE80",
            bg="#1E293B",
            selectcolor="#0F172A"
        ).pack(side=tk.RIGHT)

        self.video_label = tk.Label(left_panel, bg="#000000", width=640, height=450)
        self.video_label.pack(padx=10, pady=4, fill=tk.BOTH, expand=True)

        sign_card = tk.Frame(left_panel, bg="#0F172A", padx=12, pady=10)
        sign_card.pack(fill=tk.X, padx=10, pady=8)

        self.detected_amharic_var = tk.StringVar(value="ሰላም (Selam)")
        self.detected_english_var = tk.StringVar(value="Amharic voice files are generated in tts_cache/.")
        if self.hand_detector.hand_landmarker is not None:
            initial_tip = "MediaPipe hand tracking is ready. Show your hand anywhere in the frame; background lock is optional."
        else:
            initial_tip = "Real hand tracking is unavailable. Run this app with the project .venv Python and its model file."
        self.confidence_var = tk.StringVar(value=initial_tip)

        tk.Label(
            sign_card,
            textvariable=self.detected_amharic_var,
            font=("Ubuntu", 20, "bold"),
            fg="#4ADE80",
            bg="#0F172A"
        ).pack(anchor="w")

        tk.Label(
            sign_card,
            textvariable=self.detected_english_var,
            font=("Ubuntu", 12),
            fg="#E2E8F0",
            bg="#0F172A"
        ).pack(anchor="w", pady=(2, 4))

        bottom_bar = tk.Frame(sign_card, bg="#0F172A")
        bottom_bar.pack(fill=tk.X)

        tk.Label(
            bottom_bar,
            textvariable=self.confidence_var,
            font=("Ubuntu Mono", 10),
            fg="#38BDF8",
            bg="#0F172A"
        ).pack(side=tk.LEFT)

        tk.Button(
            bottom_bar,
            text="🔊 Speak Current Sign",
            command=self.manual_speak_current,
            bg="#0284C7",
            fg="white",
            font=("Ubuntu", 10, "bold"),
            padx=10,
            pady=4
        ).pack(side=tk.RIGHT)

        right_panel = tk.Frame(main_frame, bg="#1E293B", width=580, bd=2, relief=tk.RIDGE)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(6, 0))
        right_panel.pack_propagate(False)

        stt_frame = tk.Frame(right_panel, bg="#1E293B", padx=12, pady=8)
        stt_frame.pack(fill=tk.X)

        tk.Label(
            stt_frame,
            text="2. HEARING -> DEAF (Microphone Voice to Screen Text)",
            font=("Ubuntu", 12, "bold"),
            fg="#F8FAFC",
            bg="#1E293B"
        ).pack(anchor="w")

        mic_controls = tk.Frame(stt_frame, bg="#1E293B", pady=6)
        mic_controls.pack(fill=tk.X)

        tk.Label(mic_controls, text="Language:", fg="#CBD5E1", bg="#1E293B", font=("Ubuntu", 10)).pack(side=tk.LEFT)
        lang_menu = ttk.Combobox(
            mic_controls,
            textvariable=self.voice_lang_var,
            values=["Amharic (am-ET)", "English (en-US)"],
            state="readonly",
            width=16
        )
        lang_menu.pack(side=tk.LEFT, padx=6)

        self.mic_btn = tk.Button(
            mic_controls,
            text="🎤 Speak Into Mic (Listen)",
            command=self.listen_microphone_once,
            bg="#16A34A",
            fg="white",
            font=("Ubuntu", 10, "bold"),
            padx=10,
            pady=4
        )
        self.mic_btn.pack(side=tk.LEFT, padx=4)

        quick_frame = tk.Frame(stt_frame, bg="#1E293B")
        quick_frame.pack(fill=tk.X, pady=(4, 6))
        tk.Label(quick_frame, text="Type/Send to Deaf User:", fg="#94A3B8", bg="#1E293B", font=("Ubuntu", 9)).pack(side=tk.LEFT)
        self.manual_speech_entry = tk.Entry(quick_frame, font=("Ubuntu", 11), bg="#0F172A", fg="white", insertbackground="white")
        self.manual_speech_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.manual_speech_entry.insert(0, "ደህና ነህ? (How are you?)")
        tk.Button(
            quick_frame,
            text="Show on Screen",
            command=self.simulate_speech_input,
            bg="#475569",
            fg="white",
            font=("Ubuntu", 9, "bold")
        ).pack(side=tk.RIGHT)

        self.stt_display = tk.Text(
            stt_frame,
            height=3,
            font=("Ubuntu", 15, "bold"),
            bg="#0F172A",
            fg="#FACC15",
            wrap=tk.WORD,
            padx=10,
            pady=6
        )
        self.stt_display.pack(fill=tk.X, pady=4)
        self.stt_display.insert(tk.END, "🎤 [Hearing Person's Spoken Words Appear Here]\nደህና ነህ? (How are you?)")

        guide_frame = tk.Frame(right_panel, bg="#1E293B", padx=12, pady=4)
        guide_frame.pack(fill=tk.BOTH, expand=True)

        catalog_header = tk.Frame(guide_frame, bg="#1E293B")
        catalog_header.pack(fill=tk.X)
        self.catalog_title = tk.Label(
            catalog_header, text="Amharic phrases", font=("Ubuntu", 11, "bold"),
            fg="#38BDF8", bg="#1E293B"
        )
        self.catalog_title.pack(side=tk.LEFT)
        tk.Label(catalog_header, text="Recognition:", fg="#CBD5E1", bg="#1E293B").pack(side=tk.RIGHT, padx=(4, 0))
        self.sign_language_menu = ttk.Combobox(
            catalog_header, textvariable=self.sign_language_var,
            values=["Amharic Phrases", "ASL Letters"], state="readonly", width=17
        )
        self.sign_language_menu.pack(side=tk.RIGHT)
        self.sign_language_menu.bind("<<ComboboxSelected>>", self.on_language_mode_changed)

        cols = ("ID", "Amharic", "English", "AudioFile")
        self.tree = ttk.Treeview(guide_frame, columns=cols, show="headings", height=15)
        self.tree.heading("ID", text="#")
        self.tree.heading("Amharic", text="Amharic Phrase")
        self.tree.heading("English", text="English Meaning")
        self.tree.heading("AudioFile", text="Pose / Audio")

        self.tree.column("ID", width=32, anchor="center")
        self.tree.column("Amharic", width=145, anchor="w")
        self.tree.column("English", width=130, anchor="w")
        self.tree.column("AudioFile", width=235, anchor="w")

        scrollbar = ttk.Scrollbar(guide_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscroll=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=6)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=6)

        self._populate_phrase_table()

        self.tree.bind("<<TreeviewSelect>>", self.on_table_row_clicked)

    def _populate_phrase_table(self):
        for row in self.tree.get_children():
            self.tree.delete(row)
        if self.sign_language_var.get() == "ASL Letters":
            self.catalog_title.configure(text="ASL static fingerspelling letters")
            self.tree.heading("Amharic", text="Letter")
            self.tree.heading("English", text="Type")
            self.tree.heading("AudioFile", text="ASL Handshape")
            for item in ASL_LETTERS:
                self.tree.insert("", tk.END, values=(item["id"] + 1, item["letter"], "Fingerspelling", item["pose"]))
        else:
            self.catalog_title.configure(text="Amharic phrases")
            self.tree.heading("Amharic", text="Amharic Phrase")
            self.tree.heading("English", text="English Meaning")
            self.tree.heading("AudioFile", text="Pose / Audio")
            for item in SIGN_DATABASE:
                sid = item["id"]
                self.tree.insert(
                    "", tk.END,
                    values=(sid + 1, item["amharic"], item["english"],
                            f"[am_sign_{sid+1:02d}.wav] {item['how_to_sign']}")
                )

    def on_language_mode_changed(self, event=None):
        self.current_sign_language = self.sign_language_var.get()
        self.prediction_history.clear()
        self.last_spoken_id = None
        self._populate_phrase_table()
        self.confidence_var.set(
            "ASL mode: hold one supported static letter handshape in frame."
            if self.current_sign_language == "ASL Letters"
            else "Amharic phrase mode selected."
        )

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            # Smaller frames reduce segmentation and UI conversion cost. A
            # one-frame buffer prevents processing an old queued camera image.
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.camera_running = True
        self.current_sign_item = SIGN_DATABASE[0]
        self.update_camera_frame()

    def calibrate_hand_now(self):
        if self.hand_detector.hand_landmarker is not None:
            self.confidence_var.set("MediaPipe tracks hand landmarks automatically; color calibration is not needed.")
            return
        self.confidence_var.set("Real hand model unavailable. Run the app with .venv/bin/python.")

    def lock_background_now(self):
        if self.hand_detector.hand_landmarker is not None:
            self.confidence_var.set("MediaPipe tracks hands across the full frame; background lock is optional.")
            return
        self.confidence_var.set("Real hand model unavailable. Run the app with .venv/bin/python.")

    def clear_background_now(self):
        if self.hand_detector.hand_landmarker is not None:
            self.confidence_var.set("MediaPipe tracks hands across the full frame; background clear is optional.")
            return
        self.confidence_var.set("Real hand model unavailable. Run the app with .venv/bin/python.")

    def test_speaker_now(self):
        self.audio_engine.speak_sign_by_id(0)
        self.confidence_var.set("🔊 Playing the Amharic phrase for Selam...")

    def update_camera_frame(self):
        if not self.camera_running:
            return

        ret, frame = (False, None)
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()

        if not ret or frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:] = (30, 41, 59)
            cv2.putText(frame, "WEBCAM FEED READY", (180, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (56, 189, 248), 2)
        else:
            frame = cv2.flip(frame, 1)
            self.last_frame = frame.copy()
            h, w, _ = frame.shape

            # Process the unannotated camera image. Background subtraction is
            # calibrated from this clean image, so UI lines/text must not enter
            # the foreground mask.
            language_mode = self.sign_language_var.get()
            sign_id, info = self.hand_detector.detect(frame, language_mode)

            y_high = int(h * 0.38)
            y_mid = int(h * 0.68)
            cv2.line(frame, (0, y_high), (w, y_high), (100, 116, 139), 1)
            cv2.line(frame, (0, y_mid), (w, y_mid), (100, 116, 139), 1)

            cv2.putText(frame, "HIGH ZONE", (10, y_high - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (56, 189, 248), 1)
            cv2.putText(frame, "MID ZONE", (10, y_mid - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (74, 222, 128), 1)
            cv2.putText(frame, "LOW ZONE", (10, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (250, 204, 21), 1)

            cv2.putText(frame, "FULL FRAME HAND DETECTION", (w - 255, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (16, 185, 129), 1)

            if info is not None:
                self.no_detection_frames = 0
                if sign_id is None:
                    self.prediction_history.clear()
                    pattern_text = "".join("1" if finger else "0" for finger in info["pattern"])
                    self.detected_english_var.set("Hand found, but this finger pattern has no phrase mapping.")
                    self.confidence_var.set(
                        f"Unmapped pose | Hands:{info['hands']} | Fingers:{info['fingers']} "
                        f"| Pattern:{pattern_text} | {info['zone']}"
                    )
                else:
                    self.prediction_history.append(sign_id)
                    most_common_id, count = Counter(self.prediction_history).most_common(1)[0]
                    if count >= 3:
                        catalog = ASL_LETTERS if language_mode == "ASL Letters" else SIGN_DATABASE
                        matched = catalog[most_common_id]
                        self.current_sign_item = matched
                        self.current_sign_language = language_mode
                        if language_mode == "ASL Letters":
                            self.detected_amharic_var.set(f"ASL letter {matched['letter']}")
                            self.detected_english_var.set(matched["pose"])
                        else:
                            self.detected_amharic_var.set(matched["amharic"])
                            self.detected_english_var.set(
                                f"{matched['english']}  —  [Playing: am_sign_{most_common_id+1:02d}.wav]"
                            )
                        self.confidence_var.set(
                            f"DETECTED -> Sign #{most_common_id+1:02d} | Hands:{info['hands']} | "
                            f"Fingers:{info['fingers']} | Pattern:{''.join('1' if x else '0' for x in info['pattern'])} "
                            f"| {info['zone']}"
                        )

                        now = time.time()
                        if self.auto_speak_var.get() and (
                            most_common_id != self.last_spoken_id or (now - self.last_spoken_time) > self.speech_cooldown
                        ):
                            self.last_spoken_id = most_common_id
                            self.last_spoken_time = now
                            if language_mode == "ASL Letters":
                                self.audio_engine.speak_english_text(matched["letter"])
                            else:
                                self.audio_engine.speak_sign_by_id(most_common_id)
            else:
                # Ignore a few missed frames so the result stays stable while
                # the hand moves. Clear stale results after a short dropout.
                self.no_detection_frames += 1
                if self.no_detection_frames >= 5:
                    self.prediction_history.clear()
                    if self.hand_detector.hand_landmarker is None:
                        self.detected_english_var.set("Hand detector is not initialized; no phrases will be guessed.")
                        self.confidence_var.set("Run with .venv/bin/python and ensure hand_landmarker.task is present.")
                    else:
                        self.detected_english_var.set("No hand landmarks found in the camera frame.")
                        self.confidence_var.set("Show your full hand clearly in the frame with good lighting.")

        rgb_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(rgb_display)
        img_tk = ImageTk.PhotoImage(image=img_pil)
        self.video_label.imgtk = img_tk
        self.video_label.configure(image=img_tk)

        self.root.after(25, self.update_camera_frame)

    def on_hotkey_press(self, event):
        if self.root.focus_get() == self.manual_speech_entry:
            return
        ch = event.char.lower()
        if ch == "c":
            self.calibrate_hand_now()
        elif ch == "b":
            self.lock_background_now()
        elif ch in "123456789":
            self._trigger_sign_by_index(int(ch) - 1)
        elif ch == "0":
            self._trigger_sign_by_index(9)

    def _trigger_sign_by_index(self, sign_idx):
        language_mode = self.sign_language_var.get()
        catalog = ASL_LETTERS if language_mode == "ASL Letters" else SIGN_DATABASE
        matched = catalog[sign_idx]
        self.current_sign_item = matched
        self.current_sign_language = language_mode
        if language_mode == "ASL Letters":
            self.detected_amharic_var.set(f"ASL letter {matched['letter']}")
            self.detected_english_var.set(matched["pose"])
            self.confidence_var.set(f"🔊 Speaking ASL fingerspelled letter {matched['letter']}")
            self.audio_engine.speak_english_text(matched["letter"])
        else:
            self.detected_amharic_var.set(matched["amharic"])
            self.detected_english_var.set(
                f"{matched['english']}  —  [Audio File: am_sign_{sign_idx+1:02d}.wav | {matched['how_to_sign']}]"
            )
            self.confidence_var.set(
                f"🔊 Speaking Sign #{sign_idx+1:02d} in Amharic: \"{self.audio_engine.get_amharic_text(matched)}\""
            )
            self.audio_engine.speak_sign_by_id(sign_idx)

    def on_table_row_clicked(self, event):
        selected = self.tree.selection()
        if not selected:
            return
        values = self.tree.item(selected[0], "values")
        sign_idx = int(values[0]) - 1
        self._trigger_sign_by_index(sign_idx)

    def manual_speak_current(self):
        if hasattr(self, "current_sign_item") and self.current_sign_item:
            if self.current_sign_language == "ASL Letters":
                self.audio_engine.speak_english_text(self.current_sign_item["letter"])
            else:
                self.audio_engine.speak_sign_by_id(self.current_sign_item["id"])

    def simulate_speech_input(self):
        txt = self.manual_speech_entry.get().strip()
        if txt:
            self.stt_display.delete("1.0", tk.END)
            self.stt_display.insert(tk.END, f"🗣️ የተነገረው ቃል (Spoken to Deaf User):\n{txt}")

    def listen_microphone_once(self):
        if self.is_listening:
            return
        if not SR_AVAILABLE:
            messagebox.showinfo(
                "Microphone Module",
                "Install SpeechRecognition (`pip install --break-system-packages SpeechRecognition`) or use the text box below!"
            )
            return

        self.is_listening = True
        self.mic_btn.configure(text="🔴 Listening... Speak Now!", bg="#DC2626")
        threading.Thread(target=self._record_and_transcribe, daemon=True).start()

    def _record_and_transcribe(self):
        recognizer = sr.Recognizer()
        lang_choice = "am-ET" if "Amharic" in self.voice_lang_var.get() else "en-US"
        try:
            with sr.Microphone() as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.4)
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=6)
            text = recognizer.recognize_google(audio, language=lang_choice)
            self.root.after(0, self._update_stt_box, f"🗣️ የተነገረው (Spoken [{lang_choice}]):\n{text}")
        except Exception as e:
            self.root.after(
                0,
                self._update_stt_box,
                f"⚠️ Mic Notice: Could not hear clearly or offline ({e}).\nTip: Use the Quick Speech input box above during noisy hall demos!"
            )
        finally:
            self.root.after(0, self._reset_mic_btn)

    def _update_stt_box(self, message):
        self.stt_display.delete("1.0", tk.END)
        self.stt_display.insert(tk.END, message)

    def _reset_mic_btn(self):
        self.is_listening = False
        self.mic_btn.configure(text="🎤 Speak Into Mic (Listen)", bg="#16A34A")

    def on_closing(self):
        self.camera_running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        if self.hand_detector.hand_landmarker is not None:
            self.hand_detector.hand_landmarker.close()
        self.root.destroy()


if __name__ == "__main__":
    if not TKINTER_AVAILABLE:
        print("Run: sudo apt-get install -y python3-tk python3-pil.imagetk")
        sys.exit(1)
    root = tk.Tk()
    app = EthioSignBridgeApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
