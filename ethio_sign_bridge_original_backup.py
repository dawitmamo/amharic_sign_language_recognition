#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================
ETHIO-SIGN BRIDGE: AI TWO-WAY SIGN LANGUAGE & SPEECH COMMUNICATION SYSTEM
Addis Ababa National STEM Centers Competition Prototype (Ubuntu Linux Desktop Edition)
=========================================================================================
Author: Grade 11 STEM Innovator
Target OS: Ubuntu Linux (20.04 / 22.04 / 24.04 LTS)
Architecture:
  1. Vision Pipeline: Google MediaPipe Hands & Upper-Body Pose (21 3D Hand Landmarks x 2 + Pose)
  2. Feature Extractor: Scale-Invariant 18-Dimensional Kinematic & Geometric Feature Vector
     (5 Finger Curl Ratios, Hand Elevation Zone, Two-Hand Proximity, Orientation, Spread)
  3. Recognition: prototype Amharic handshape matcher and real-keypoint
     sequence matching for five US English phrases.
  4. Audio Pipeline (Deaf -> Hearing): Windows SAPI transliteration fallback,
     with optional gTTS/pyttsx3/espeak-ng speech support.
  5. Speech Pipeline (Hearing -> Deaf): Real-time Microphone Speech-to-Text (Amharic 'am-ET' & English 'en-US')
=========================================================================================
"""

import os
import sys
import time
import math
import queue
import pickle
import threading
import subprocess
import re
import json
from collections import deque, Counter
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import cv2
from PIL import Image, ImageTk, ImageDraw, ImageFont

# Machine Learning (Scikit-Learn) for Pre-Trained Model & Scientific Evaluation
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, confusion_matrix
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# MediaPipe Vision Engine
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False


class MediaPipeHandsAdapter:
    """Expose MediaPipe Tasks landmarks through the legacy Hands interface."""
    HAND_CONNECTIONS = (
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
        (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
    )

    def __init__(self):
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"MediaPipe model file not found: {model_path}")
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.50,
            min_hand_presence_confidence=0.50,
            min_tracking_confidence=0.50,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def process(self, rgb_frame):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = max(time.monotonic_ns() // 1_000_000, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self.detector.detect_for_video(image, timestamp_ms)
        hands = [SimpleNamespace(landmark=landmarks) for landmarks in result.hand_landmarks]
        return SimpleNamespace(multi_hand_landmarks=hands)

    def close(self):
        self.detector.close()


class MediaPipeDrawingAdapter:
    @staticmethod
    def draw_landmarks(frame, hand_landmarks, connections):
        height, width = frame.shape[:2]
        points = [
            (int(landmark.x * width), int(landmark.y * height))
            for landmark in hand_landmarks.landmark
        ]
        for start, end in connections:
            cv2.line(frame, points[start], points[end], (74, 222, 128), 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 3, (250, 204, 21), -1, cv2.LINE_AA)

# Speech Recognition (Hearing -> Deaf)
try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except ImportError:
    SR_AVAILABLE = False

# Offline Text-to-Speech
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

# Online/Cached Amharic & English TTS
try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False


# =========================================================================================
# 1. THE 30 PRE-TRAINED EVERYDAY EXPRESSIONS LIBRARY (AMHARIC + ENGLISH + HOW TO SIGN)
# =========================================================================================
# Feature Vector Definition (10 core interpretable biomechanical parameters):
#   [T, I, M, R, P] -> Finger states for Dominant Hand: 1.0 = Extended/Open, 0.0 = Curled/Closed
#   zone            -> Vertical height of hand relative to body:
#                      0.0 = High (Head / Forehead / Temple level)
#                      0.5 = Mid (Chin / Mouth / Upper Chest level)
#                      1.0 = Low (Mid-Chest / Stomach / Neutral level)
#   two_hands       -> 0.0 = Single hand sign, 1.0 = Both hands active in frame
#   hand_dist       -> If two_hands=1.0: 0.2 = Hands touching/close, 0.8 = Hands apart/wide
#   motion_energy   -> 0.0 = Static pose, 1.0 = Active wave/movement
#   palm_up         -> 1.0 = Upright/Standard, 0.0 = Horizontal/Sideways

SIGN_DATABASE = [
    # --- GROUP A: ONE-HAND HIGH ZONE (Near Forehead / Head / Temple: zone = 0.0) ---
    {
        "id": 0,
        "amharic": "ሰላም (Selam)",
        "english": "Hello and Peace",
        "phonetic": "Selam",
        "how_to_sign": "Raise 1 OPEN hand (all 5 fingers open) high near your forehead/temple like a salute.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 1,
        "amharic": "አውቃለሁ (Awkalehu)",
        "english": "I know / I understand",
        "phonetic": "Awkalehu",
        "how_to_sign": "Raise 1 hand near your forehead with ONLY your INDEX finger pointing (other fingers closed).",
        "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 2,
        "amharic": "አላውቅም (Alawkim)",
        "english": "I don't know",
        "phonetic": "Alawkim",
        "how_to_sign": "Raise 1 hand near your forehead with INDEX + MIDDLE fingers open (V-shape).",
        "features": [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 3,
        "amharic": "አዎ (Awo)",
        "english": "Yes and Correct",
        "phonetic": "Awo",
        "how_to_sign": "Hold 1 closed FIST (all fingers curled) high at head/temple level.",
        "features": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 4,
        "amharic": "አይደለም (Aydelem)",
        "english": "No, Not correct",
        "phonetic": "Aydelem",
        "how_to_sign": "Hold 1 hand high at head level with THUMB + INDEX open (L-shape).",
        "features": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 5,
        "amharic": "ትምህርት ቤት (Timhirt Bet)",
        "english": "School or University",
        "phonetic": "Timhirt Bet",
        "how_to_sign": "Hold 1 hand high near temple with 3 fingers open (Index, Middle, Ring).",
        "features": [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 6,
        "amharic": "ጥያቄ አለኝ (Tiyake Alegn)",
        "english": "I have a question",
        "phonetic": "Tiyake Alegn",
        "how_to_sign": "Hold 1 hand high with 4 fingers open (Thumb folded in).",
        "features": [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 7,
        "amharic": "ስልክ ቁጥር (Silk Kutir)",
        "english": "Phone Number or Call me",
        "phonetic": "Silk Kutir",
        "how_to_sign": "Hold 1 hand near ear/head with THUMB + PINKY open ('Call me' Y-shape).",
        "features": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 1.0]
    },

    # --- GROUP B: ONE-HAND MID ZONE (Mouth / Chin / Shoulder Level: zone = 0.5) ---
    {
        "id": 8,
        "amharic": "አመሰግናለሁ (Ameseginalehu)",
        "english": "Thank you very much",
        "phonetic": "Ameseginalehu",
        "how_to_sign": "Hold 1 OPEN hand (all 5 fingers extended) at chin/mouth level.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 9,
        "amharic": "ደህና ነኝ (Dehna Negn)",
        "english": "I am fine and Doing well",
        "phonetic": "Dehna Negn",
        "how_to_sign": "Show 1 THUMBS UP (only Thumb extended, others closed) at chest/chin level.",
        "features": [1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 10,
        "amharic": "እኔ (Ene)",
        "english": "I , Me",
        "phonetic": "Ene",
        "how_to_sign": "Hold 1 hand at chest/chin level with ONLY INDEX finger extended.",
        "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 11,
        "amharic": "እይ / ተመልከት (Temelket)",
        "english": "Look or See",
        "phonetic": "Temelket",
        "how_to_sign": "Hold 1 hand at chin/mouth level with INDEX + MIDDLE fingers open (Peace/V sign).",
        "features": [0.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 12,
        "amharic": "ውሃ እፈልጋለሁ (Wiha Efeligalehu)",
        "english": "I want water",
        "phonetic": "Wiha Efeligalehu",
        "how_to_sign": "Hold 1 hand at chin/mouth level with 3 fingers open ('W' sign for Water).",
        "features": [0.0, 1.0, 1.0, 1.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 13,
        "amharic": "ይቅርታ (Yikirta)",
        "english": "Excuse me , Sorry",
        "phonetic": "Yikirta",
        "how_to_sign": "Place 1 closed FIST over your upper chest/neck level.",
        "features": [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 14,
        "amharic": "እወድሃለሁ / ክብር (Ewedihalehu)",
        "english": "I love you or Respect",
        "phonetic": "Ewedihalehu",
        "how_to_sign": "Hold 1 hand at chest/chin level with THUMB + INDEX + PINKY open (ILY sign).",
        "features": [1.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 15,
        "amharic": "ምግብ / መብላት (Migib)",
        "english": "Food or To eat",
        "phonetic": "Migib",
        "how_to_sign": "Hold 1 hand at mouth/chin level with THUMB + INDEX open (L-shape).",
        "features": [1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0]
    },

    # --- GROUP C: ONE-HAND LOW ZONE (Lower Chest / Stomach Level: zone = 1.0) ---
    {
        "id": 16,
        "amharic": "ቁም / ጠብቅ (Koum / Tebik)",
        "english": "Please wait or Stop",
        "phonetic": "Tebik",
        "how_to_sign": "Hold 1 OPEN palm (all 5 fingers open) low at lower-chest/stomach level.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 17,
        "amharic": "አንድ ደቂቃ (And Dekika)",
        "english": "One minute please",
        "phonetic": "And Dekika",
        "how_to_sign": "Hold 1 hand low with ONLY INDEX finger up.",
        "features": [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 18,
        "amharic": "አብረን እንሂድ (Abren Enhid)",
        "english": "Let's go together",
        "phonetic": "Abren Enhid",
        "how_to_sign": "Hold 1 hand low with INDEX + MIDDLE fingers open.",
        "features": [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 19,
        "amharic": "ጥሩ ነው (Tiru New)",
        "english": "It is good or Great",
        "phonetic": "Tiru New",
        "how_to_sign": "Hold 1 THUMBS UP low at stomach/lower-chest level.",
        "features": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 20,
        "amharic": "ችግር የለም (Chigir Yelem)",
        "english": "No problem at all",
        "phonetic": "Chigir Yelem",
        "how_to_sign": "Hold 1 hand low with 4 fingers open (Thumb curled).",
        "features": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 21,
        "amharic": "እሺ / ተስማምቻለሁ (Eshi)",
        "english": "Okay, Agreed",
        "phonetic": "Eshi",
        "how_to_sign": "Hold 1 hand low with ONLY PINKY finger extended (or Pinky + Thumb).",
        "features": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.5, 0.0, 1.0]
    },

    # --- GROUP D: TWO-HAND SIGNS (Both Hands Visible: two_hands = 1.0) ---
    {
        "id": 22,
        "amharic": "እግዚአብሔር ይመስገን (Egziabher Yimesgen)",
        "english": "Thank God , Praise be to God",
        "phonetic": "Egziabher Yimesgen",
        "how_to_sign": "Raise BOTH OPEN hands (5 fingers open) HIGH above shoulder/head level.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.7, 0.0, 1.0]
    },
    {
        "id": 23,
        "amharic": "ደህና ነህ? / እንዴት ነህ? (Dehna Neh?)",
        "english": "How are you?",
        "phonetic": "Dehna Neh",
        "how_to_sign": "Hold BOTH OPEN hands (5 fingers open) at MID-CHEST level, slightly apart.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.7, 0.0, 1.0]
    },
    {
        "id": 24,
        "amharic": "እባክህ / እባክዎ (Ebakih)",
        "english": "Please (Polite request)",
        "phonetic": "Ebakih",
        "how_to_sign": "Bring BOTH OPEN hands TOGETHER (palms touching/close) at chest level.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.2, 0.0, 1.0]
    },
    {
        "id": 25,
        "amharic": "እርዳታ እፈልጋለሁ (Irdata Efeligalehu)",
        "english": "I need help",
        "phonetic": "Irdata Efeligalehu",
        "how_to_sign": "Show BOTH hands at chest level with THUMBS UP (or Fist resting on palm).",
        "features": [1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.4, 0.0, 1.0]
    },
    {
        "id": 26,
        "amharic": "ስምህ ማን ነው? (Simih Man New?)",
        "english": "What is your name?",
        "phonetic": "Simih Man New",
        "how_to_sign": "Show BOTH hands at chest level with INDEX + MIDDLE fingers extended ('H' tap).",
        "features": [0.0, 1.0, 1.0, 0.0, 0.0, 0.5, 1.0, 0.3, 0.0, 1.0]
    },
    {
        "id": 27,
        "amharic": "ቤተሰብ / ማህበረሰብ (Beteseb)",
        "english": "Family or Community",
        "phonetic": "Beteseb",
        "how_to_sign": "Show BOTH hands at chest level with ONLY INDEX fingers extended.",
        "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.5, 0.0, 1.0]
    },
    {
        "id": 28,
        "amharic": "ስራ / ፕሮጀክት (Sira / Project)",
        "english": "Work , STEM Project",
        "phonetic": "Sira",
        "how_to_sign": "Bring BOTH closed FISTS together at chest/stomach level.",
        "features": [0.0, 0.0, 0.0, 0.0, 0.0, 0.6, 1.0, 0.3, 0.0, 1.0]
    },
    {
        "id": 29,
        "amharic": "ደህና ሁን / ቻው (Dehna Hun)",
        "english": "Goodbye or See you later",
        "phonetic": "Dehna Hun",
        "how_to_sign": "Hold BOTH OPEN hands LOW at waist/stomach level (or gentle low wave).",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.6, 0.0, 1.0]
    }
]


# 2. 60 US ENGLISH ASL EVERYDAY PHRASES
US_ENGLISH_PHRASES_DB = [
    {"id": 0, "category": '1. Greetings & Social', "phrase": 'Good morning!',
     "amharic_sub": 'እንደምን አደርክ (Endemin Aderk)', "symbol": '🌅',
     "keywords": ['good morning', 'morning'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 2, "motion": 'RAISE_UP',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.4, 1.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Touch chin with flat hand ('Good'), then raise forearm up like the rising sun ('Morning')." },
    {"id": 1, "category": '1. Greetings & Social', "phrase": 'Good afternoon!',
     "amharic_sub": 'እንደምን ዋልክ (Endemin Walk)', "symbol": '☀️',
     "keywords": ['good afternoon', 'afternoon'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 2, "motion": 'FORWARD_ARC',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.3, 0.0, 0.0],
     "how_to_sign": "Sign 'Good', then hold dominant flat hand angled 45 degrees above horizontal non-dominant arm." },
    {"id": 2, "category": '1. Greetings & Social', "phrase": 'Good evening / Good night!',
     "amharic_sub": 'እንደምን አመሸህ / ደህና እደር', "symbol": '🌙',
     "keywords": ['good evening', 'good night', 'tonight'],
     "fingers": [0.6, 0.6, 0.6, 0.6, 0.6], "hands": 2, "motion": 'NOD_UP_DOWN',
     "features": [0.6, 0.6, 0.6, 0.6, 0.6, 0.5, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": "Sign 'Good', then curve dominant hand down over the wrist of your horizontal non-dominant arm." },
    {"id": 3, "category": '1. Greetings & Social', "phrase": 'Nice to meet you!',
     "amharic_sub": 'ስለተዋወቅን ደስ ብሎኛል', "symbol": '🤝',
     "keywords": ['nice to meet you', 'glad to meet you', 'meet you'],
     "fingers": [0.0, 1.0, 0.0, 0.0, 0.0], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.2, 0.0, 1.0],
     "how_to_sign": "Slide flat palm across the other ('Nice'), then bring two upright Index fingers ('1' hands) together face-to-face!" },
    {"id": 4, "category": '1. Greetings & Social', "phrase": 'My name is...',
     "amharic_sub": 'ስሜ ... ይባላል', "symbol": '🏷️',
     "keywords": ['my name is', 'my name'],
     "fingers": [0.0, 1.0, 1.0, 0.0, 0.0], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.0, 1.0, 1.0, 0.0, 0.0, 0.5, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": "Place flat palm on chest ('My'), then tap two horizontal 'H' hands (Index + Middle) together twice ('Name')." },
    {"id": 5, "category": '1. Greetings & Social', "phrase": "You're welcome!",
     "amharic_sub": 'ምንም አይደል (Minim Aydel)', "symbol": '😊',
     "keywords": ["you're welcome", 'you are welcome', 'welcome'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 1, "motion": 'FORWARD_ARC',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": 'Start with an open C/flat hand on the side and sweep it inward toward your body in a welcoming arc.' },
    {"id": 6, "category": '1. Greetings & Social', "phrase": 'See you tomorrow!',
     "amharic_sub": 'ነገ እንገናኝ (Nege Engenagn)', "symbol": '👋',
     "keywords": ['see you tomorrow', 'tomorrow'],
     "fingers": [1.0, 0.0, 0.0, 0.0, 0.0], "hands": 1, "motion": 'FORWARD_ARC',
     "features": [1.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Point 'V' fingers from eyes ('See'), then touch Thumb of 'A' hand to cheek and arc it forward ('Tomorrow')." },
    {"id": 7, "category": '1. Greetings & Social', "phrase": 'Have a great day!',
     "amharic_sub": 'መልካም ቀን ይሁንልህ!', "symbol": '🌟',
     "keywords": ['have a great day', 'have a good day', 'good day'],
     "fingers": [0.0, 1.0, 0.0, 0.0, 0.0], "hands": 2, "motion": 'RAISE_UP',
     "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.6, 1.0, 0.6, 0.0, 1.0],
     "how_to_sign": "Sign 'Good', then lower your upright index finger across your horizontal arm like the sun crossing the sky." },
    {"id": 8, "category": '1. Greetings & Social', "phrase": 'Welcome to our center!',
     "amharic_sub": 'እንኳን ደህና መጡ!', "symbol": '🏛️',
     "keywords": ['welcome to our center', 'welcome here'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 2, "motion": 'CHEST_OPEN',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.7, 1.0, 0.7, 0.0, 1.0],
     "how_to_sign": 'Sweep both open palms gracefully from the side toward your chest with a warm smile.' },
    {"id": 9, "category": '1. Greetings & Social', "phrase": 'How is your family?',
     "amharic_sub": 'ቤተሰብ እንዴት ነው?', "symbol": '👨\u200d👩\u200d👧',
     "keywords": ['how is your family', 'your family'],
     "fingers": [0.4, 0.4, 1.0, 1.0, 1.0], "hands": 2, "motion": 'CIRCLE',
     "features": [0.4, 0.4, 1.0, 1.0, 1.0, 0.5, 1.0, 0.3, 0.0, 1.0],
     "how_to_sign": "Form two 'F' hands touching in front and trace a horizontal circle outward until pinkies touch." },
    {"id": 10, "category": '2. Questions & Chat', "phrase": 'Where are you from?',
     "amharic_sub": 'ከየት ነው የመጣኸው?', "symbol": '🌍',
     "keywords": ['where are you from', 'where from'],
     "fingers": [0.0, 1.0, 0.0, 0.0, 0.0], "hands": 1, "motion": 'SHAKE_SIDE',
     "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Pull 'X' hook finger back from upright index finger ('From'), then wag upright index finger side-to-side ('Where')." },
    {"id": 11, "category": '2. Questions & Chat', "phrase": 'Do you understand?',
     "amharic_sub": 'ገባህ? / ተረዳኸኝ?', "symbol": '💡',
     "keywords": ['do you understand', 'understand me'],
     "fingers": [0.0, 1.0, 0.0, 0.0, 0.0], "hands": 1, "motion": 'TAP_TEMPLE',
     "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": 'Hold a closed fist near your forehead and flick your INDEX finger straight up with raised eyebrows.' },
    {"id": 12, "category": '2. Questions & Chat', "phrase": 'Please sign more slowly.',
     "amharic_sub": 'እባክህ ቀስ ብለህ አሳይ', "symbol": '🐢',
     "keywords": ['sign slowly', 'more slowly', 'slow down'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 2, "motion": 'SHIFT_DOWN',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": 'Draw your dominant flat palm slowly up the back of your non-dominant hand toward your wrist.' },
    {"id": 13, "category": '2. Questions & Chat', "phrase": 'Can you repeat that please?',
     "amharic_sub": 'እባክህ ድገመው?', "symbol": '🔄',
     "keywords": ['can you repeat that', 'repeat that', 'say again', 'again'],
     "fingers": [0.6, 0.6, 0.6, 0.6, 0.6], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.6, 0.6, 0.6, 0.6, 0.6, 1.0, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": "Curve your dominant hand and arc its fingertips repeatedly into the open palm of your other hand ('Again')." },
    {"id": 14, "category": '2. Questions & Chat', "phrase": 'What does that mean?',
     "amharic_sub": 'ትርጉሙ ምንድን ነው?', "symbol": '❓',
     "keywords": ['what does that mean', 'what mean', 'meaning'],
     "fingers": [0.0, 1.0, 1.0, 0.0, 0.0], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": "Place the fingertips of a 'V' hand (2 fingers) onto your open palm, then twist and place them down again." },
    {"id": 15, "category": '2. Questions & Chat', "phrase": 'How do you sign this word?',
     "amharic_sub": 'ይህ በምልክት እንዴት ይባላል?', "symbol": '👐',
     "keywords": ['how do you sign', 'sign this'],
     "fingers": [0.0, 1.0, 0.0, 0.0, 0.0], "hands": 2, "motion": 'CIRCLE',
     "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.4, 0.0, 0.0],
     "how_to_sign": "Rotate both index fingers in alternating circles toward your chest ('Sign'), then roll knuckles upward ('How')." },
    {"id": 16, "category": '2. Questions & Chat', "phrase": 'I am learning American Sign Language.',
     "amharic_sub": 'የምልክት ቋንቋ እየተማርኩ ነው', "symbol": '📘',
     "keywords": ['i am learning', 'learning sign language', 'learning asl'],
     "fingers": [0.6, 0.6, 0.6, 0.6, 0.6], "hands": 2, "motion": 'TAP_TEMPLE',
     "features": [0.6, 0.6, 0.6, 0.6, 0.6, 0.0, 1.0, 0.5, 0.0, 1.0],
     "how_to_sign": 'Draw fingertips from your open palm up to your forehead as if picking up knowledge and putting it in your mind!' },
    {"id": 17, "category": '2. Questions & Chat', "phrase": 'Can you write it down?',
     "amharic_sub": 'ልትጽፍልኝ ትችላለህ?', "symbol": '✍️',
     "keywords": ['write it down', 'can you write'],
     "fingers": [0.7, 0.7, 0.0, 0.0, 0.0], "hands": 2, "motion": 'SHIFT_RIGHT',
     "features": [0.7, 0.7, 0.0, 0.0, 0.0, 1.0, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": 'Pinch your Thumb and Index finger together like holding a pen and scribble across your flat open palm.' },
    {"id": 18, "category": '2. Questions & Chat', "phrase": 'What are you doing?',
     "amharic_sub": 'ምን እየሰራህ ነው?', "symbol": '🤔',
     "keywords": ['what are you doing', 'doing what'],
     "fingers": [0.6, 0.6, 0.6, 0.6, 0.6], "hands": 2, "motion": 'SHAKE_SIDE',
     "features": [0.6, 0.6, 0.6, 0.6, 0.6, 0.7, 1.0, 0.5, 0.0, 0.0],
     "how_to_sign": "Hold both hands in loose 'C/D' shapes facing down and swing them side-to-side, then point forward." },
    {"id": 19, "category": '2. Questions & Chat', "phrase": 'Where are you going?',
     "amharic_sub": 'ወዴት እየሄድክ ነው?', "symbol": '🚶',
     "keywords": ['where are you going', 'going where'],
     "fingers": [0.0, 1.0, 0.0, 0.0, 0.0], "hands": 2, "motion": 'FORWARD_ARC',
     "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.5, 0.0, 0.0],
     "how_to_sign": "Arc both upright index fingers forward ('Go'), then shake one upright index finger side-to-side ('Where')." },
    {"id": 20, "category": '3. STEM & Education', "phrase": 'Welcome to our STEM competition!',
     "amharic_sub": 'እንኳን ወደ ስเต็ม ውድድራችን መጡ!', "symbol": '🏆',
     "keywords": ['stem competition', 'competition', 'welcome to stem'],
     "fingers": [1.0, 0.0, 0.0, 0.0, 0.0], "hands": 2, "motion": 'NOD_UP_DOWN',
     "features": [1.0, 0.0, 0.0, 0.0, 0.0, 0.6, 1.0, 0.3, 0.0, 1.0],
     "how_to_sign": "Hold two Thumbs-Up ('A') hands side-by-side and move them alternately forward and back like a race ('Compete')." },
    {"id": 21, "category": '3. STEM & Education', "phrase": 'This is Artificial Intelligence (AI).',
     "amharic_sub": 'ይህ ሰው ሰራሽ አስተውሎት (AI) ነው', "symbol": '🤖',
     "keywords": ['artificial intelligence', 'ai', 'machine learning'],
     "fingers": [0.8, 0.0, 0.0, 0.0, 1.0], "hands": 1, "motion": 'TAP_TEMPLE',
     "features": [0.8, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Fingerspell 'A' (Fist with thumb on side) then 'I' (Pinky up) near your forehead/temple." },
    {"id": 22, "category": '3. STEM & Education', "phrase": 'Computer & Software Engineering',
     "amharic_sub": 'ኮምፒውተር እና ሶፍትዌር ምህንድስና', "symbol": '💻',
     "keywords": ['computer', 'software', 'engineering'],
     "fingers": [0.6, 0.6, 0.6, 0.6, 0.6], "hands": 2, "motion": 'CIRCLE',
     "features": [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1.0, 0.2, 0.0, 1.0],
     "how_to_sign": "Touch the thumb side of a 'C' hand along your forearm from wrist to elbow (or touch 'C' to forehead)." },
    {"id": 23, "category": '3. STEM & Education', "phrase": 'Science & Technology Innovation',
     "amharic_sub": 'ሳይንስ እና ቴክኖሎጂ ፈጠራ', "symbol": '🔬',
     "keywords": ['science', 'technology', 'innovation'],
     "fingers": [1.0, 0.0, 0.0, 0.0, 0.0], "hands": 2, "motion": 'CIRCLE',
     "features": [1.0, 0.0, 0.0, 0.0, 0.0, 0.6, 1.0, 0.6, 0.0, 1.0],
     "how_to_sign": "Hold two Thumbs-Up ('A') hands and alternate circling them downward like pouring two science beakers!" },
    {"id": 24, "category": '3. STEM & Education', "phrase": 'Our camera tracks hand movements.',
     "amharic_sub": 'ካሜራው የእጅ እንቅስቃሴን ይከታተላል', "symbol": '📷',
     "keywords": ['camera', 'tracks hand', 'hand movements'],
     "fingers": [0.7, 1.0, 0.0, 0.0, 0.0], "hands": 2, "motion": 'NOD_UP_DOWN',
     "features": [0.7, 1.0, 0.0, 0.0, 0.0, 0.1, 1.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Hold both hands near your eyes in 'C/L' shapes and click your right index finger down like pressing a camera shutter." },
    {"id": 25, "category": '3. STEM & Education', "phrase": 'I am a high school student.',
     "amharic_sub": 'እኔ የሁለተኛ ደረጃ ተማሪ ነኝ', "symbol": '🎓',
     "keywords": ['student', 'high school student', 'grade 11'],
     "fingers": [0.6, 0.6, 0.6, 0.6, 0.6], "hands": 2, "motion": 'RAISE_UP',
     "features": [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1.0, 0.7, 0.0, 0.0],
     "how_to_sign": "Sign 'Learn' (draw knowledge from palm to forehead) followed by flat palms moving down the sides ('Person')." },
    {"id": 26, "category": '3. STEM & Education', "phrase": 'Teacher / Professor / Judge',
     "amharic_sub": 'መምህር / ዳኛ (Memhir / Dagna)', "symbol": '👨\u200d🏫',
     "keywords": ['teacher', 'professor', 'judge'],
     "fingers": [0.6, 0.6, 0.6, 0.6, 0.6], "hands": 2, "motion": 'FORWARD_ARC',
     "features": [0.6, 0.6, 0.6, 0.6, 0.6, 0.0, 1.0, 0.6, 0.0, 0.0],
     "how_to_sign": "Hold two flattened 'O' hands at both temples and move them forward (sharing knowledge outward from the mind)." },
    {"id": 27, "category": '3. STEM & Education', "phrase": "Let's test the prototype live!",
     "amharic_sub": 'ፕሮቶታይፑን በቀጥታ እንሞክረው!', "symbol": '⚡',
     "keywords": ['test', 'prototype', 'demo', 'live demo'],
     "fingers": [0.0, 0.6, 0.0, 0.0, 0.0], "hands": 2, "motion": 'NOD_UP_DOWN',
     "features": [0.0, 0.6, 0.0, 0.0, 0.0, 0.6, 1.0, 0.3, 0.0, 1.0],
     "how_to_sign": "Hold two 'X' hook fingers and move them downward while opening into '5' hands ('Test / Examine')." },
    {"id": 28, "category": '3. STEM & Education', "phrase": 'It works without internet (Offline)!',
     "amharic_sub": 'ያለ ኢንተርኔት (Offline) ይሰራል!', "symbol": '📡',
     "keywords": ['offline', 'without internet', 'works offline'],
     "fingers": [0.0, 0.0, 0.5, 1.0, 1.0], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.0, 0.0, 0.5, 1.0, 1.0, 0.5, 1.0, 0.2, 0.0, 1.0],
     "how_to_sign": "Touch the tips of the middle fingers of both spread hands together and twist back and forth ('Network/Internet')." },
    {"id": 29, "category": '3. STEM & Education', "phrase": 'This bridges Deaf and Hearing people.',
     "amharic_sub": 'ይህ መስማት የተሳናቸውንና የሚሰሙትን ያገናኛል', "symbol": '🌉',
     "keywords": ['bridge', 'deaf and hearing', 'connect'],
     "fingers": [0.0, 1.0, 1.0, 0.0, 0.0], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.0, 1.0, 1.0, 0.0, 0.0, 0.6, 1.0, 0.2, 0.0, 1.0],
     "how_to_sign": "Hold one forearm horizontally and support it underneath at the wrist and elbow with your V-shaped index & middle fingers ('Bridge')." },
    {"id": 30, "category": '4. Health & Daily Needs', "phrase": 'I need a doctor / Medical help.',
     "amharic_sub": 'ሐኪም እፈልጋለሁ (Hakim Efeligalehu)', "symbol": '🩺',
     "keywords": ['doctor', 'medical', 'hospital'],
     "fingers": [0.4, 1.0, 0.3, 0.3, 0.3], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.4, 1.0, 0.3, 0.3, 0.3, 0.8, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": "Tap the inside of your upturned wrist with the fingertips of a 'D' or 'M' hand (like taking a pulse!)." },
    {"id": 31, "category": '4. Health & Daily Needs', "phrase": 'Where is the restroom?',
     "amharic_sub": 'መጸዳጃ ቤት የት ነው?', "symbol": '🚻',
     "keywords": ['restroom', 'bathroom', 'toilet'],
     "fingers": [0.5, 0.2, 0.0, 0.0, 0.0], "hands": 1, "motion": 'SHAKE_SIDE',
     "features": [0.5, 0.2, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Make the 'T' handshape (Thumb tucked between Index and Middle fingers) and shake it side-to-side." },
    {"id": 32, "category": '4. Health & Daily Needs', "phrase": 'I am hungry.',
     "amharic_sub": 'ርቦኛል (Ribognal)', "symbol": '🍲',
     "keywords": ['hungry', 'i am hungry'],
     "fingers": [0.6, 0.6, 0.6, 0.6, 0.6], "hands": 1, "motion": 'SHIFT_DOWN',
     "features": [0.6, 0.6, 0.6, 0.6, 0.6, 0.7, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Form a 'C' handshape at your upper chest below your throat and slide it straight down toward your stomach." },
    {"id": 33, "category": '4. Health & Daily Needs', "phrase": 'I am thirsty.',
     "amharic_sub": 'ጠምቶኛል (Temtognal)', "symbol": '🥤',
     "keywords": ['thirsty', 'i am thirsty'],
     "fingers": [0.0, 1.0, 0.0, 0.0, 0.0], "hands": 1, "motion": 'SHIFT_DOWN',
     "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": 'Trace your index finger straight down the front of your throat from chin to collarbone.' },
    {"id": 34, "category": '4. Health & Daily Needs', "phrase": 'Are you okay?',
     "amharic_sub": 'ደህና ነህ? / ምንም አልሆንክም?', "symbol": '❤️\u200d🩹',
     "keywords": ['are you okay', 'you ok'],
     "fingers": [0.5, 0.5, 0.5, 0.5, 0.5], "hands": 1, "motion": 'FORWARD_ARC',
     "features": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Fingerspell 'O' then 'K' quickly toward the person while raising your eyebrows in a caring question." },
    {"id": 35, "category": '4. Health & Daily Needs', "phrase": 'I feel sick / In pain.',
     "amharic_sub": 'አሞኛል / ህመም ይሰማኛል', "symbol": '🤒',
     "keywords": ['sick', 'pain', 'hurt'],
     "fingers": [0.0, 0.0, 0.5, 1.0, 1.0], "hands": 2, "motion": 'TAP_TEMPLE',
     "features": [0.0, 0.0, 0.5, 1.0, 1.0, 0.2, 1.0, 0.6, 0.0, 1.0],
     "how_to_sign": 'Bend the middle fingers of both hands inward; touch one to your forehead and the other to your stomach.' },
    {"id": 36, "category": '4. Health & Daily Needs', "phrase": 'Emergency! Please help now!',
     "amharic_sub": 'ድንገተኛ አደጋ! አሁኑኑ እርዱኝ!', "symbol": '🚨',
     "keywords": ['emergency', 'urgent', 'help now'],
     "fingers": [0.0, 0.3, 0.3, 0.3, 0.3], "hands": 1, "motion": 'SHAKE_SIDE',
     "features": [0.0, 0.3, 0.3, 0.3, 0.3, 0.5, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Form the 'E' handshape and shake your wrist rapidly side-to-side like a flashing emergency siren!" },
    {"id": 37, "category": '4. Health & Daily Needs', "phrase": 'I am tired / Need rest.',
     "amharic_sub": 'ደክሞኛል / እረፍት እፈልጋለሁ', "symbol": '😴',
     "keywords": ['tired', 'exhausted', 'rest'],
     "fingers": [0.6, 0.6, 0.6, 0.6, 0.6], "hands": 2, "motion": 'SHIFT_DOWN',
     "features": [0.6, 0.6, 0.6, 0.6, 0.6, 0.7, 1.0, 0.3, 0.0, 0.0],
     "how_to_sign": 'Touch curved fingertips of both hands to your chest and let your elbows drop downward as if slumping.' },
    {"id": 38, "category": '4. Health & Daily Needs', "phrase": 'How much does this cost?',
     "amharic_sub": 'ዋጋው ስንት ነው? (Wagaw Sint New?)', "symbol": '💵',
     "keywords": ['how much', 'cost', 'price'],
     "fingers": [0.0, 0.6, 0.0, 0.0, 0.0], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.0, 0.6, 0.0, 0.0, 0.0, 0.9, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": "Strike an 'X' hook finger downward across the flat palm of your other hand." },
    {"id": 39, "category": '4. Health & Daily Needs', "phrase": 'Where is my phone / charger?',
     "amharic_sub": 'ስልኬ / ቻርጀሬ የት ነው?', "symbol": '🔋',
     "keywords": ['charger', 'where is my phone', 'battery'],
     "fingers": [0.0, 1.0, 1.0, 0.0, 0.0], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.0, 1.0, 1.0, 0.0, 0.0, 0.7, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": "Plug two upright 'V' fingers (like a two-prong electrical plug) into the side of your other fist!" },
    {"id": 40, "category": '5. Feelings & Reactions', "phrase": 'I am very happy / Excited!',
     "amharic_sub": 'በጣም ደስ ብሎኛል! (Betam Des Bilognal)', "symbol": '😄',
     "keywords": ['happy', 'excited', 'glad'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 2, "motion": 'RAISE_UP',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.6, 1.0, 0.5, 0.0, 1.0],
     "how_to_sign": 'Brush both flat open palms upward over your chest twice in an uplifting circular motion.' },
    {"id": 41, "category": '5. Feelings & Reactions', "phrase": 'Congratulations / Great job!',
     "amharic_sub": 'እንኳን ደስ አለህ! / በጣም ጎበዝ!', "symbol": '🎉',
     "keywords": ['congratulations', 'congrats', 'great job', 'well done'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 2, "motion": 'SALUTE_WAVE',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.7, 0.0, 1.0],
     "how_to_sign": 'Raise BOTH open hands up beside your head and twist your wrists rapidly back and forth (Deaf Applause!).' },
    {"id": 42, "category": '5. Feelings & Reactions', "phrase": 'I agree with you!',
     "amharic_sub": 'ከአንተ ጋር እስማማለሁ!', "symbol": '👍',
     "keywords": ['i agree', 'agree with you'],
     "fingers": [0.0, 1.0, 0.0, 0.0, 0.0], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.6, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": "Touch your forehead with your index finger ('Think'), then bring both horizontal index fingers together side-by-side ('Same')." },
    {"id": 43, "category": '5. Feelings & Reactions', "phrase": 'That is awesome / Amazing!',
     "amharic_sub": 'በጣም የሚገርም ነው! (Betam Yemigerm New)', "symbol": '🤩',
     "keywords": ['awesome', 'amazing', 'wonderful'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 2, "motion": 'RAISE_UP',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.3, 1.0, 0.6, 0.0, 1.0],
     "how_to_sign": "Hold both open '5' hands near your shoulders facing forward and push them slightly upward twice." },
    {"id": 44, "category": '5. Feelings & Reactions', "phrase": 'I am proud of our team!',
     "amharic_sub": 'በቡድናችን እኮራለሁ!', "symbol": '🦁',
     "keywords": ['proud', 'proud of you', 'our team'],
     "fingers": [1.0, 0.0, 0.0, 0.0, 0.0], "hands": 1, "motion": 'RAISE_UP',
     "features": [1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Touch the thumb tip of an 'A' (Thumbs-Up) hand to your stomach and draw it straight up the center of your chest." },
    {"id": 45, "category": '5. Feelings & Reactions', "phrase": "Don't worry, everything is fine.",
     "amharic_sub": 'አትጨነቅ ሁሉም ነገር ሰላም ነው', "symbol": '😌',
     "keywords": ["don't worry", 'dont worry', 'relax'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 2, "motion": 'SHIFT_DOWN',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.7, 1.0, 0.3, 0.0, 0.0],
     "how_to_sign": "Place both open hands gently over your chest and breathe/move them smoothly downward ('Calm / Peace')." },
    {"id": 46, "category": '5. Feelings & Reactions', "phrase": 'That is very interesting!',
     "amharic_sub": 'በጣም ሳቢ / ማራኪ ነው!', "symbol": '✨',
     "keywords": ['interesting', 'very interesting'],
     "fingers": [0.4, 0.4, 1.0, 1.0, 1.0], "hands": 2, "motion": 'FORWARD_ARC',
     "features": [0.4, 0.4, 1.0, 1.0, 1.0, 0.5, 1.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Place both open '5' hands on your chest and pull them forward while pinching Thumb and Middle finger together." },
    {"id": 47, "category": '5. Feelings & Reactions', "phrase": 'Good luck in the competition!',
     "amharic_sub": 'መልካም እድል በውድድሩ!', "symbol": '🍀',
     "keywords": ['good luck', 'best wishes'],
     "fingers": [0.0, 1.0, 1.0, 0.0, 0.0], "hands": 1, "motion": 'FORWARD_ARC',
     "features": [0.0, 1.0, 1.0, 0.0, 0.0, 0.4, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Cross your index and middle fingers ('R' handshape for wishing luck!) or touch chin with middle finger and twist outward." },
    {"id": 48, "category": '5. Feelings & Reactions', "phrase": 'I forgot, sorry!',
     "amharic_sub": 'ረሳሁት ይቅርታ! (Resahut Yikirta)', "symbol": '😅',
     "keywords": ['i forgot', 'forgot'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 1, "motion": 'SHIFT_RIGHT',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Wipe your open fingertips across your forehead from one side to the other while closing into an 'A' fist." },
    {"id": 49, "category": '5. Feelings & Reactions', "phrase": 'I remember now!',
     "amharic_sub": 'አሁን ትዝ አለኝ! (Ahun Tiz Alegn)', "symbol": '🧠',
     "keywords": ['i remember', 'remember'],
     "fingers": [1.0, 0.0, 0.0, 0.0, 0.0], "hands": 2, "motion": 'TAP_HANDS',
     "features": [1.0, 0.0, 0.0, 0.0, 0.0, 0.4, 1.0, 0.2, 0.0, 1.0],
     "how_to_sign": "Touch your forehead with the thumb of an 'A' hand, then bring it down to press on top of your other thumb!" },
    {"id": 50, "category": '6. Directions & Time', "phrase": 'Turn left / Over on the left.',
     "amharic_sub": 'ወደ ግራ ታጠፍ (Wede Gira Tatef)', "symbol": '⬅️',
     "keywords": ['turn left', 'left'],
     "fingers": [1.0, 1.0, 0.0, 0.0, 0.0], "hands": 1, "motion": 'SHAKE_SIDE',
     "features": [1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Form the 'L' handshape (Thumb and Index at 90 degrees) and move your hand smoothly to the left." },
    {"id": 51, "category": '6. Directions & Time', "phrase": 'Turn right / Over on the right.',
     "amharic_sub": 'ወደ ቀኝ ታጠፍ (Wede Kegn Tatef)', "symbol": '➡️',
     "keywords": ['turn right', 'right'],
     "fingers": [0.0, 1.0, 1.0, 0.0, 0.0], "hands": 1, "motion": 'SHIFT_RIGHT',
     "features": [0.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Form the 'R' handshape (crossed Index and Middle fingers) and move your hand smoothly to the right." },
    {"id": 52, "category": '6. Directions & Time', "phrase": 'Go straight ahead.',
     "amharic_sub": 'ቀጥታ ወደ ፊት ሂድ', "symbol": '⬆️',
     "keywords": ['straight ahead', 'go straight'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 1, "motion": 'FORWARD_ARC',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.5, 0.0, 0.0],
     "how_to_sign": "Hold a flat 'B' hand with fingertips pointing forward and push it straight out in front of your shoulder." },
    {"id": 53, "category": '6. Directions & Time', "phrase": 'Please come here!',
     "amharic_sub": 'እባክህ ወደዚህ ና! (Wedezi Na)', "symbol": '🫴',
     "keywords": ['come here', 'come in'],
     "fingers": [0.0, 1.0, 0.0, 0.0, 0.0], "hands": 2, "motion": 'TAP_TEMPLE',
     "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.5, 0.0, 1.0],
     "how_to_sign": 'Extend both index fingers forward and beckon them inward toward your chest.' },
    {"id": 54, "category": '6. Directions & Time', "phrase": 'Please sit down / Take a seat.',
     "amharic_sub": 'እባክዎ ይቀመጡ (Yikemetu)', "symbol": '🪑',
     "keywords": ['sit down', 'take a seat', 'sit'],
     "fingers": [0.0, 1.0, 1.0, 0.0, 0.0], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.0, 1.0, 1.0, 0.0, 0.0, 0.8, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": "Hook the curved index and middle fingers ('U' hand) of your dominant hand over the extended 'U' fingers of your other hand." },
    {"id": 55, "category": '6. Directions & Time', "phrase": 'Please stand up.',
     "amharic_sub": 'እባክዎ ይቁሙ (Yikumu)', "symbol": '🧍',
     "keywords": ['stand up', 'stand'],
     "fingers": [0.0, 1.0, 1.0, 0.0, 0.0], "hands": 2, "motion": 'RAISE_UP',
     "features": [0.0, 1.0, 1.0, 0.0, 0.0, 0.8, 1.0, 0.2, 0.0, 1.0],
     "how_to_sign": "Place the tips of your inverted 'V' fingers (representing two legs) standing upright on your flat open palm!" },
    {"id": 56, "category": '6. Directions & Time', "phrase": 'What time is it right now?',
     "amharic_sub": 'አሁን ስንት ሰዓት ነው?', "symbol": '⌚',
     "keywords": ['what time is it', 'time'],
     "fingers": [0.0, 1.0, 0.0, 0.0, 0.0], "hands": 2, "motion": 'TAP_HANDS',
     "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.8, 1.0, 0.2, 0.0, 0.0],
     "how_to_sign": 'Tap the back of your non-dominant wrist twice with your index finger (pointing to a wristwatch!).' },
    {"id": 57, "category": '6. Directions & Time', "phrase": 'Today / Right now',
     "amharic_sub": 'ዛሬ / አሁን (Zare / Ahun)', "symbol": '📆',
     "keywords": ['today', 'right now', 'now'],
     "fingers": [1.0, 0.0, 0.0, 0.0, 1.0], "hands": 2, "motion": 'NOD_UP_DOWN',
     "features": [1.0, 0.0, 0.0, 0.0, 1.0, 0.8, 1.0, 0.6, 0.0, 1.0],
     "how_to_sign": "Hold both hands in 'Y' shapes (Thumb and Pinky out) with palms up and bounce them gently downward twice." },
    {"id": 58, "category": '6. Directions & Time', "phrase": 'Yesterday / In the past',
     "amharic_sub": 'ትላንትና (Tilantina)', "symbol": '⏮️',
     "keywords": ['yesterday', 'past'],
     "fingers": [1.0, 0.0, 0.0, 0.0, 0.0], "hands": 1, "motion": 'TAP_TEMPLE',
     "features": [1.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.5, 0.0, 1.0],
     "how_to_sign": "Touch your cheek with the thumb of an 'A' (or 'Y') hand and arc it backward toward your ear/shoulder." },
    {"id": 59, "category": '6. Directions & Time', "phrase": 'Thank you for listening to our presentation!',
     "amharic_sub": 'ስላዳመጣችሁን እናመሰግናለን!', "symbol": '🙏',
     "keywords": ['thank you for listening', 'presentation', 'thank you judges'],
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "hands": 2, "motion": 'FORWARD_ARC',
     "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.4, 1.0, 0.3, 0.0, 1.0],
     "how_to_sign": "Touch both open hands to your chin and sweep them gracefully outward toward all the judges ('Thank you all!')." },
]

ASL_ALPHABET_DB = [
    {"letter": "A", "word": "Apple / Addis", "fingers": [0.8, 0.0, 0.0, 0.0, 0.0],
     "instruction": "Make a closed fist with all 4 fingers curled. Rest your THUMB upright against the side of your index finger.",
     "tip": "Palm faces forward; thumb stays on the side, not across the front."},
    {"letter": "B", "word": "Book / Bridge", "fingers": [0.0, 1.0, 1.0, 1.0, 1.0],
     "instruction": "Hold your 4 fingers (Index, Middle, Ring, Pinky) straight up and pressed together. Fold your THUMB across your palm.",
     "tip": "Keep all 4 fingers flat and tight like a wall."},
    {"letter": "C", "word": "Computer / Code", "fingers": [0.6, 0.6, 0.6, 0.6, 0.6],
     "instruction": "Curve your thumb and all 4 fingers into a half-circle so your hand forms the shape of the letter 'C'.",
     "tip": "Imagine holding a round water glass."},
    {"letter": "D", "word": "Deaf / Data", "fingers": [0.4, 1.0, 0.3, 0.3, 0.3],
     "instruction": "Point ONLY your INDEX finger straight up. Curve Middle, Ring, and Pinky fingers down to touch the tip of your Thumb (forming an 'O' base).",
     "tip": "The index finger is the straight vertical line of 'd'."},
    {"letter": "E", "word": "Ethiopia / Education", "fingers": [0.0, 0.3, 0.3, 0.3, 0.3],
     "instruction": "Curl all 4 fingers down so their fingertips rest gently against your tucked thumb.",
     "tip": "Like a soft claw resting on the thumb ledge."},
    {"letter": "F", "word": "Future / Friend", "fingers": [0.4, 0.4, 1.0, 1.0, 1.0],
     "instruction": "Touch the tip of your INDEX finger to the tip of your THUMB (making a circle), while holding Middle, Ring, and Pinky straight up!",
     "tip": "Looks like the 'OK' hand sign."},
    {"letter": "G", "word": "Goal / Grade", "fingers": [0.7, 0.8, 0.0, 0.0, 0.0],
     "instruction": "Point your INDEX finger and THUMB horizontally to the side, parallel to each other, with Middle, Ring, and Pinky curled in.",
     "tip": "Like showing 'a little bit' pinched sideways."},
    {"letter": "H", "word": "Hand / Hope", "fingers": [0.0, 0.8, 0.8, 0.0, 0.0],
     "instruction": "Extend your INDEX and MIDDLE fingers together horizontally to the side. Curl Ring and Pinky into the palm.",
     "tip": "Same as 'G', but with 2 horizontal fingers instead of 1."},
    {"letter": "I", "word": "Innovation / Idea", "fingers": [0.0, 0.0, 0.0, 0.0, 1.0],
     "instruction": "Make a closed fist and raise ONLY your PINKY (little) finger straight up.",
     "tip": "Keep Index, Middle, and Ring tucked tightly."},
    {"letter": "J", "word": "Joy / Judge", "fingers": [0.0, 0.0, 0.0, 0.0, 1.0],
     "instruction": "Start with the 'I' handshape (ONLY Pinky finger up) and swoop your pinky in the air in a 'J' hook shape.",
     "tip": "Trace the letter 'J' in the air with your pinky tip!"},
    {"letter": "K", "word": "Knowledge / Key", "fingers": [0.7, 1.0, 0.8, 0.0, 0.0],
     "instruction": "Hold INDEX and MIDDLE fingers up in a 'V', and place the tip of your THUMB right between their base joints.",
     "tip": "Peace sign with your thumb wedged in the middle."},
    {"letter": "L", "word": "Learn / Linux", "fingers": [1.0, 1.0, 0.0, 0.0, 0.0],
     "instruction": "Extend your INDEX finger straight up and your THUMB straight out to the side at a 90-degree angle ('L' shape).",
     "tip": "Curl Middle, Ring, and Pinky tightly into the palm."},
    {"letter": "M", "word": "Model / Mind", "fingers": [0.3, 0.2, 0.2, 0.2, 0.0],
     "instruction": "Tuck your thumb across your palm and drape THREE fingers (Index, Middle, Ring) over the top of your thumb.",
     "tip": "Three fingers over the thumb = the 3 humps of 'M'."},
    {"letter": "N", "word": "Nation / Network", "fingers": [0.3, 0.2, 0.2, 0.0, 0.0],
     "instruction": "Tuck your thumb across your palm and drape TWO fingers (Index and Middle) over the top of your thumb.",
     "tip": "Two fingers over the thumb = the 2 humps of 'N'."},
    {"letter": "O", "word": "Oromia / Open", "fingers": [0.5, 0.5, 0.5, 0.5, 0.5],
     "instruction": "Curve all 4 fingertips down to meet the tip of your thumb, forming a round 'O' circle.",
     "tip": "Looks just like the letter 'O' from the side!"},
    {"letter": "P", "word": "Peace / Project", "fingers": [0.7, 0.8, 0.6, 0.0, 0.0],
     "instruction": "Make the 'K' handshape (Index + Middle split with Thumb between them), then tilt your wrist so the fingers point DOWNWARD.",
     "tip": "'P' is an upside-down 'K'!"},
    {"letter": "Q", "word": "Question / Quality", "fingers": [0.7, 0.7, 0.0, 0.0, 0.0],
     "instruction": "Make the 'G' handshape (Thumb and Index extended), then point both fingers straight DOWNWARD toward the floor.",
     "tip": "'Q' is a downward-pointing 'G'!"},
    {"letter": "R", "word": "Robot / Research", "fingers": [0.0, 1.0, 1.0, 0.0, 0.0],
     "instruction": "Extend your INDEX and MIDDLE fingers straight up and CROSS your middle finger over the back of your index finger.",
     "tip": "Like crossing your fingers for good luck!"},
    {"letter": "S", "word": "STEM / Science", "fingers": [0.5, 0.0, 0.0, 0.0, 0.0],
     "instruction": "Make a tight closed fist and wrap your THUMB horizontally ACROSS the front of your curled fingers.",
     "tip": "'A' has the thumb on the side; 'S' puts the thumb across the front!"},
    {"letter": "T", "word": "Technology / Team", "fingers": [0.5, 0.2, 0.0, 0.0, 0.0],
     "instruction": "Make a fist and tuck your THUMB up between your Index and Middle fingers.",
     "tip": "One finger (Index) wraps over the thumb."},
    {"letter": "U", "word": "Ubuntu / University", "fingers": [0.0, 1.0, 1.0, 0.0, 0.0],
     "instruction": "Extend your INDEX and MIDDLE fingers straight up and keep them pressed tightly together (no gap).",
     "tip": "Two upright fingers pressed side-by-side."},
    {"letter": "V", "word": "Victory / Voice", "fingers": [0.0, 1.0, 1.0, 0.0, 0.0],
     "instruction": "Extend your INDEX and MIDDLE fingers straight up and SPREAD them apart into a 'V' (Peace/Victory sign).",
     "tip": "'U' has 2 fingers together; 'V' spreads them apart!"},
    {"letter": "W", "word": "Water / World", "fingers": [0.0, 1.0, 1.0, 1.0, 0.0],
     "instruction": "Extend THREE fingers (Index, Middle, Ring) straight up and spread them into a 'W', holding Pinky with your Thumb.",
     "tip": "Used in our 'Wiha (Water)' sign!"},
    {"letter": "X", "word": "X-Ray / Exact", "fingers": [0.0, 0.6, 0.0, 0.0, 0.0],
     "instruction": "Make a fist, raise ONLY your INDEX finger, and bend its top two joints into a curved hook shape.",
     "tip": "Like a pirate hook finger!"},
    {"letter": "Y", "word": "Youth / Yes", "fingers": [1.0, 0.0, 0.0, 0.0, 1.0],
     "instruction": "Extend your THUMB and PINKY finger wide apart while curling Index, Middle, and Ring into your palm.",
     "tip": "Looks like a 'Y' or 'Call me' gesture."},
    {"letter": "Z", "word": "Zero / Zone", "fingers": [0.0, 1.0, 0.0, 0.0, 0.0],
     "instruction": "Point ONLY your INDEX finger out and draw the zig-zag shape of the letter 'Z' in the air.",
     "tip": "Trace top bar, diagonal, and bottom bar in the air."}
]


AMHARIC_FIDEL_DB = [
    {"fidel": "ሀ", "name": "Ha (ሀገር / Hager)", "orders": "ሀ ሁ ሂ ሃ ሄ ህ ሆ", "fingers": [0.8, 0.8, 0.0, 0.0, 0.0],
     "instruction": "Hold Thumb and Index open in an 'H/G' aperture facing forward at chest height; move slightly for the 7 vowel orders (Ge'ez to Sabe'e)."},
    {"fidel": "ለ", "name": "Le (ልጅ / Lij)", "orders": "ለ ሉ ሊ ላ ሌ ል ሎ", "fingers": [1.0, 1.0, 0.0, 0.0, 0.0],
     "instruction": "Extend THUMB and INDEX finger at a 90-degree 'L' angle, palm facing forward (matches the two legs of ለ)."},
    {"fidel": "ሐ", "name": "Hha (ሐኪም / Hakim)", "orders": "ሐ ሑ ሒ ሓ ሔ ሕ ሖ", "fingers": [0.7, 0.8, 0.8, 0.0, 0.0],
     "instruction": "Extend Index and Middle fingers sideways with Thumb slightly raised (representing the crossbar of ሐ)."},
    {"fidel": "መ", "name": "Me (መጽሐፍ / Metshaf)", "orders": "መ ሙ ሚ ማ ሜ ም ሞ", "fingers": [0.3, 0.3, 0.3, 0.3, 0.0],
     "instruction": "Drape THREE fingers (Index, Middle, Ring) downward over your tucked thumb (matching the rounded loops of መ)."},
    {"fidel": "ሠ", "name": "Se (work/King ሥራ)", "orders": "ሠ ሡ ሢ ሣ ሤ ሥ ሦ", "fingers": [0.5, 1.0, 1.0, 1.0, 0.0],
     "instruction": "Hold THREE upright fingers (Index, Middle, Ring) representing the 3 crown prongs of ሠ."},
    {"fidel": "ረ", "name": "Re (ሩጫ / Rucha)", "orders": "ረ ሩ ሪ ራ ሬ ር ሮ", "fingers": [0.0, 1.0, 0.6, 0.0, 0.0],
     "instruction": "Extend Index finger and curve it slightly like the single curved stem of ረ (or cross Index & Middle)."},
    {"fidel": "ሰ", "name": "Se (ሰው / Sew)", "orders": "ሰ ሱ ሲ ሳ ሴ ስ ሶ", "fingers": [0.5, 0.0, 0.0, 0.0, 0.0],
     "instruction": "Form a closed 'S' fist with your thumb wrapped across the front of your curled fingers."},
    {"fidel": "ሸ", "name": "She (ሸሚዝ / Shemiz)", "orders": "ሸ ሹ ሺ ሻ ሼ ሽ ሾ", "fingers": [0.5, 0.4, 0.4, 0.0, 0.0],
     "instruction": "Form the 'ሰ' fist and flick/extend two fingers slightly at the top to indicate the top crown of ሸ."},
    {"fidel": "ቀ", "name": "Qe (ቀን / Qen)", "orders": "ቀ ቁ ቂ ቃ ቄ ቅ ቆ", "fingers": [0.7, 0.7, 0.0, 0.0, 0.0],
     "instruction": "Point Thumb and Index finger downward in the 'Q' handshape (representing the vertical stem and loop of ቀ)."},
    {"fidel": "በ", "name": "Be (በር / Ber)", "orders": "በ ቡ ቢ ባ ቤ ብ ቦ", "fingers": [0.0, 1.0, 1.0, 0.0, 0.0],
     "instruction": "Hold Index and Middle fingers upright and slightly separated (matching the two vertical legs of በ), or flat 'B' palm."},
    {"fidel": "ቨ", "name": "Ve (ቪዲዮ / Video)", "orders": "ቨ ቩ ቪ ቫ ቬ ቭ ቮ", "fingers": [0.0, 1.0, 1.0, 0.0, 0.0],
     "instruction": "Spread Index and Middle fingers into a clear 'V' shape with a slight wrist vibration for the top bar of ቨ."},
    {"fidel": "ተ", "name": "Te (ተማሪ / Temari)", "orders": "ተ ቱ ቲ ታ ቴ ት ቶ", "fingers": [0.5, 1.0, 0.0, 0.0, 0.0],
     "instruction": "Tuck your Thumb under your Index finger ('T' handshape) or cross Index with Thumb to form the cross of ተ."},
    {"fidel": "ቸ", "name": "Che (ቸር / Cher)", "orders": "ቸ ቹ ቺ ቻ ቼ ች ቾ", "fingers": [0.6, 0.6, 0.6, 0.0, 0.0],
     "instruction": "Form the 'ተ' handshape and tap thumb against Index and Middle fingers for ቸ."},
    {"fidel": "ኀ", "name": "Hha (ኀይል / Hayl)", "orders": "ኀ ኁ ኂ ኃ ኄ ኅ ኆ", "fingers": [0.7, 0.8, 0.4, 0.0, 0.0],
     "instruction": "Hold Index and Middle curved outward with Thumb tucked at the side."},
    {"fidel": "ነ", "name": "Ne (ነገ / Nege)", "orders": "ነ ኑ ኒ ና ኔ ን ኖ", "fingers": [0.3, 0.3, 0.3, 0.0, 0.0],
     "instruction": "Drape TWO fingers (Index and Middle) over your tucked thumb ('N' handshape)."},
    {"fidel": "ኘ", "name": "Nye (ኛ / Enya)", "orders": "ኘ ኙ ኚ ኛ ኜ ኝ ኞ", "fingers": [0.3, 0.4, 0.4, 0.0, 0.0],
     "instruction": "Start with the 'ነ' handshape and add a small top wave of the wrist for the crown of ኘ."},
    {"fidel": "አ", "name": "A (አበባ / Abeba)", "orders": "አ ኡ ኢ ኣ ኤ እ ኦ", "fingers": [0.8, 0.0, 0.0, 0.0, 0.0],
     "instruction": "Make a closed fist with your Thumb upright along the side of your index finger ('A' handshape)."},
    {"fidel": "ከ", "name": "Ke (ከተማ / Ketema)", "orders": "ከ ኩ ኪ ካ ኬ ክ ኮ", "fingers": [0.7, 1.0, 0.8, 0.0, 0.0],
     "instruction": "Raise Index and Middle fingers in a 'V' with your Thumb placed between them ('K' handshape)."},
    {"fidel": "ኸ", "name": "Khe (ኸ)", "orders": "ኸ ኹ ኺ ኻ ኼ ኽ ኾ", "fingers": [0.7, 1.0, 0.8, 0.0, 0.0],
     "instruction": "Form the 'ከ' ('K') handshape and rotate the wrist slightly forward."},
    {"fidel": "ወ", "name": "We (ውሃ / Wiha)", "orders": "ወ ዉ ዊ ዋ ዌ ው ዎ", "fingers": [0.0, 1.0, 1.0, 1.0, 0.0],
     "instruction": "Extend THREE fingers (Index, Middle, Ring) upright in a 'W' shape (also matches the 3 chambers of ወ)."},
    {"fidel": "ዐ", "name": "Ayn (ዓይን / Ayn)", "orders": "ዐ ዑ ዒ ዓ ዔ ዕ ዖ", "fingers": [0.6, 0.6, 0.0, 0.0, 0.0],
     "instruction": "Curve Thumb and Index into a small circle representing the round eye shape of ዐ."},
    {"fidel": "ዘ", "name": "Ze (ዘመን / Zemen)", "orders": "ዘ ዙ ዚ ዛ ዜ ዝ ዞ", "fingers": [0.0, 1.0, 1.0, 0.0, 0.0],
     "instruction": "Extend Index finger (or two upright fingers for the two pillars of ዘ) and trace a short 'Z' stroke."},
    {"fidel": "ዠ", "name": "Zhe (ዥብ / Zhib)", "orders": "ዠ ዡ ዢ ዣ ዤ ዥ ዦ", "fingers": [0.0, 1.0, 1.0, 0.0, 0.0],
     "instruction": "Use two fingers to trace the 'Z' motion for ዠ."},
    {"fidel": "የ", "name": "Ye (የኔ / Yene)", "orders": "የ ዩ ዪ ያ ዬ ይ ዮ", "fingers": [1.0, 0.0, 0.0, 0.0, 1.0],
     "instruction": "Extend THUMB and PINKY finger wide ('Y' handshape) while curling the middle three fingers."},
    {"fidel": "ደ", "name": "De (ደህና / Dehna)", "orders": "ደ ዱ ዲ ዳ ዴ ድ ዶ", "fingers": [0.4, 1.0, 0.3, 0.3, 0.3],
     "instruction": "Point ONLY your INDEX finger straight up while Middle, Ring, and Pinky touch the Thumb ('D' handshape)."},
    {"fidel": "ጀ", "name": "Je (ጀግና / Jegna)", "orders": "ጀ ጁ ጂ ጃ ጄ ጅ ጆ", "fingers": [0.0, 0.0, 0.0, 0.0, 1.0],
     "instruction": "Raise your PINKY finger and trace a 'J' curve in the air."},
    {"fidel": "ገ", "name": "Ge (ገበያ / Gebeya)", "orders": "ገ ጉ ጊ ጋ ጌ ግ ጎ", "fingers": [0.7, 0.8, 0.0, 0.0, 0.0],
     "instruction": "Extend Index finger and Thumb sideways ('G' handshape, matching the hook of ገ)."},
    {"fidel": "ጠ", "name": "T'e (ጤና / Tena)", "orders": "ጠ ጡ ጢ ጣ ጤ ጥ ጦ", "fingers": [0.5, 1.0, 1.0, 1.0, 0.0],
     "instruction": "Hold three fingers slightly curved downward like the three legs of ጠ."},
    {"fidel": "ጨ", "name": "Ch'e (ጨረቃ / Chereka)", "orders": "ጨ ጩ ጪ ጫ ጬ ጭ ጮ", "fingers": [0.6, 0.6, 0.6, 0.6, 0.0],
     "instruction": "Curve four fingers and tap the thumb to represent the triple-looped ጨ."},
    {"fidel": "ጰ", "name": "P'e (ጳጳስ / Papas)", "orders": "ጰ ጹ ጺ ጻ ጼ ጽ ጾ", "fingers": [0.7, 0.8, 0.6, 0.0, 0.0],
     "instruction": "Form the downward 'P' handshape with a firm pinch of the thumb and middle finger."},
    {"fidel": "ጸ", "name": "Ts'e (ጸሐይ / Tsehay)", "orders": "ጸ ጹ ጺ ጻ ጼ ጽ ጾ", "fingers": [0.5, 0.7, 0.7, 0.0, 0.0],
     "instruction": "Hold Index and Middle bent forward above the thumb (matching the loop and two legs of ጸ)."},
    {"fidel": "ፀ", "name": "Ts'e (ፀሐይ / Tsehay)", "orders": "ፀ ፁ ፂ ፃ ፄ ፅ ፆ", "fingers": [0.5, 0.5, 0.5, 0.5, 0.5],
     "instruction": "Form a round 'O' circle with a central thumb bar representing the sun symbol ፀ."},
    {"fidel": "ፈ", "name": "Fe (ፍቅር / Fikir)", "orders": "ፈ ፉ ፊ ፋ ፌ ፍ ፎ", "fingers": [0.4, 0.4, 1.0, 1.0, 1.0],
     "instruction": "Touch Index tip and Thumb tip together while holding Middle, Ring, and Pinky straight up ('F' handshape)."},
    {"fidel": "ፐ", "name": "Pe (ፖሊስ / Police)", "orders": "ፐ ፑ ፒ ፓ ፔ ፕ ፖ", "fingers": [0.7, 0.8, 0.6, 0.0, 0.0],
     "instruction": "Form the 'K' handshape and tilt your wrist downward ('P' handshape)."}
]

AMHARIC_DAYS_DB = [
    {"id": 0, "amharic": "ሰኞ (Segno)", "english": "Monday (1st Workday)",
     "voice_script": "Segno! Monday.", "fingers": [0.0, 0.0, 0.0, 0.0, 0.0],
     "how_to_sign": "Use the Ethiopian S2 handshape, then shake the hand left and right."},
    {"id": 1, "amharic": "ማክሰኞ (Maksegno)", "english": "Tuesday (2nd Workday)",
     "voice_script": "Maksegno! Tuesday.", "fingers": [0.0, 0.0, 0.0, 0.0, 1.0],
     "how_to_sign": "Form the Ethiopian M handshape and shake the hand left and right."},
    {"id": 2, "amharic": "ረቡዕ / ሮብ (Rebu / Rob)", "english": "Wednesday (3rd Workday)",
     "voice_script": "Rebu! Wednesday.", "fingers": [0.0, 1.0, 1.0, 0.0, 0.0],
     "how_to_sign": "Cross the index and middle fingers in the Ethiopian R handshape, then shake left and right."},
    {"id": 3, "amharic": "ሐሙስ (Hamus)", "english": "Thursday (4th Workday)",
     "voice_script": "Hamus! Thursday.", "fingers": [0.0, 1.0, 1.0, 0.0, 0.0],
     "how_to_sign": "Form the Ethiopian H2 handshape and shake the hand left and right."},
    {"id": 4, "amharic": "አርብ (Arb)", "english": "Friday (5th Workday)",
     "voice_script": "Arb! Friday.", "fingers": [0.0, 0.0, 1.0, 1.0, 1.0],
     "how_to_sign": "Form the Ethiopian F handshape and shake the hand left and right."},
    {"id": 5, "amharic": "ቅዳሜ (Kidame)", "english": "Saturday (Weekend)",
     "voice_script": "Kidame! Saturday.", "fingers": [1.0, 1.0, 0.0, 0.0, 0.0],
     "how_to_sign": "Form the Ethiopian Q handshape and shake the hand left and right."},
    {"id": 6, "amharic": "እሁድ / ሰንበት (Ehud / Senbet)", "english": "Sunday (Rest Day)",
     "voice_script": "Ehud! Sunday.", "fingers": [1.0, 1.0, 0.0, 0.0, 0.0],
     "how_to_sign": "Use both Ethiopian G handshapes and move both hands in circles."}
]

AMHARIC_NUMBERS_DB = [
    {"num": "1", "geez": "፩", "amharic": "አንድ (And)", "voice_script": "And! Number One.",
     "fingers": [0.0, 1.0, 0.0, 0.0, 0.0], "how_to_sign": "Hold ONLY your INDEX finger straight up (other fingers curled)."},
    {"num": "2", "geez": "፪", "amharic": "ሁለት (Hulet)", "voice_script": "Hulet! Number Two.",
     "fingers": [0.0, 1.0, 1.0, 0.0, 0.0], "how_to_sign": "Hold INDEX and MIDDLE fingers up in a 'V' shape."},
    {"num": "3", "geez": "፫", "amharic": "ሶስት (Sost)", "voice_script": "Sost! Number Three.",
     "fingers": [1.0, 1.0, 1.0, 0.0, 0.0], "how_to_sign": "Extend THUMB, INDEX, and MIDDLE; curl Ring and Pinky."},
    {"num": "4", "geez": "፬", "amharic": "አራት (Arat)", "voice_script": "Arat! Number Four.",
     "fingers": [0.0, 1.0, 1.0, 1.0, 1.0], "how_to_sign": "Hold 4 fingers (Index, Middle, Ring, Pinky) straight up; fold Thumb in."},
    {"num": "5", "geez": "፭", "amharic": "አምስት (Amist)", "voice_script": "Amist! Number Five.",
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "how_to_sign": "Spread all 5 fingers wide open on one hand."},
    {"num": "6", "geez": "፮", "amharic": "ስድስት (Sidist)", "voice_script": "Sidist! Number Six.",
     "fingers": [0.4, 1.0, 1.0, 1.0, 0.4], "how_to_sign": "Touch your THUMB tip to your PINKY tip while holding Index, Middle, and Ring straight up ('W' shape)."},
    {"num": "7", "geez": "፯", "amharic": "ሰባት (Sebat)", "voice_script": "Sebat! Number Seven.",
     "fingers": [0.4, 1.0, 1.0, 0.4, 1.0], "how_to_sign": "Touch your THUMB tip to your RING finger tip while holding Index, Middle, and Pinky up."},
    {"num": "8", "geez": "፰", "amharic": "ስምንት (Simint)", "voice_script": "Simint! Number Eight.",
     "fingers": [0.4, 1.0, 0.4, 1.0, 1.0], "how_to_sign": "Touch your THUMB tip to your MIDDLE finger tip while holding Index, Ring, and Pinky up."},
    {"num": "9", "geez": "፱", "amharic": "ዘጠኝ (Zetegn)", "voice_script": "Zetegn! Number Nine.",
     "fingers": [0.4, 0.4, 1.0, 1.0, 1.0], "how_to_sign": "Touch your THUMB tip to your INDEX finger tip ('F' shape) while Middle, Ring, and Pinky are up."},
    {"num": "10", "geez": "፲", "amharic": "አስር (Asir)", "voice_script": "Asir! Number Ten.",
     "fingers": [1.0, 0.0, 0.0, 0.0, 0.0], "how_to_sign": "Make a thumbs-up and shake it side to side; the camera waits for the motion."},
    {"num": "20", "geez": "፳", "amharic": "ሃያ (Haya)", "voice_script": "Haya! Number Twenty.",
     "fingers": [0.7, 0.7, 0.0, 0.0, 0.0], "how_to_sign": "Pinch your INDEX finger and THUMB together twice (like a bird beak tapping)."},
    {"num": "30", "geez": "፴", "amharic": "ሰላሳ (Selasa)", "voice_script": "Selasa! Number Thirty.",
     "fingers": [0.7, 0.8, 0.8, 0.0, 0.0], "how_to_sign": "Extend Thumb, Index, and Middle ('3') and bring them together to touch twice."},
    {"num": "40", "geez": "፵", "amharic": "አርባ (Arba)", "voice_script": "Arba! Number Forty.",
     "fingers": [0.0, 1.0, 1.0, 1.0, 1.0], "how_to_sign": "Flash 4 fingers ('4') followed by a closed '0' circle."},
    {"num": "50", "geez": "፶", "amharic": "ሃምሳ (Hamsa)", "voice_script": "Hamsa! Number Fifty.",
     "fingers": [1.0, 1.0, 1.0, 1.0, 1.0], "how_to_sign": "Flash 5 open fingers ('5') followed by a closed '0' circle."},
    {"num": "60", "geez": "፷", "amharic": "ስልሳ (Silsa)", "voice_script": "Silsa! Number Sixty.",
     "fingers": [0.4, 1.0, 1.0, 1.0, 0.4], "how_to_sign": "Form the '6' handshape (Thumb touching Pinky) and tap into an '0' shape."},
    {"num": "70", "geez": "፸", "amharic": "ሰባ (Seba)", "voice_script": "Seba! Number Seventy.",
     "fingers": [0.4, 1.0, 1.0, 0.4, 1.0], "how_to_sign": "Form the '7' handshape (Thumb touching Ring finger) and tap into an '0' shape."},
    {"num": "80", "geez": "፹", "amharic": "ሰማንያ (Semanya)", "voice_script": "Semanya! Number Eighty.",
     "fingers": [0.4, 1.0, 0.4, 1.0, 1.0], "how_to_sign": "Form the '8' handshape (Thumb touching Middle finger) and tap into an '0' shape."},
    {"num": "90", "geez": "፺", "amharic": "ዘጠና (Zetena)", "voice_script": "Zetena! Number Ninety.",
     "fingers": [0.4, 0.4, 1.0, 1.0, 1.0], "how_to_sign": "Form the '9' handshape (Thumb touching Index finger) and close into '0'."},
    {"num": "100", "geez": "፻", "amharic": "አንድ መቶ (And Meto)", "voice_script": "And Meto! One Hundred.",
     "fingers": [0.6, 0.6, 0.6, 0.6, 0.6], "how_to_sign": "Show 1 Index finger ('1') and then form a 'C' handshape (Roman C = 100!)."},
    {"num": "1000", "geez": "፲፻", "amharic": "አንድ ሺህ (And Shih)", "voice_script": "And Shih! One Thousand.",
     "fingers": [0.3, 0.3, 0.3, 0.3, 0.0], "how_to_sign": "Show '1' then tap the fingertips of an 'M' handshape (3 fingers) into your open palm."}
]

ENGLISH_NUMBER_WORDS = {
    "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
    "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine", "10": "Ten",
    "20": "Twenty", "30": "Thirty", "40": "Forty", "50": "Fifty",
    "60": "Sixty", "70": "Seventy", "80": "Eighty", "90": "Ninety",
    "100": "One hundred", "1000": "One thousand",
}
for number_item in AMHARIC_NUMBERS_DB:
    number_item["english_word"] = ENGLISH_NUMBER_WORDS[number_item["num"]]


class TextToGestureCompiler:
    """Compile known vocabulary and spell unknown words into drawable handshape steps."""
    def __init__(self):
        self.fidel_map = {}
        self.order_motions = ("STEADY", "SHIFT_RIGHT", "SHIFT_DOWN", "RAISE_UP",
                              "CIRCLE", "NOD_UP_DOWN", "FORWARD_ARC")
        for index, item in enumerate(AMHARIC_FIDEL_DB):
            for order, char in enumerate(item["orders"].split()):
                self.fidel_map[char] = (index, order)
        self.asl_map = {item["letter"]: item for item in ASL_ALPHABET_DB}
        self.aliases = {}
        self.max_words = 1
        for index, item in enumerate(SIGN_DATABASE):
            for alias in self._aliases(item.get("amharic", ""), item.get("english", ""), item.get("phonetic", "")):
                self._add_alias(alias, ("phrase", index))
        for index, item in enumerate(US_ENGLISH_PHRASES_DB):
            self._add_alias(item.get("phrase", ""), ("us_phrase", index))
            for alias in set(item.get("keywords", [])) | self._aliases(item.get("phrase", "")):
                self._add_alias(alias, ("us_phrase", index))
        for index, item in enumerate(AMHARIC_DAYS_DB):
            for alias in self._aliases(item.get("amharic", ""), item.get("english", "")):
                self._add_alias(alias, ("day", index))
        for index, item in enumerate(AMHARIC_NUMBERS_DB):
            for alias in (item["num"], item["geez"], item["english_word"],
                          item["amharic"], item["amharic"].split("(")[-1].rstrip(")")):
                self._add_alias(alias, ("number", index))

    @staticmethod
    def _normalize(text):
        return " ".join(re.sub(r"[^\w\u1200-\u137f]+", " ", str(text).lower()).split())

    @classmethod
    def _aliases(cls, *values):
        result = set()
        for value in values:
            for variant in str(value).split("/"):
                normalized = cls._normalize(variant.split("(")[0])
                if normalized:
                    result.add(normalized)
                # Parenthesized transliteration is a useful independent alias.
                match = re.search(r"\(([^)]*)\)", variant)
                if match and cls._normalize(match.group(1)):
                    result.add(cls._normalize(match.group(1)))
        return result

    def _add_alias(self, alias, target):
        normalized = self._normalize(alias)
        if normalized:
            self.aliases[normalized] = target
            self.max_words = max(self.max_words, len(normalized.split()))

    @staticmethod
    def _phrase_step(index):
        item = SIGN_DATABASE[index]
        features = item.get("features", [0] * 10)
        instruction = item["how_to_sign"].lower()
        motion = next((name for cue, name in (("wave", "SALUTE_WAVE"), ("shake", "SHAKE_SIDE"),
                       ("circle", "CIRCLE"), ("raise", "RAISE_UP"), ("forward", "FORWARD_ARC"),
                       ("tap", "TAP_TEMPLE"), ("clap", "CLAP_PALMS")) if cue in instruction), "STEADY")
        return {"badge": "KNOWN PHRASE", "symbol": item["amharic"].split("(")[0].strip()[:4],
                "title": f"{item['amharic']} — {item['english']}", "subtitle": item["how_to_sign"],
                "fingers": features[:5], "hands": 2 if len(features) > 6 and features[6] > 0.5 else 1,
                "motion": motion, "amharic": item["amharic"], "english": item["english"],
                "pronunciation": item.get("phonetic", item["amharic"]), "step_audio_lang": None}

    @staticmethod
    def _us_phrase_step(index):
        item = US_ENGLISH_PHRASES_DB[index]
        return {"badge": f"ASL ENGLISH PHRASE · {item['category']}",
                "symbol": item["symbol"], "title": item["phrase"],
                "subtitle": item["how_to_sign"], "fingers": item["fingers"],
                "hands": item["hands"], "motion": item["motion"],
                "amharic": item["amharic_sub"], "english": item["phrase"],
                "pronunciation": item["phrase"], "step_audio_lang": "English"}

    @staticmethod
    def _day_step(index):
        item = AMHARIC_DAYS_DB[index]
        return {"badge": "ETHIOPIAN WEEKDAY", "symbol": item["amharic"].split("(")[0].strip()[:3],
                "title": f"{item['amharic']} — {item['english']}", "subtitle": item["how_to_sign"],
                "fingers": item["fingers"], "hands": 2 if index == 6 else 1,
                "motion": "CIRCLE" if index == 6 else "SHAKE_SIDE", "amharic": item["amharic"],
                "english": item["english"].split("(")[0].strip(),
                "pronunciation": item["amharic"].split("(")[-1].rstrip(")"), "step_audio_lang": None}

    @staticmethod
    def _number_step(index):
        item = AMHARIC_NUMBERS_DB[index]
        return {"badge": "AMHARIC NUMBER", "symbol": item["num"],
                "title": f"{item['num']} ({item['geez']}) — {item['amharic']}",
                "subtitle": item["how_to_sign"], "fingers": item["fingers"], "hands": 1,
                "motion": "SHAKE_SIDE" if item["num"] == "10" else "STEADY",
                "amharic": item["amharic"], "english": item["english_word"],
                "pronunciation": item["amharic"].split("(")[-1].rstrip(")"), "step_audio_lang": None}

    def compile_sentence(self, text):
        raw = str(text).strip()
        if not raw:
            return []
        words = raw.split()
        steps = []
        i = 0
        while i < len(words):
            found = None
            used = 0
            for size in range(min(self.max_words, len(words) - i), 0, -1):
                key = self._normalize(" ".join(words[i:i + size]))
                if key in self.aliases:
                    found, used = self.aliases[key], size
                    break
            if found:
                kind, index = found
                steps.append({"phrase": self._phrase_step, "us_phrase": self._us_phrase_step,
                              "day": self._day_step,
                              "number": self._number_step}[kind](index))
                i += used
                continue
            token = re.sub(r"[^\w\u1200-\u137f]", "", words[i])
            for char in token:
                if char in self.fidel_map:
                    f_index, order = self.fidel_map[char]
                    item = AMHARIC_FIDEL_DB[f_index]
                    steps.append({"badge": "AMHARIC FIDEL LETTER", "symbol": char,
                                  "title": f"Fidel {char} — {item['name']}",
                                  "subtitle": f"Order {order + 1}: {item['orders'].split()[order]} · {item['instruction']}",
                                  "fingers": item["fingers"], "hands": 1,
                                  "motion": self.order_motions[order], "amharic": char,
                                  "english": item["name"].split("(")[0].strip(),
                                  "pronunciation": item["name"].split("(")[0].strip(), "step_audio_lang": "Amharic"})
                elif char.upper() in self.asl_map:
                    item = self.asl_map[char.upper()]
                    steps.append({"badge": "ASL FINGER-SPELLING", "symbol": item["letter"],
                                  "title": f"ASL letter {item['letter']}",
                                  "subtitle": f"{item['instruction']} Tip: {item['tip']}",
                                  "fingers": item["fingers"], "hands": 1,
                                  "motion": "CIRCLE" if item["letter"] in ("J", "Z") else "STEADY",
                                  "amharic": item["letter"], "english": item["letter"],
                                  "pronunciation": item["letter"], "step_audio_lang": "English"})
                elif char in ENGLISH_NUMBER_WORDS:
                    index = next((n for n, item in enumerate(AMHARIC_NUMBERS_DB) if item["num"] == char), None)
                    if index is not None:
                        steps.append(self._number_step(index))
            i += 1
        return steps


class AmharicNumberRecognizer:
    """Recognize unambiguous one-hand counting poses for numbers 1 through 10."""
    STATIC_POSES = {
        "1": (0, 1, 0, 0, 0),
        "2": (0, 1, 1, 0, 0),
        "3": (1, 1, 1, 0, 0),
        "4": (0, 1, 1, 1, 1),
        "5": (1, 1, 1, 1, 1),
        "10": (1, 0, 0, 0, 0),
    }

    def __init__(self):
        self.thumb_up_motion = deque(maxlen=12)

    @staticmethod
    def _points(hand_landmarks):
        return np.asarray([[landmark.x, landmark.y] for landmark in hand_landmarks.landmark], dtype=np.float32)

    def recognize(self, hand_landmarks_list):
        if len(hand_landmarks_list) != 1:
            self.thumb_up_motion.clear()
            return None, 0.0
        points = self._points(hand_landmarks_list[0])
        scores, palm_width = ASLAlphabetRecognizer._finger_scores(points)
        # 6-9 use thumb-to-fingertip contact with the other three fingers extended.
        contact_targets = {"6": 20, "7": 16, "8": 12, "9": 8}
        for value, target in contact_targets.items():
            contact = np.linalg.norm(points[4] - points[target]) / palm_width
            other_indices = [idx for idx in (8, 12, 16, 20) if idx != target]
            if contact < 0.34 and all(scores[(8, 12, 16, 20).index(idx) + 1] > 0.58 for idx in other_indices):
                self.thumb_up_motion.clear()
                return value, float(min(0.99, 0.72 + (0.34 - contact)))

        # Require clearly curled or clearly extended fingers. Unclear shapes stay unclassified.
        states = []
        for score in scores:
            if score >= 0.64:
                states.append(1)
            elif score <= 0.33:
                states.append(0)
            else:
                self.thumb_up_motion.clear()
                return None, 0.0
        for value, target in self.STATIC_POSES.items():
            if tuple(states) == target:
                if value == "10":
                    now = time.monotonic()
                    self.thumb_up_motion.append((now, float(points[0, 0])))
                    recent = [x for timestamp, x in self.thumb_up_motion if now - timestamp <= 0.8]
                    deltas = np.diff(recent)
                    directions = [int(np.sign(delta)) for delta in deltas if abs(delta) > 0.008]
                    reversals = sum(a != b for a, b in zip(directions, directions[1:]))
                    if len(recent) < 6 or np.ptp(recent) < 0.035 or reversals < 2:
                        return None, 0.0
                else:
                    self.thumb_up_motion.clear()
                return value, float(max(0.60, 1.0 - np.mean(np.abs(scores - np.asarray(target)))))
        self.thumb_up_motion.clear()
        return None, 0.0

class ASLAlphabetRecognizer:
    """Conservative ASL fingerspelling matcher with explicit pose and motion checks."""
    DYNAMIC_LETTERS = {"J", "Z"}
    WEIGHTS = np.array([1.4, 1.2, 1.0, 1.0, 1.0], dtype=np.float32)
    motion_history = deque(maxlen=32)
    pending_j_since = None

    @staticmethod
    def _finger_scores(points):
        palm_width = np.linalg.norm(points[5] - points[17]) + 1e-6
        thumb_ratio = np.linalg.norm(points[4] - points[17]) / palm_width
        thumb = float(np.clip((thumb_ratio - 0.42) / 1.0, 0.0, 1.0))
        scores = [thumb]
        for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
            incoming = points[mcp] - points[pip]
            outgoing = points[tip] - points[pip]
            denom = np.linalg.norm(incoming) * np.linalg.norm(outgoing) + 1e-6
            angle = math.degrees(math.acos(float(np.clip(np.dot(incoming, outgoing) / denom, -1.0, 1.0))))
            angle_score = np.clip((angle - 105.0) / 65.0, 0.0, 1.0)
            reach = np.linalg.norm(points[tip] - points[0]) / (np.linalg.norm(points[pip] - points[0]) + 1e-6)
            reach_score = np.clip((reach - 0.98) / 0.40, 0.0, 1.0)
            scores.append(float(0.72 * angle_score + 0.28 * reach_score))
        return np.asarray(scores, dtype=np.float32), palm_width

    @staticmethod
    def _segments_cross(a, b, c, d):
        def orient(p, q, r):
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0

    @classmethod
    def _dynamic_letter(cls, points, scores, palm_width, now):
        pinky_pose = scores[1] < 0.40 and scores[2] < 0.40 and scores[3] < 0.40 and scores[4] > 0.62
        thumb_covers_fingers = min(np.linalg.norm(points[4] - points[i]) / palm_width for i in (12, 16, 20)) < 0.50
        index_pose = (scores[1] > 0.66 and scores[2] < 0.40 and scores[3] < 0.40
                      and scores[4] < 0.40 and not thumb_covers_fingers)
        pose = "J" if pinky_pose else "Z" if index_pose else None
        if pose is None:
            cls.pending_j_since = None
            return None, 0.0
        if pose == "J" and cls.pending_j_since is None:
            cls.pending_j_since = now
        tip_index = 20 if pose == "J" else 8
        cls.motion_history.append((now, points[tip_index].copy(), palm_width, pose))
        recent = [(p, w) for t, p, w, candidate in cls.motion_history
                  if now - t <= 1.0 and candidate == pose]
        if len(recent) < 7:
            return None, 0.0
        coords = np.asarray([p for p, _ in recent])
        width = float(np.mean([w for _, w in recent]))
        xspan, yspan = float(np.ptp(coords[:, 0])), float(np.ptp(coords[:, 1]))
        if pose == "J":
            deltas = np.diff(coords, axis=0)
            vertical = [np.sign(d[1]) for d in deltas if abs(d[1]) > 0.012 * width]
            reversal = sum(a != b for a, b in zip(vertical, vertical[1:]))
            if yspan > 0.16 * width and xspan > 0.05 * width and reversal >= 1:
                return "J", 0.82
        else:
            deltas = np.diff(coords, axis=0)
            directions = [int(np.sign(d[0])) for d in deltas if abs(d[0]) > 0.012 * width]
            turns = sum(a != b for a, b in zip(directions, directions[1:]))
            if xspan > 0.22 * width and yspan > 0.10 * width and turns >= 2:
                return "Z", 0.82
        return None, 0.0

    @classmethod
    def recognize(cls, hand_landmarks_list):
        if len(hand_landmarks_list) != 1:
            cls.motion_history.clear()
            return None, 0.0
        points = np.asarray(
            [[landmark.x, landmark.y] for landmark in hand_landmarks_list[0].landmark],
            dtype=np.float32,
        )
        scores, palm_width = cls._finger_scores(points)
        spread = float(np.linalg.norm(points[8] - points[12]) / palm_width)
        thumb_gaps = np.asarray([np.linalg.norm(points[4] - points[i]) / palm_width for i in (8, 12, 16, 20)])
        index_vector = points[8] - points[5]
        horizontal_index = abs(index_vector[0]) > abs(index_vector[1]) * 1.20
        downward_index = index_vector[1] > abs(index_vector[0]) * 1.20

        now = time.monotonic()
        dynamic, dynamic_confidence = cls._dynamic_letter(points, scores, palm_width, now)
        if dynamic:
            return dynamic, dynamic_confidence
        if (scores[1] < 0.40 and scores[2] < 0.40 and scores[3] < 0.40 and scores[4] > 0.62
                and cls.pending_j_since is not None and now - cls.pending_j_since < 0.55):
            # I and J share one handshape; allow a moving J time to finish before labeling I.
            return None, 0.0

        # Reject or distinguish letters whose basic finger counts are identical.
        crossed = cls._segments_cross(points[6], points[8], points[10], points[12])
        extended = scores[1:] > 0.58
        ranked = []
        for item in ASL_ALPHABET_DB:
            letter = item["letter"]
            if letter in cls.DYNAMIC_LETTERS:
                continue
            if letter == "R" and not crossed:
                continue
            if letter == "U" and spread > 0.48:
                continue
            if letter == "V" and spread <= 0.48:
                continue
            if letter == "F" and not (thumb_gaps[0] < 0.48 and np.all(extended[1:])):
                continue
            if letter == "O" and (np.min(thumb_gaps) > 0.55 or np.any((scores[1:] < 0.20) | (scores[1:] > 0.78))):
                continue
            if letter == "C" and (np.min(thumb_gaps) < 0.45 or np.max(thumb_gaps) > 1.10):
                continue
            if letter == "D" and (scores[1] < 0.65 or np.any(scores[2:] > 0.46)
                                   or np.min(thumb_gaps[1:]) > 0.50):
                continue
            if letter == "B" and (not np.all(extended) or scores[0] > 0.48 or spread > 0.58):
                continue
            if letter == "G" and not (horizontal_index and scores[0] > 0.55 and scores[1] > 0.60
                                       and np.all(scores[2:] < 0.43)):
                continue
            if letter == "H" and not (horizontal_index and scores[1] > 0.60 and scores[2] > 0.60
                                       and np.all(scores[3:] < 0.43)):
                continue
            if letter == "L" and not (not horizontal_index and scores[0] > 0.60 and scores[1] > 0.60
                                       and np.all(scores[2:] < 0.43)):
                continue
            if letter == "P" and not (downward_index and scores[1] > 0.60 and scores[2] > 0.45
                                       and scores[0] > 0.35 and np.all(scores[3:] < 0.48)):
                continue
            if letter == "Q" and not (downward_index and scores[0] > 0.55 and scores[1] > 0.60
                                       and np.all(scores[2:] < 0.43)):
                continue
            if letter == "X" and not (0.23 < scores[1] < 0.75 and np.all(scores[2:] < 0.43)):
                continue
            if letter == "Y" and not (scores[0] > 0.62 and scores[4] > 0.62
                                       and np.all(scores[1:4] < 0.43)):
                continue
            distance = float(np.average(np.abs(scores - np.asarray(item["fingers"])), weights=cls.WEIGHTS))
            ranked.append((distance, item))

        ranked.sort(key=lambda candidate: candidate[0])
        if not ranked:
            return None, 0.0
        distance, item = ranked[0]
        confidence = max(0.0, 1.0 - distance)
        margin = (ranked[1][0] - distance) if len(ranked) > 1 else 1.0
        # The feature model uses camera landmarks, so allow modest score margins
        # after the recognizer's pose-specific checks instead of rejecting most
        # ordinary webcam handshapes as ambiguous.
        if confidence < 0.58 or margin < 0.015:
            return None, confidence
        return item["letter"], confidence


class AmharicDayRecognizer:
    """Motion-gated weekday matcher based on the Ethiopian day-sign notation."""
    def __init__(self):
        self.motion = deque(maxlen=18)

    @staticmethod
    def _points(hand):
        return np.asarray([[p.x, p.y] for p in hand.landmark], dtype=np.float32)

    def reset(self):
        self.motion.clear()

    def recognize(self, hands):
        now = time.monotonic()
        if not hands:
            self.reset()
            return None, 0.0
        shapes = []
        centers = []
        for hand in hands:
            points = self._points(hand)
            scores, palm_width = ASLAlphabetRecognizer._finger_scores(points)
            extended = scores[1:] > 0.58
            curled = scores[1:] < 0.40
            crossed = ((points[8, 0] - points[6, 0]) * (points[12, 0] - points[10, 0])) < 0
            thumb_index_gap = np.linalg.norm(points[4] - points[8]) / palm_width
            # Keep the matching strict: intermediate/occluded poses are rejected.
            code = None
            if np.all(curled) and scores[0] < 0.40:
                code = "S2"
            elif extended[0] and extended[1] and curled[2] and curled[3] and crossed:
                code = "r"
            elif extended[0] and extended[1] and curled[2] and curled[3] and not crossed:
                code = "H2" if abs(float(scores[1] - scores[2])) < 0.3 else None
            elif thumb_index_gap < 0.34 and np.all(extended[1:]):
                code = "f"
            elif scores[0] > 0.58 and extended[0] and np.all(curled[1:]):
                code = "q"
            elif scores[0] > 0.58 and np.all(curled):
                # M is recognized by thumb folded beneath the middle/ring fingers.
                if points[4, 1] > min(points[12, 1], points[16, 1]):
                    code = "m"
            shapes.append(code)
            centers.append(np.mean(points[[0, 5, 9, 13, 17]], axis=0))

        # Sunday is the only two-handed day: paired G-like hands trace circles.
        if len(hands) == 2 and all(shape == "q" for shape in shapes):
            # Track one hand: averaging opposite circular paths can cancel motion.
            center = centers[0]
            self.motion.append((now, center[0], center[1]))
            recent = [(x, y) for t, x, y in self.motion if now - t <= 1.1]
            if len(recent) >= 8:
                coords = np.asarray(recent)
                if np.ptp(coords[:, 0]) > 0.035 and np.ptp(coords[:, 1]) > 0.025:
                    return 6, 0.80
            return None, 0.0

        if len(hands) != 1 or shapes[0] is None:
            self.reset()
            return None, 0.0
        center = centers[0]
        self.motion.append((now, float(center[0]), float(center[1])))
        recent = [(t, x) for t, x, _ in self.motion if now - t <= 0.85]
        if len(recent) < 6:
            return None, 0.0
        xs = np.asarray([x for _, x in recent])
        deltas = np.diff(xs)
        directions = [int(np.sign(d)) for d in deltas if abs(d) > 0.006]
        reversals = sum(a != b for a, b in zip(directions, directions[1:]))
        if np.ptp(xs) < 0.035 or reversals < 2:
            return None, 0.0
        index_by_code = {"S2": 0, "m": 1, "r": 2, "H2": 3, "f": 4, "q": 5}
        return index_by_code[shapes[0]], 0.84


# =========================================================================================
# 2. PRE-TRAINED AI MODEL GENERATOR & BIOMECHANICAL FEATURE EXTRACTOR
# =========================================================================================
class SignLanguageAIEngine:
    def __init__(self, model_path="pretrained_30_signs_model.pkl"):
        self.model_path = model_path
        self.model = None
        self.accuracy = None
        self.confusion_mat = None
        self.load_or_build_pretrained_model()

    def load_or_build_pretrained_model(self):
        """
        Automatically synthesizes 15,000 realistic biomechanical landmark feature vectors
        with natural human hand variance and trains a Random Forest classifier.
        Saves the trained model to disk so startup is instant!
        """
        if not SKLEARN_AVAILABLE:
            print("[INFO] scikit-learn not found; using direct Euclidean/Cosine Kinematic Matcher.")
            return

        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, "rb") as f:
                    saved = pickle.load(f)
                    self.model = saved["model"]
                    self.accuracy = saved["accuracy"]
                    print("[AI ENGINE] Loaded legacy synthetic 30-sign prototype model.")
                    return
            except Exception as e:
                print(f"[WARN] Rebuilding model file: {e}")

        print("[AI ENGINE] Generating 15,000 Biomechanical Sign Samples & Pre-Training Random Forest Model...")
        np.random.seed(42)
        X, y = [], []
        samples_per_class = 500  # 30 classes * 500 = 15,000 samples

        for item in SIGN_DATABASE:
            base_vec = np.array(item["features"], dtype=np.float32)
            label = item["id"]
            for _ in range(samples_per_class):
                noise = np.random.normal(0, 0.11, size=base_vec.shape)
                # Keep two_hands indicator sharper
                noise[6] = np.random.normal(0, 0.05)
                sample = np.clip(base_vec + noise, 0.0, 1.0)
                X.append(sample)
                y.append(label)

        X = np.array(X)
        y = np.array(y)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        clf = RandomForestClassifier(n_estimators=120, max_depth=16, random_state=42, n_jobs=-1)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        self.confusion_mat = confusion_matrix(y_test, y_pred)
        self.model = clf

        try:
            with open(self.model_path, "wb") as f:
                pickle.dump({"model": self.model, "accuracy": self.accuracy}, f)
            print(f"[AI ENGINE] Saved legacy synthetic prototype model -> {self.model_path}")
        except Exception as e:
            print(f"[WARN] Could not save model file: {e}")

    @staticmethod
    def extract_hand_features(hand_landmarks_list, image_w, image_h):
        """
        Extracts the 10-dimensional scale-invariant biomechanical feature vector
        from MediaPipe hand landmarks:
          [Thumb, Index, Middle, Ring, Pinky, HeightZone, TwoHands, HandDist, Motion, PalmUp]
        """
        if not hand_landmarks_list:
            return None

        # Sort hands so the highest hand (or primary hand) is first
        hands_pts = []
        for hl in hand_landmarks_list:
            pts = np.array([[lm.x, lm.y, lm.z] for lm in hl.landmark], dtype=np.float32)
            hands_pts.append(pts)

        # Primary hand = hand with higher wrist or first detected
        hands_pts.sort(key=lambda p: p[0, 1])
        pts = hands_pts[0]

        wrist = pts[0]
        middle_mcp = pts[9]
        palm_size = np.linalg.norm(middle_mcp[:2] - wrist[:2]) + 1e-6

        # 1. Finger extension ratios (Thumb, Index, Middle, Ring, Pinky)
        # Thumb extension: distance from thumb tip (4) to pinky MCP (17) vs index MCP (5) to pinky MCP (17)
        palm_width = np.linalg.norm(pts[5, :2] - pts[17, :2]) + 1e-6
        thumb_dist = np.linalg.norm(pts[4, :2] - pts[17, :2])
        thumb_open = 1.0 if (thumb_dist / palm_width) > 1.35 else 0.0

        # Other 4 fingers: compare tip-to-wrist distance vs PIP-to-wrist distance
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        fingers_open = [thumb_open]

        for tip_idx, pip_idx in zip(finger_tips, finger_pips):
            tip_d = np.linalg.norm(pts[tip_idx, :2] - wrist[:2])
            pip_d = np.linalg.norm(pts[pip_idx, :2] - wrist[:2])
            ratio = tip_d / (pip_d + 1e-6)
            is_open = 1.0 if ratio > 1.18 else 0.0
            fingers_open.append(is_open)

        # 2. Vertical Zone (using hand center Y coordinate in frame [0.0 top .. 1.0 bottom])
        hand_center_y = float(np.mean(pts[:, 1]))
        if hand_center_y < 0.42:
            zone = 0.0   # High zone (Forehead / Head / Temple)
        elif hand_center_y < 0.68:
            zone = 0.5   # Mid zone (Mouth / Chin / Chest)
        else:
            zone = 1.0   # Low zone (Lower Chest / Stomach)

        # 3. Two-Hands Indicator & Inter-Hand Distance
        two_hands = 1.0 if len(hands_pts) >= 2 else 0.0
        if two_hands > 0.5:
            pts2 = hands_pts[1]
            c1 = np.mean(pts[:, :2], axis=0)
            c2 = np.mean(pts2[:, :2], axis=0)
            raw_dist = float(np.linalg.norm(c1 - c2))
            hand_dist = 0.2 if raw_dist < 0.28 else 0.7
        else:
            hand_dist = 0.5

        feature_vec = np.array(
            fingers_open + [zone, two_hands, hand_dist, 0.0, 1.0],
            dtype=np.float32
        )
        return feature_vec

    def predict_sign(self, feature_vec):
        """
        Predicts the sign ID and confidence score from the extracted 10D feature vector.
        Combines Random Forest probability + kinematic distance for ultra-stable live demos.
        """
        if feature_vec is None:
            return None, 0.0

        # Calculate direct kinematic match against all 30 sign prototypes
        best_id = 0
        best_sim = -1.0
        weights = np.array([1.2, 1.4, 1.4, 1.3, 1.2, 2.2, 3.0, 1.8, 0.2, 0.2], dtype=np.float32)

        for item in SIGN_DATABASE:
            proto = np.array(item["features"], dtype=np.float32)
            diff = np.abs(feature_vec - proto) * weights
            dist = float(np.sum(diff) / np.sum(weights))
            sim = max(0.0, 1.0 - dist * 1.45)
            if sim > best_sim:
                best_sim = sim
                best_id = item["id"]

        if self.model is not None and SKLEARN_AVAILABLE:
            probs = self.model.predict_proba(feature_vec.reshape(1, -1))[0]
            rf_id = int(np.argmax(probs))
            rf_conf = float(probs[rf_id])
            # Ensemble fusion
            if rf_id == best_id:
                final_conf = min(0.99, (best_sim * 0.6 + rf_conf * 0.4) + 0.1)
                return best_id, final_conf
            else:
                return best_id, best_sim * 0.92

        return best_id, best_sim


# =========================================================================================
# 2b. PRE-TRAINED ENGLISH PHRASE AI ENGINE  (60-phrase 10-D Random Forest model)
# =========================================================================================
class EnglishPhraseAIEngine:
    """
    Legacy synthetic 60-class prototype classifier. It is retained to load or
    inspect the old artifact, but the live camera recognizer does not use it.
    Uses the 10-D scale-invariant biomechanical feature vector:
      [Thumb, Index, Middle, Ring, Pinky, HeightZone, TwoHands, HandDist, Motion, PalmUp]
    Matches against US_ENGLISH_PHRASES_DB prototypes and uses an ensemble of
    kinematic distance + Random Forest probability.
    """
    MODEL_FILENAME = "pretrained_60_english_phrases_model.pkl"
    FEATURE_DIM = 10

    def __init__(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(script_dir, self.MODEL_FILENAME)
        self.model = None
        self.accuracy = None
        self._load_or_build()

    def _load_or_build(self):
        """Load pre-trained model from disk, or synthesize & train if missing."""
        if not SKLEARN_AVAILABLE:
            print("[EN-PHRASE ENGINE] scikit-learn not available; falling back to kinematic matcher.")
            return

        if os.path.exists(self.model_path):
            try:
                try:
                    import joblib
                    saved = joblib.load(self.model_path)
                except Exception:
                    with open(self.model_path, "rb") as fh:
                        saved = pickle.load(fh)
                self.model = saved["model"]
                self.accuracy = saved.get("accuracy")
                # Verify model has 60 classes and 10 features
                if hasattr(self.model, "classes_") and len(self.model.classes_) == 60 and getattr(self.model, "n_features_in_", 10) == 10:
                    print("[EN-PHRASE ENGINE] Loaded legacy synthetic 60-class model.")
                    return
                else:
                    print("[EN-PHRASE ENGINE] Existing model schema mismatch; rebuilding...")
            except Exception as exc:
                print(f"[EN-PHRASE ENGINE] Rebuilding model — could not load: {exc}")

        print("[EN-PHRASE ENGINE] Synthesising 24,000 samples for 60 English ASL phrases ...")
        np.random.seed(42)
        X, y = [], []
        samples_per_class = 400

        for item in US_ENGLISH_PHRASES_DB:
            base_vec = np.array(item["features"], dtype=np.float32)
            label = item["id"]
            for _ in range(samples_per_class):
                noise = np.random.normal(0, 0.08, size=base_vec.shape)
                noise[6] = np.random.normal(0, 0.04)  # two_hands sharper
                noise[5] = np.random.normal(0, 0.05)  # zone
                sample = np.clip(base_vec + noise, 0.0, 1.0)
                X.append(sample)
                y.append(label)

        X = np.array(X)
        y = np.array(y)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        clf = RandomForestClassifier(
            n_estimators=100, max_depth=16, random_state=42, n_jobs=-1
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        self.model = clf
        try:
            try:
                import joblib
                joblib.dump({"model": self.model, "accuracy": self.accuracy},
                            self.model_path, compress=("gzip", 3))
            except Exception:
                with open(self.model_path, "wb") as fh:
                    pickle.dump({"model": self.model, "accuracy": self.accuracy}, fh, protocol=4)
            print("[EN-PHRASE ENGINE] Saved legacy synthetic phrase model (not used by live recognition).")
        except Exception as exc:
            print(f"[EN-PHRASE ENGINE] Could not save model: {exc}")

    @staticmethod
    def extract_hand_features(hand_landmarks_list, image_w, image_h):
        """Extract the 10-D biomechanical feature vector from MediaPipe landmarks."""
        if not hand_landmarks_list:
            return None

        hands_pts = []
        for hl in hand_landmarks_list:
            pts = np.array([[lm.x, lm.y, lm.z] for lm in hl.landmark], dtype=np.float32)
            hands_pts.append(pts)

        # Primary hand = hand with higher wrist (lowest y)
        hands_pts.sort(key=lambda p: p[0, 1])
        pts = hands_pts[0]
        wrist = pts[0]
        middle_mcp = pts[9]

        palm_width = np.linalg.norm(pts[5, :2] - pts[17, :2]) + 1e-6
        thumb_dist = np.linalg.norm(pts[4, :2] - pts[17, :2])
        thumb_open = 1.0 if (thumb_dist / palm_width) > 1.35 else 0.0

        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        fingers_open = [thumb_open]
        for tip_idx, pip_idx in zip(finger_tips, finger_pips):
            tip_d = np.linalg.norm(pts[tip_idx, :2] - wrist[:2])
            pip_d = np.linalg.norm(pts[pip_idx, :2] - wrist[:2])
            ratio = tip_d / (pip_d + 1e-6)
            fingers_open.append(1.0 if ratio > 1.18 else 0.0)

        # Height zone: 0.0 = High (Head/Forehead), 0.5 = Mid (Chin/Chest), 1.0 = Low (Waist)
        hand_center_y = float(np.mean(pts[:, 1]))
        if hand_center_y < 0.42:
            zone = 0.0
        elif hand_center_y < 0.68:
            zone = 0.5
        else:
            zone = 1.0

        # Two hands
        two_hands = 1.0 if len(hands_pts) >= 2 else 0.0
        if two_hands > 0.5:
            pts2 = hands_pts[1]
            c1 = np.mean(pts[:, :2], axis=0)
            c2 = np.mean(pts2[:, :2], axis=0)
            raw_dist = float(np.linalg.norm(c1 - c2))
            hand_dist = 0.2 if raw_dist < 0.28 else 0.6
        else:
            hand_dist = 0.5

        # Palm orientation: vector from wrist to middle finger base
        v_wrist_mid = middle_mcp[:2] - wrist[:2]
        palm_up = 1.0 if (v_wrist_mid[1] < -0.05 and abs(v_wrist_mid[1]) > abs(v_wrist_mid[0]) * 0.7) else 0.0

        return np.array(
            fingers_open + [zone, two_hands, hand_dist, 0.0, palm_up],
            dtype=np.float32
        )

    def predict_phrase(self, feature_vec):
        """
        Predicts phrase ID and confidence using Kinematic distance + Random Forest ensemble.
        """
        if feature_vec is None:
            return None, 0.0

        weights = np.array([1.2, 1.4, 1.4, 1.3, 1.2, 2.4, 3.0, 1.6, 0.1, 1.2], dtype=np.float32)
        best_id = 0
        best_sim = -1.0
        scores = []

        for item in US_ENGLISH_PHRASES_DB:
            proto = np.array(item["features"], dtype=np.float32)
            diff = np.abs(feature_vec - proto) * weights
            dist = float(np.sum(diff) / np.sum(weights))
            sim = max(0.0, 1.0 - dist * 1.45)
            scores.append((sim, item["id"]))
            if sim > best_sim:
                best_sim = sim
                best_id = item["id"]

        scores.sort(reverse=True)
        second_sim = scores[1][0] if len(scores) > 1 else 0.0
        kinematic_margin = best_sim - second_sim

        if self.model is not None and SKLEARN_AVAILABLE:
            probs = self.model.predict_proba(feature_vec.reshape(1, -1))[0]
            rf_id = int(np.argmax(probs))
            rf_conf = float(probs[rf_id])
            # Let the pretrained forest lead; use prototype similarity to
            # temper low-quality predictions and reward agreement.
            rf_sim = next((sim for sim, candidate_id in scores if candidate_id == rf_id), 0.0)
            if rf_conf >= 0.20:
                confidence = 0.70 * rf_conf + 0.30 * rf_sim
                if rf_id == best_id:
                    confidence = min(0.99, confidence + 0.05)
                return rf_id, confidence
            if best_sim > 0.55 and kinematic_margin > 0.05:
                return best_id, best_sim * 0.90
            return best_id, best_sim * 0.70

        return best_id, best_sim


# =========================================================================================
# 3. DUAL AUDIO ENGINE: TEXT-TO-SPEECH (SPEAKER) & SPEECH-TO-TEXT (MICROPHONE)
# =========================================================================================
class AudioBridgeEngine:
    def __init__(self):
        self.tts_queue = queue.Queue(maxsize=1)
        self._last_enqueued = None
        self._last_enqueued_at = 0.0
        self.audio_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tts_cache")
        os.makedirs(self.audio_cache_dir, exist_ok=True)
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()

    def speak(self, amharic_text, english_text, phonetic_text, mode="Amharic"):
        """Speak only the selected language and replace stale queued output."""
        mode = mode if mode in ("Amharic", "English", "Bilingual") else "Amharic"
        identity = (amharic_text, english_text, mode)
        now = time.monotonic()
        if identity == self._last_enqueued and now - self._last_enqueued_at < 1.0:
            return
        self._last_enqueued = identity
        self._last_enqueued_at = now
        while True:
            try:
                self.tts_queue.get_nowait()
                self.tts_queue.task_done()
            except queue.Empty:
                break
        self.tts_queue.put_nowait((amharic_text, english_text, phonetic_text, mode))

    def _tts_worker(self):
        if sys.platform == "win32":
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass

        while True:
            item = self.tts_queue.get()
            if item is None:
                break
            amh, eng, phon, mode = item
            try:
                spoken = False
                if mode == "English":
                    speech_text = eng
                    fallback_text = eng
                elif mode == "Amharic":
                    speech_text = amh.split("(")[0].strip()
                    fallback_text = phon
                else:
                    speech_text = f"{amh.split('(')[0].strip()}. {eng}"
                    fallback_text = f"{phon}. {eng}"

                # 1. Windows SAPI is the reliable offline path. For Amharic,
                # use the supplied Latin transliteration because the installed
                # Windows voice generally cannot pronounce Ethiopic characters.
                if sys.platform == "win32":
                    try:
                        import win32com.client
                        sp = win32com.client.Dispatch("SAPI.SpVoice")
                        sp.Rate = 0
                        sp.Volume = 100
                        sp.Speak(speech_text if mode == "English" else fallback_text)
                        spoken = True
                    except Exception as ex:
                        print(f"[TTS SAPI] {ex}")

                # 2. For Amharic mode or cached MP3
                if not spoken:
                    safe_name = "".join(c if c.isalnum() else "_" for c in phon).strip("_")
                    cache_file = os.path.join(self.audio_cache_dir, f"{mode.lower()}_{safe_name}.mp3")

                    # Generate via gTTS if missing
                    if not os.path.exists(cache_file) and GTTS_AVAILABLE:
                        try:
                            lang = "am" if mode in ("Amharic", "Bilingual") else "en"
                            tts = gTTS(text=speech_text, lang=lang)
                            tts.save(cache_file)
                        except Exception:
                            pass

                    # Play existing mp3 file
                    if os.path.exists(cache_file):
                        if sys.platform == "win32":
                            try:
                                import win32com.client
                                wmp = win32com.client.Dispatch("WMPlayer.OCX")
                                wmp.URL = os.path.abspath(cache_file)
                                wmp.controls.play()
                                time.sleep(1.0)
                                spoken = True
                            except Exception:
                                pass
                        else:
                            for player in [["mpg123", "-q", cache_file],
                                           ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", cache_file],
                                           ["mpv", "--no-video", cache_file]]:
                                try:
                                    subprocess.run(player, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                                    spoken = True
                                    break
                                except Exception:
                                    continue

                # 3. Native Windows SAPI speech fallback
                if not spoken and sys.platform == "win32":
                    try:
                        import win32com.client
                        sp = win32com.client.Dispatch("SAPI.SpVoice")
                        sp.Rate = 0
                        sp.Volume = 100
                        sp.Speak(fallback_text)
                        spoken = True
                    except Exception as ex:
                        print(f"[TTS SAPI Fallback] {ex}")

                # 4. pyttsx3 fallback (offline)
                if not spoken and PYTTSX3_AVAILABLE:
                    try:
                        engine = pyttsx3.init()
                        engine.setProperty("rate", 150)
                        engine.say(fallback_text)
                        engine.runAndWait()
                        spoken = True
                    except Exception as ex:
                        print(f"[TTS pyttsx3] {ex}")

                # 5. Linux espeak-ng / spd-say fallback
                if not spoken and sys.platform != "win32":
                    voice = "-v"
                    voice_name = "am" if mode == "Amharic" else "en"
                    for cmd in [["espeak-ng", voice, voice_name, "-s", "155", fallback_text],
                                ["espeak", voice, voice_name, "-s", "155", fallback_text],
                                ["spd-say", fallback_text]]:
                        try:
                            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                            spoken = True
                            break
                        except Exception:
                            continue

            except Exception as e:
                print(f"[TTS INFO] Audio output notification: {e}")
            finally:
                self.tts_queue.task_done()


# =========================================================================================
# 4. MAIN UBUNTU DESKTOP GUI APPLICATION (TKINTER + OPENCV + MEDIAPIPE)
# =========================================================================================
class EthioSignBridgeApp:
    CLERC_TO_US_PHRASE = {12: 3, 13: 0, 14: 1, 17: 4, 20: 10}
    CLERC_PHRASE_SEGMENTS = {12: 3, 13: 2, 14: 2, 17: 2, 20: 3}
    def __init__(self, root):
        self.root = root
        self.root.title("ETHIO-SIGN BRIDGE | AI Two-Way Sign Language & Speech Translator (Ubuntu STEM Edition)")
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        window_w = min(1480, max(960, screen_w - 32))
        window_h = min(920, max(600, screen_h - 72))
        self.root.geometry(f"{window_w}x{window_h}")
        self.root.minsize(min(960, screen_w - 24), min(600, screen_h - 48))
        self.root.configure(bg="#0F172A")

        # Initialize AI & Audio Engines
        self.ai_engine = SignLanguageAIEngine()
        self.en_phrase_engine = EnglishPhraseAIEngine()
        self.audio_engine = AudioBridgeEngine()

        # State Variables
        self.camera_running = False
        self.cap = None
        self.prediction_history = deque(maxlen=12)
        self.last_spoken_id = None
        self.current_asl_letter = None
        self.no_hand_since = None
        self.auto_speak_var = tk.BooleanVar(value=True)
        self.voice_lang_var = tk.StringVar(value="Amharic (am-ET)")  # Microphone recognition language
        self.output_lang_var = tk.StringVar(value="Amharic")
        self.recognition_mode_var = tk.StringVar(value="Amharic Phrases")
        self.asl_prediction_history = deque(maxlen=3)
        # US English Phrase recognition state
        self.current_us_phrase_idx = None
        self.phrase_ignore_until_release = False
        # Per-frame 10-D feature prediction history (maxlen=8 for stability like Amharic)
        self.en_phrase_prediction_history = deque(maxlen=8)
        self.phrase_examples = {idx: [] for idx in range(len(US_ENGLISH_PHRASES_DB))}
        self.user_phrase_examples = {idx: [] for idx in range(len(US_ENGLISH_PHRASES_DB))}
        self.user_phrase_example_counts = Counter()
        self.phrase_recording_target = None
        self.phrase_live_frames = []
        self.phrase_last_hand_time = None
        self.phrase_last_result_time = 0.0
        self.phrase_last_spoken_en = None
        self.phrase_training_status_var = tk.StringVar(value="Loading real ASL phrase examples…")
        self._load_phrase_examples()
        self._load_user_phrase_examples()
        self.number_prediction_history = deque(maxlen=7)
        self.current_number_idx = None
        self.number_recognizer = AmharicNumberRecognizer()
        self.day_prediction_history = deque(maxlen=7)
        self.current_day_idx = None
        self.day_recognizer = AmharicDayRecognizer()
        self.gesture_compiler = TextToGestureCompiler()
        self.avatar_window = None
        self.avatar_sequence = []
        self.avatar_step_index = 0
        self.avatar_subframe = 0
        self.avatar_playing = False
        self.guide_title_var = tk.StringVar(value="30 PHRASE QUICK REFERENCE  ·  Select a row to hear it")
        self.us_phrase_category_var = tk.StringVar(value="All categories")
        self.library_bank = 0
        self.library_pad_candidate = None
        self.library_pad_since = None
        self.library_last_activation_key = None
        self.library_smoothed_center = None
        self.library_dwell_seconds = 0.55
        self.bank_status_var = tk.StringVar(value="")
        self._suppress_table_event = False
        self.is_listening = False

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", background="#111C2E", foreground="#E2E8F0",
                        fieldbackground="#111C2E", rowheight=30, borderwidth=0,
                        font=("Ubuntu", 10))
        style.configure("Treeview.Heading", background="#23324A", foreground="#F8FAFC",
                        relief="flat", font=("Ubuntu", 10, "bold"))
        style.map("Treeview", background=[("selected", "#075985")],
                  foreground=[("selected", "#FFFFFF")])
        style.configure("TCombobox", fieldbackground="#0F172A", background="#23324A",
                        foreground="#F8FAFC", arrowcolor="#38BDF8")

        # MediaPipe Hands & Pose Initialization
        self.mp_hands = None
        self.hands_detector = None
        self.mp_draw = None
        if MEDIAPIPE_AVAILABLE:
            try:
                if hasattr(mp, "solutions"):
                    self.mp_hands = mp.solutions.hands
                    self.hands_detector = self.mp_hands.Hands(
                        static_image_mode=False,
                        max_num_hands=2,
                        min_detection_confidence=0.50,
                        min_tracking_confidence=0.50
                    )
                    self.mp_draw = mp.solutions.drawing_utils
                else:
                    self.mp_hands = MediaPipeHandsAdapter
                    self.hands_detector = MediaPipeHandsAdapter()
                    self.mp_draw = MediaPipeDrawingAdapter()
                    print("[VISION] Using MediaPipe Tasks hand landmarks.")
            except Exception as exc:
                print(f"[VISION] Hand landmark detector could not start: {exc}")
                self.hands_detector = None

        self._build_ui()
        self.start_camera()

    def _build_ui(self):
        # Top Header Banner
        header = tk.Frame(self.root, bg="#1E293B", height=70)
        header.pack(fill=tk.X, padx=10, pady=(10, 5))

        title_lbl = tk.Label(
            header,
            text="ETHIO-SIGN BRIDGE: TWO-WAY AI SIGN LANGUAGE & SPEECH TRANSLATOR",
            font=("Ubuntu", 16, "bold"),
            fg="#38BDF8",
            bg="#1E293B"
        )
        title_lbl.pack(side=tk.LEFT, padx=15, pady=12)

        badge_lbl = tk.Label(
            header,
            text="30-PHRASE AMHARIC GUIDE  ·  LIVE CAMERA PROTOTYPE",
            font=("Ubuntu", 11, "bold"),
            fg="#4ADE80",
            bg="#0F172A",
            padx=12,
            pady=6
        )
        badge_lbl.pack(side=tk.RIGHT, padx=15, pady=12)
        tk.Button(header, text="Text / Voice → Sign Avatar", command=self.open_gesture_avatar,
                  bg="#0284C7", fg="white", font=("Ubuntu", 10, "bold"),
                  padx=10, pady=6).pack(side=tk.RIGHT, padx=8)

        # Main Split Container
        main_frame = tk.Frame(self.root, bg="#0F172A")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # ---------------- LEFT COLUMN: LIVE CAMERA & SIGN DETECTION ----------------
        left_panel = tk.Frame(main_frame, bg="#1E293B", bd=2, relief=tk.RIDGE)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        cam_header = tk.Frame(left_panel, bg="#1E293B")
        cam_header.pack(fill=tk.X, padx=10, pady=8)

        tk.Label(
            cam_header,
            text="1. DEAF -> HEARING (Camera Sign Language to Text & Voice)",
            font=("Ubuntu", 13, "bold"),
            fg="#F8FAFC",
            bg="#1E293B"
        ).pack(side=tk.LEFT)

        output_controls = tk.Frame(cam_header, bg="#1E293B")
        output_controls.pack(side=tk.RIGHT)
        output_mode_menu = ttk.Combobox(output_controls, textvariable=self.recognition_mode_var,
                                        values=["Amharic Phrases", "ASL Alphabet", "Amharic Fidel",
                                                "Amharic Days", "Amharic Numbers", "US English Phrases"],
                                        state="readonly", width=19)
        output_mode_menu.pack(side=tk.LEFT, padx=(0, 10))
        output_mode_menu.bind("<<ComboboxSelected>>", self.on_recognition_mode_changed)
        tk.Label(output_controls, text="Speak:", fg="#CBD5E1", bg="#1E293B",
                 font=("Ubuntu", 10, "bold")).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Combobox(output_controls, textvariable=self.output_lang_var,
                     values=["Amharic", "English", "Bilingual"], state="readonly",
                     width=11).pack(side=tk.LEFT, padx=(0, 10))

        tk.Checkbutton(
            cam_header,
            text="Auto-Speak Sign Out Loud (Speaker)",
            variable=self.auto_speak_var,
            font=("Ubuntu", 10, "bold"),
            fg="#38BDF8",
            bg="#1E293B",
            selectcolor="#0F172A",
            activebackground="#1E293B"
        ).pack(side=tk.LEFT)

        # Video Canvas
        self.video_label = tk.Label(left_panel, bg="#000000", width=640, height=440)
        self.video_label.pack(padx=10, pady=5, fill=tk.BOTH, expand=True)

        # Detected Sign Output Card
        sign_card = tk.Frame(left_panel, bg="#0F172A", padx=12, pady=10)
        sign_card.pack(fill=tk.X, padx=10, pady=10)

        self.detected_amharic_var = tk.StringVar(value="ምልክት ያሳዩ... (Show a Sign in Camera)")
        self.detected_english_var = tk.StringVar(value="Waiting for hand sign detection...")
        self.confidence_var = tk.StringVar(value="Confidence: --% | Zone: --")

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
            font=("Ubuntu", 14),
            fg="#E2E8F0",
            bg="#0F172A"
        ).pack(anchor="w", pady=(2, 4))

        bottom_bar = tk.Frame(sign_card, bg="#0F172A")
        bottom_bar.pack(fill=tk.X)

        tk.Label(
            bottom_bar,
            textvariable=self.confidence_var,
            font=("Ubuntu Mono", 10),
            fg="#94A3B8",
            bg="#0F172A"
        ).pack(side=tk.LEFT)

        tk.Button(
            bottom_bar,
            text="Speak Current Sign Again",
            command=self.manual_speak_current,
            bg="#0284C7",
            fg="white",
            font=("Ubuntu", 10, "bold"),
            padx=10,
            pady=4
        ).pack(side=tk.RIGHT)
        tk.Button(bottom_bar, text="Animate English Phrase",
                  command=self.animate_selected_english_phrase,
                  bg="#0F766E", fg="white", font=("Ubuntu", 10, "bold"),
                  padx=10, pady=4).pack(side=tk.RIGHT, padx=6)

        self.phrase_training_bar = tk.Frame(sign_card, bg="#0F172A")
        tk.Label(self.phrase_training_bar, textvariable=self.phrase_training_status_var,
                 fg="#CBD5E1", bg="#0F172A", font=("Ubuntu", 9),
                 anchor="w", justify="left").pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(self.phrase_training_bar, text="Record example for selected phrase",
                  command=self.start_us_phrase_example_recording,
                  bg="#7C3AED", fg="white", font=("Ubuntu", 9, "bold"),
                  padx=8, pady=3).pack(side=tk.RIGHT, padx=(8, 0))

        # ---------------- RIGHT COLUMN: SPEECH-TO-TEXT & 30-SIGN INTERACTIVE GUIDE ----------------
        right_panel = tk.Frame(main_frame, bg="#1E293B", width=500, bd=2, relief=tk.RIDGE)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(6, 0))
        right_panel.pack_propagate(False)

        # Top Half of Right Column: HEARING -> DEAF (Microphone Speech to Text)
        stt_frame = tk.Frame(right_panel, bg="#1E293B", padx=12, pady=6)
        stt_frame.pack(fill=tk.X)

        tk.Label(
            stt_frame,
            text="2. SPEECH TO TEXT  ·  Live transcription",
            font=("Ubuntu", 15, "bold"),
            fg="#F8FAFC",
            bg="#1E293B"
        ).pack(anchor="w")

        mic_controls = tk.Frame(stt_frame, bg="#1E293B", pady=10)
        mic_controls.pack(fill=tk.X)

        tk.Label(mic_controls, text="Mic Language:", fg="#CBD5E1", bg="#1E293B", font=("Ubuntu", 10)).pack(side=tk.LEFT)
        lang_menu = ttk.Combobox(
            mic_controls,
            textvariable=self.voice_lang_var,
            values=["Amharic (am-ET)", "English (en-US)"],
            state="readonly",
            width=17
        )
        lang_menu.pack(side=tk.LEFT, padx=8)

        self.mic_btn = tk.Button(
            mic_controls,
            text="🎤 Speak Into Mic (Listen)",
            command=self.listen_microphone_once,
            bg="#16A34A",
            fg="white",
            font=("Ubuntu", 10, "bold"),
            padx=12,
            pady=5
        )
        self.mic_btn.pack(side=tk.LEFT, padx=5)

        # Quick Type / Demo Voice Input (Useful if competition hall is noisy!)
        quick_frame = tk.Frame(stt_frame, bg="#1E293B")
        quick_frame.pack(fill=tk.X, pady=(4, 6))
        tk.Label(quick_frame, text="Or Type/Simulate Speech:", fg="#94A3B8", bg="#1E293B", font=("Ubuntu", 9)).pack(side=tk.LEFT)
        self.manual_speech_entry = tk.Entry(quick_frame, font=("Ubuntu", 11), bg="#0F172A", fg="white", insertbackground="white")
        self.manual_speech_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.manual_speech_entry.insert(0, "ደህና ነህ? (How are you?)")
        tk.Button(
            quick_frame,
            text="Display on Screen",
            command=self.simulate_speech_input,
            bg="#475569",
            fg="white",
            font=("Ubuntu", 9, "bold")
        ).pack(side=tk.RIGHT)

        # Large Readable Display Box for Deaf Person
        self.stt_display = tk.Text(
            stt_frame,
            height=4,
            font=("Ubuntu", 16, "bold"),
            bg="#111C2E",
            fg="#F8FAFC",
            wrap=tk.WORD,
            padx=18,
            pady=14,
            relief=tk.FLAT,
            insertbackground="#38BDF8"
        )
        self.stt_display.pack(fill=tk.X, pady=4)
        self.stt_display.insert(tk.END, "🎤  Your transcription will appear here.\n\nምሳሌ፡ ደህና ነህ?")

        # Bottom Half of Right Column: 30 PRE-TRAINED SIGNS CHEAT SHEET & SIMULATOR
        guide_frame = tk.Frame(right_panel, bg="#1E293B", padx=12, pady=6)
        guide_frame.pack(fill=tk.BOTH, expand=True)

        guide_top = tk.Frame(guide_frame, bg="#1E293B")
        guide_top.pack(fill=tk.X)

        tk.Label(
            guide_top,
            textvariable=self.guide_title_var,
            font=("Ubuntu", 12, "bold"),
            fg="#38BDF8",
            bg="#1E293B"
        ).pack(side=tk.LEFT)

        self.us_phrase_category_menu = ttk.Combobox(
            guide_top, textvariable=self.us_phrase_category_var,
            values=["All categories"] + list(dict.fromkeys(item["category"] for item in US_ENGLISH_PHRASES_DB)),
            state="readonly", width=23,
        )
        self.us_phrase_category_menu.bind("<<ComboboxSelected>>", self.on_english_phrase_category_changed)
        self.bank_controls = tk.Frame(guide_top, bg="#1E293B")
        ttk.Button(self.bank_controls, text="‹", width=3,
                   command=lambda: self.set_library_bank(-1)).pack(side=tk.LEFT, padx=2)
        tk.Label(self.bank_controls, textvariable=self.bank_status_var, fg="#CBD5E1",
                 bg="#1E293B", font=("Ubuntu", 9, "bold"), width=12).pack(side=tk.LEFT)
        ttk.Button(self.bank_controls, text="›", width=3,
                   command=lambda: self.set_library_bank(1)).pack(side=tk.LEFT, padx=2)

        # Treeview Table showing ID, Amharic, English, and How to Perform Sign
        cols = ("ID", "Amharic", "English", "HowToSign")
        self.tree = ttk.Treeview(guide_frame, columns=cols, show="headings", height=7)
        self.tree.heading("ID", text="#")
        self.tree.heading("Amharic", text="Amharic Phrase")
        self.tree.heading("English", text="English Meaning")
        self.tree.heading("HowToSign", text="How to Perform Sign in Camera")

        self.tree.column("ID", width=30, anchor="center", stretch=False)
        self.tree.column("Amharic", width=125, anchor="w", stretch=False)
        self.tree.column("English", width=115, anchor="w", stretch=False)
        self.tree.column("HowToSign", width=260, anchor="w", stretch=False)

        scrollbar = ttk.Scrollbar(guide_frame, orient=tk.VERTICAL, command=self.tree.yview)
        h_scrollbar = ttk.Scrollbar(guide_frame, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscroll=scrollbar.set, xscrollcommand=h_scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=6)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=6)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X, padx=(0, 18), pady=(0, 4))

        self.refresh_vocabulary_table()
        self.tree.bind("<<TreeviewSelect>>", self.on_table_row_clicked)

    def open_gesture_avatar(self):
        if self.avatar_window is not None and self.avatar_window.winfo_exists():
            self.avatar_window.deiconify()
            self.avatar_window.lift()
            return
        window = tk.Toplevel(self.root)
        self.avatar_window = window
        window.title("Text / Voice to Sign Avatar · Ethio-Sign Bridge")
        window.geometry("980x700")
        window.minsize(820, 600)
        window.configure(bg="#0F172A")
        window.protocol("WM_DELETE_WINDOW", self._close_gesture_avatar)
        self.avatar_input_var = tk.StringVar(value="Selam, how are you? ሰኞ ፪")
        self.avatar_speed_var = tk.StringVar(value="Normal")
        self.avatar_loop_var = tk.BooleanVar(value=False)
        self.avatar_speak_var = tk.BooleanVar(value=True)

        tk.Label(window, text="TEXT / VOICE → SIGN AVATAR", fg="#38BDF8", bg="#0F172A",
                 font=("Ubuntu", 16, "bold")).pack(anchor="w", padx=18, pady=(14, 4))
        tk.Label(window, text="Known phrases, weekdays and numbers use the library; other words are fingerspelled.",
                 fg="#CBD5E1", bg="#0F172A", font=("Ubuntu", 10)).pack(anchor="w", padx=18, pady=(0, 10))

        input_row = tk.Frame(window, bg="#0F172A")
        input_row.pack(fill=tk.X, padx=18)
        self.avatar_entry = tk.Entry(input_row, textvariable=self.avatar_input_var, font=("Ubuntu", 13),
                                     bg="#1E293B", fg="#F8FAFC", insertbackground="white")
        self.avatar_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=7, padx=(0, 8))
        self.avatar_entry.bind("<Return>", lambda _event: self.start_gesture_animation(True))
        tk.Button(input_row, text="Translate & Play", command=lambda: self.start_gesture_animation(True),
                  bg="#10B981", fg="#0F172A", font=("Ubuntu", 10, "bold")).pack(side=tk.LEFT, padx=3)
        self.avatar_mic_button = tk.Button(input_row, text="🎤 Speak", command=self.listen_for_gesture,
                                           bg="#0284C7", fg="white", font=("Ubuntu", 10, "bold"))
        self.avatar_mic_button.pack(side=tk.LEFT, padx=3)

        samples = tk.Frame(window, bg="#0F172A")
        samples.pack(fill=tk.X, padx=18, pady=(7, 0))
        tk.Label(samples, text="Try:", fg="#94A3B8", bg="#0F172A",
                 font=("Ubuntu", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        for label, value in (("Amharic", "ሰላም እንዴት ነህ"), ("Weekdays + numbers", "Monday ሰኞ ፪"),
                             ("English spelling", "Hello Addis")):
            tk.Button(samples, text=label,
                      command=lambda phrase=value: (self.avatar_input_var.set(phrase),
                                                    self.start_gesture_animation(True, phrase)),
                      bg="#334155", fg="#E2E8F0", font=("Ubuntu", 9, "bold"),
                      padx=7, pady=3).pack(side=tk.LEFT, padx=3)

        control_row = tk.Frame(window, bg="#0F172A")
        control_row.pack(fill=tk.X, padx=18, pady=9)
        tk.Button(control_row, text="Pause / Resume", command=self.toggle_gesture_animation,
                  bg="#334155", fg="white").pack(side=tk.LEFT, padx=3)
        tk.Button(control_row, text="‹ Previous", command=lambda: self.step_gesture_animation(-1),
                  bg="#334155", fg="white").pack(side=tk.LEFT, padx=3)
        tk.Button(control_row, text="Next ›", command=lambda: self.step_gesture_animation(1),
                  bg="#334155", fg="white").pack(side=tk.LEFT, padx=3)
        ttk.Combobox(control_row, textvariable=self.avatar_speed_var,
                     values=["Slow", "Normal", "Fast"], state="readonly", width=9).pack(side=tk.LEFT, padx=8)
        tk.Checkbutton(control_row, text="Loop", variable=self.avatar_loop_var, fg="#38BDF8",
                       bg="#0F172A", selectcolor="#1E293B").pack(side=tk.LEFT, padx=4)
        tk.Checkbutton(control_row, text="Speak each step", variable=self.avatar_speak_var, fg="#4ADE80",
                       bg="#0F172A", selectcolor="#1E293B").pack(side=tk.LEFT, padx=4)

        body = tk.Frame(window, bg="#0F172A")
        body.pack(fill=tk.BOTH, expand=True, padx=18, pady=(0, 16))
        self.avatar_canvas = tk.Canvas(body, width=420, height=400, bg="#111C2E",
                                      highlightthickness=2, highlightbackground="#10B981")
        self.avatar_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))
        info = tk.Frame(body, bg="#0F172A", width=370)
        info.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.avatar_badge_var = tk.StringVar(value="Ready")
        self.avatar_title_var = tk.StringVar(value="Enter text to build a sign sequence")
        self.avatar_detail_var = tk.StringVar(value="This is a visual learning aid; phrase-by-phrase output is not fluent sign-language translation.")
        tk.Label(info, textvariable=self.avatar_badge_var, fg="#0F172A", bg="#38BDF8",
                 font=("Ubuntu Mono", 10, "bold"), padx=8, pady=4).pack(anchor="w", pady=(0, 8))
        tk.Label(info, textvariable=self.avatar_title_var, fg="#FACC15", bg="#0F172A",
                 font=("Ubuntu", 15, "bold"), wraplength=340, justify=tk.LEFT).pack(anchor="w", pady=5)
        tk.Label(info, textvariable=self.avatar_detail_var, fg="#E2E8F0", bg="#0F172A",
                 font=("Ubuntu", 10), wraplength=340, justify=tk.LEFT).pack(anchor="w", pady=(0, 10))
        tk.Label(info, text="SEQUENCE · select a step", fg="#38BDF8", bg="#0F172A",
                 font=("Ubuntu", 9, "bold")).pack(anchor="w")
        self.avatar_list = tk.Listbox(info, height=12, font=("Ubuntu Mono", 10),
                                      bg="#1E293B", fg="#E2E8F0", selectbackground="#0284C7")
        self.avatar_list.pack(fill=tk.BOTH, expand=True, pady=5)
        self.avatar_list.bind("<<ListboxSelect>>", self.on_gesture_step_selected)
        self._render_gesture_frame(None, 0)

    def _close_gesture_avatar(self):
        self.avatar_playing = False
        if self.avatar_window is not None:
            self.avatar_window.destroy()
        self.avatar_window = None

    def start_gesture_animation(self, play=True, text=None):
        if self.avatar_window is None or not self.avatar_window.winfo_exists():
            self.open_gesture_avatar()
        sentence = text if text is not None else self.avatar_input_var.get()
        steps = self.gesture_compiler.compile_sentence(sentence)
        self.avatar_sequence = steps
        self.avatar_step_index = 0
        self.avatar_subframe = 0
        self.avatar_playing = bool(play and steps)
        self.avatar_list.delete(0, tk.END)
        for index, step in enumerate(steps):
            self.avatar_list.insert(tk.END, f"{index + 1:02d}. [{step['symbol']}] {step['title'][:34]}")
        if not steps:
            self.avatar_badge_var.set("No supported characters or vocabulary found")
            self.avatar_title_var.set("Try an Amharic word, English word, day, or number.")
            self.avatar_detail_var.set("Known words use the current app libraries; other supported characters are fingerspelled.")
            self._render_gesture_frame(None, 0)
            return
        self._load_gesture_step(speak=play)
        if self.avatar_playing:
            self._animate_gesture_tick()

    def _load_gesture_step(self, speak=True):
        if not self.avatar_sequence:
            return
        self.avatar_step_index = max(0, min(self.avatar_step_index, len(self.avatar_sequence) - 1))
        step = self.avatar_sequence[self.avatar_step_index]
        self.avatar_badge_var.set(f"{step['badge']} · STEP {self.avatar_step_index + 1}/{len(self.avatar_sequence)}")
        self.avatar_title_var.set(step["title"])
        self.avatar_detail_var.set(step["subtitle"])
        self.avatar_list.selection_clear(0, tk.END)
        self.avatar_list.selection_set(self.avatar_step_index)
        self.avatar_list.see(self.avatar_step_index)
        self._render_gesture_frame(step, 0)
        if speak and self.avatar_speak_var.get():
            language = step.get("step_audio_lang") or self.output_lang_var.get()
            self.audio_engine.speak(step["amharic"], step["english"], step["pronunciation"], language)

    def _animate_gesture_tick(self):
        if not self.avatar_playing or not self.avatar_sequence or not self.avatar_window:
            return
        step = self.avatar_sequence[self.avatar_step_index]
        phase = self.avatar_subframe / 18.0
        self._render_gesture_frame(step, phase)
        self.avatar_subframe += 1
        if self.avatar_subframe > 18:
            self.avatar_subframe = 0
            if self.avatar_step_index + 1 < len(self.avatar_sequence):
                self.avatar_step_index += 1
                self._load_gesture_step(speak=True)
            elif self.avatar_loop_var.get():
                self.avatar_step_index = 0
                self._load_gesture_step(speak=True)
            else:
                self.avatar_playing = False
                return
        delay = {"Slow": 90, "Normal": 55, "Fast": 35}.get(self.avatar_speed_var.get(), 55)
        self.avatar_window.after(delay, self._animate_gesture_tick)

    def _render_gesture_frame(self, step, phase):
        if self.avatar_window is None or not self.avatar_window.winfo_exists():
            return
        canvas = self.avatar_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 420)
        height = max(canvas.winfo_height(), 400)
        cx, cy = width / 2, height * 0.54
        canvas.create_oval(cx - 30, 30, cx + 30, 90, fill="#1E293B", outline="#475569", width=2)
        canvas.create_arc(cx - 100, 82, cx + 100, 210, start=0, extent=180, style=tk.ARC,
                          outline="#475569", width=3)
        if step is None:
            canvas.create_text(cx, height * 0.48, text="Your sign sequence appears here", fill="#CBD5E1",
                               font=("Ubuntu", 13, "bold"))
            return
        angle = phase * 2 * math.pi
        motion = step.get("motion", "STEADY")
        dx = dy = 0
        motion_label = "Hold shape"
        if motion == "SALUTE_WAVE":
            dx, dy, motion_label = 16 * math.sin(angle * 1.5), -12, "Wave"
        elif motion == "RAISE_UP":
            dy, motion_label = -24 * math.sin(phase * math.pi), "Raise"
        elif motion == "NOD_UP_DOWN":
            dy, motion_label = 12 * math.sin(angle * 2), "Move up/down"
        elif motion == "SHAKE_SIDE":
            dx, motion_label = 16 * math.sin(angle * 2), "Shake side to side"
        elif motion == "CIRCLE":
            dx, dy, motion_label = 14 * math.cos(angle), 14 * math.sin(angle), "Circle"
        elif motion in ("FORWARD_ARC", "SHIFT_RIGHT", "SHIFT_DOWN"):
            dx, dy = 14 * phase, (-16 if motion == "RAISE_UP" else 10) * phase
            motion_label = "Move through sequence"
        fingers = step.get("fingers", [1, 1, 1, 1, 1])
        hands = step.get("hands", 1)
        symbol = step.get("symbol", "")
        if hands == 1:
            self._draw_avatar_hand(canvas, cx + dx, cy + dy, 1.25, fingers, symbol)
        else:
            gap = 74 - abs(dx) if motion in ("CLAP_PALMS", "TAP_HANDS") else 80
            self._draw_avatar_hand(canvas, cx - gap + dx, cy + dy, 0.88, fingers, symbol, True)
            self._draw_avatar_hand(canvas, cx + gap - dx, cy + dy, 0.88, fingers, symbol, False)
        canvas.create_text(cx, height - 35, text=f"Motion: {motion_label}", fill="#38BDF8",
                           font=("Ubuntu", 10, "bold"))
        progress = int((width - 24) * phase)
        canvas.create_rectangle(12, height - 17, width - 12, height - 9, fill="#0F172A", outline="#334155")
        canvas.create_rectangle(12, height - 17, 12 + progress, height - 9, fill="#10B981", outline="")

    @staticmethod
    def _draw_avatar_hand(canvas, cx, cy, scale, fingers, symbol, mirrored=False):
        """Draw an articulated, palm-first hand; finger values are curl-to-extension scores."""
        skin, shade, highlight, nail = "#E7A987", "#B9785D", "#F6C4A5", "#FFE2D4"
        direction = 1 if mirrored else -1
        sx = lambda x: cx + direction * x * scale
        sy = lambda y: cy + y * scale
        stroke = max(2, int(17 * scale))

        # Wrist and palm silhouette, with a gentle thumb-side taper.
        canvas.create_polygon(
            sx(-24), sy(66), sx(-28), sy(41), sx(-38), sy(21), sx(-36), sy(-13),
            sx(-29), sy(-34), sx(29), sy(-34), sx(37), sy(-12), sx(36), sy(21),
            sx(28), sy(43), sx(24), sy(66), smooth=True,
            fill=skin, outline=shade, width=max(1, int(2 * scale)),
        )
        # Palm crease and heel-of-hand highlight make the orientation easier to read.
        canvas.create_line(sx(-25), sy(14), sx(-10), sy(22), sx(8), sy(18), sx(27), sy(10),
                           smooth=True, fill=shade, width=max(1, int(2 * scale)))
        canvas.create_arc(min(sx(-20), sx(20)), sy(29), max(sx(-20), sx(20)), sy(53),
                          start=195 if not mirrored else -15,
                          extent=145, style=tk.ARC, outline=highlight, width=max(1, int(2 * scale)))

        # Four individually jointed fingers. Curled fingers bend back into the palm;
        # partially open scores create a relaxed, curved pose instead of a straight stick.
        bases = [-25, -9, 8, 24]
        lengths = [58, 68, 62, 49]
        for index, base_x in enumerate(bases):
            value = float(fingers[index + 1]) if len(fingers) > index + 1 else 0.0
            value = min(1.0, max(0.0, value))
            bx, by = sx(base_x), sy(-27)
            sign = -1 if base_x < 0 else 1
            full = lengths[index] * scale
            if value >= 0.62:
                # Extend with slight natural splay and staggered fingertip heights.
                ext = (value - 0.62) / 0.38
                p1 = (sx(base_x + sign * 1.0), sy(-27 - full * 0.37 * ext))
                p2 = (sx(base_x + sign * 1.8), sy(-27 - full * 0.70 * ext))
                tip = (sx(base_x + sign * (2.5 + 2.0 * ext)), sy(-27 - full * ext))
            else:
                # Curled knuckles fold forward and down, with a compact fist at zero.
                curl = value / 0.62
                p1 = (sx(base_x + sign * (2 - 3 * curl)), sy(-27 - full * (0.12 + 0.17 * curl)))
                p2 = (sx(base_x + sign * (5 - 8 * curl)), sy(-27 - full * (0.17 + 0.22 * curl)))
                tip = (sx(base_x + sign * (4 - 9 * curl)), sy(-27 - full * (0.02 + 0.24 * curl)))
            points = [bx, by, *p1, *p2, *tip]
            # Soft shadow then skin stroke gives each finger volume.
            canvas.create_line(*[coord + (2 * scale if pos % 2 else 0) for pos, coord in enumerate(points)],
                               smooth=True, splinesteps=18, fill=shade, width=stroke + 2,
                               capstyle=tk.ROUND, joinstyle=tk.ROUND)
            canvas.create_line(*points, smooth=True, splinesteps=18, fill=skin, width=stroke,
                               capstyle=tk.ROUND, joinstyle=tk.ROUND)
            for joint in (p1, p2):
                radius = 2.2 * scale
                canvas.create_oval(joint[0] - radius, joint[1] - radius,
                                   joint[0] + radius, joint[1] + radius,
                                   fill=highlight, outline=shade, width=1)
            # Small nail on extended or curved fingertips.
            nail_w = 4.0 * scale
            canvas.create_oval(tip[0] - nail_w, tip[1] - 5 * scale,
                               tip[0] + nail_w, tip[1] + 1 * scale,
                               fill=nail, outline=shade, width=1)

        # Thumb pivots from the side of the palm and opposes the fingers when curved.
        thumb = float(fingers[0]) if fingers else 0.0
        thumb = min(1.0, max(0.0, thumb))
        start = (sx(29), sy(22))
        if thumb >= 0.62:
            tip = (sx(66), sy(8 - 30 * thumb))
            mid1, mid2 = (sx(40), sy(13)), (sx(52), sy(4 - 12 * thumb))
        elif thumb >= 0.30:
            tip = (sx(19), sy(-12))
            mid1, mid2 = (sx(33), sy(10)), (sx(29), sy(-5))
        else:
            tip = (sx(-8), sy(7))
            mid1, mid2 = (sx(24), sy(18)), (sx(7), sy(17))
        thumb_points = [*start, *mid1, *mid2, *tip]
        canvas.create_line(*thumb_points, smooth=True, splinesteps=18, fill=shade,
                           width=stroke + 3, capstyle=tk.ROUND, joinstyle=tk.ROUND)
        canvas.create_line(*thumb_points, smooth=True, splinesteps=18, fill=skin,
                           width=stroke - 1, capstyle=tk.ROUND, joinstyle=tk.ROUND)
        canvas.create_oval(tip[0] - 4 * scale, tip[1] - 5 * scale,
                           tip[0] + 4 * scale, tip[1] + scale,
                           fill=nail, outline=shade, width=1)
        if symbol:
            canvas.create_text(cx, sy(78), text=symbol, fill="#FACC15",
                               font=("Ubuntu", max(9, int(12 * scale)), "bold"))

    def toggle_gesture_animation(self):
        if not self.avatar_sequence:
            return
        self.avatar_playing = not self.avatar_playing
        if self.avatar_playing:
            self._animate_gesture_tick()

    def step_gesture_animation(self, delta):
        if not self.avatar_sequence:
            return
        self.avatar_playing = False
        self.avatar_step_index = (self.avatar_step_index + delta) % len(self.avatar_sequence)
        self._load_gesture_step(speak=True)

    def on_gesture_step_selected(self, _event=None):
        selected = self.avatar_list.curselection()
        if selected:
            self.avatar_playing = False
            self.avatar_step_index = int(selected[0])
            self._load_gesture_step(speak=True)

    def listen_for_gesture(self):
        if getattr(self, "avatar_is_listening", False):
            return
        if not SR_AVAILABLE:
            messagebox.showinfo("Microphone", "SpeechRecognition is unavailable. Type text in the box instead.")
            return
        self.avatar_is_listening = True
        self.avatar_mic_button.configure(text="Listening…", bg="#DC2626")
        def worker():
            try:
                recognizer = sr.Recognizer()
                language = "am-ET" if "Amharic" in self.voice_lang_var.get() else "en-US"
                with sr.Microphone() as source:
                    recognizer.adjust_for_ambient_noise(source, duration=0.4)
                    audio = recognizer.listen(source, timeout=5, phrase_time_limit=8)
                text = recognizer.recognize_google(audio, language=language)
                self.root.after(0, self._on_gesture_speech, text)
            except Exception as exc:
                self.root.after(0, self.avatar_title_var.set, f"Could not transcribe speech: {exc}")
            finally:
                self.root.after(0, self._reset_gesture_mic)
        threading.Thread(target=worker, daemon=True).start()

    def _on_gesture_speech(self, text):
        if self.avatar_window is None or not self.avatar_window.winfo_exists():
            self.open_gesture_avatar()
        self.avatar_input_var.set(text)
        self.start_gesture_animation(True, text)

    def _reset_gesture_mic(self):
        self.avatar_is_listening = False
        if self.avatar_window is not None and self.avatar_window.winfo_exists():
            self.avatar_mic_button.configure(text="🎤 Speak", bg="#0284C7")

    # -------------------------------------------------------------------------
    # CAMERA & REAL-TIME MEDIAPIPE INFERENCE LOOP
    # -------------------------------------------------------------------------
    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("[WARN] Webcam 0 not accessible; running in Interactive Simulation Mode.")
        else:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.camera_running = True
        self.current_sign_item = SIGN_DATABASE[0]
        self.update_camera_frame()

    def on_recognition_mode_changed(self, event=None):
        self.prediction_history.clear()
        self.asl_prediction_history.clear()
        ASLAlphabetRecognizer.motion_history.clear()
        ASLAlphabetRecognizer.pending_j_since = None
        self.number_prediction_history.clear()
        self.day_prediction_history.clear()
        self.current_number_idx = None
        self.number_recognizer.thumb_up_motion.clear()
        self.current_day_idx = None
        self.day_recognizer.reset()
        self.last_spoken_id = None
        self.current_asl_letter = None
        self.current_us_phrase_idx = None
        self.phrase_live_frames.clear()
        self.phrase_last_hand_time = None
        self.phrase_ignore_until_release = False
        self.phrase_recording_target = None
        self.current_learning_item = None
        self.library_bank = 0
        self.library_pad_candidate = None
        self.library_pad_since = None
        self.library_last_activation_key = None
        self.library_smoothed_center = None
        self.refresh_vocabulary_table()
        if self.recognition_mode_var.get() == "US English Phrases":
            self.phrase_training_bar.pack(fill=tk.X, padx=2, pady=(4, 0))
            self._update_phrase_training_status()
        else:
            self.phrase_training_bar.pack_forget()
        if self.recognition_mode_var.get() == "ASL Alphabet":
            self.detected_amharic_var.set("ASL ALPHABET  ·  Hold a letter handshape")
            self.detected_english_var.set("Hold one clear handshape; trace J or Z with your finger.")
            self.confidence_var.set("Original landmark ASL alphabet recognizer active")
        elif self.recognition_mode_var.get() == "US English Phrases":
            self.detected_amharic_var.set("US ENGLISH PHRASES  ·  REAL + PERSONALIZED CAMERA EXAMPLES")
            self.detected_english_var.set(
                "Select a phrase, record examples of your sign, then sign and lower your hands briefly to recognize it."
            )
            self.confidence_var.set("Add 3+ examples for a phrase to personalize live matching")
        elif self.recognition_mode_var.get() == "Amharic Numbers":
            self.detected_amharic_var.set("የአማርኛ ቁጥሮች")
            self.detected_english_var.set("Hold a clear one-hand shape for 1–10; use the table for compound numbers.")
            self.confidence_var.set("Number pose recognition · one hand · stable hold")
        elif self.recognition_mode_var.get() == "Amharic Days":
            self.detected_amharic_var.set("የሳምንቱ ቀናት")
            self.detected_english_var.set("Form one day handshape and shake left/right; Sunday uses two hands in circles.")
            self.confidence_var.set("Ethiopian weekday signs · handshape + movement required")
        elif self.recognition_mode_var.get() == "Amharic Fidel":
            self.detected_amharic_var.set("የአማርኛ ትምህርት ማውጫ")
            self.detected_english_var.set("Move your palm over one of the six camera tiles and hold to select.")
            self.confidence_var.set("Hand-controlled row selection · Use ‹ › above the table for more entries")
        else:
            self.detected_amharic_var.set("ምልክት ያሳዩ... (Show a Sign in Camera)")
            self.detected_english_var.set("Waiting for hand sign detection...")
            self.confidence_var.set("Confidence: --% | Zone: --")

    def _library_entries(self, mode=None):
        mode = mode or self.recognition_mode_var.get()
        if mode == "US English Phrases":
            selected_category = self.us_phrase_category_var.get()
            if selected_category == "All categories":
                return US_ENGLISH_PHRASES_DB
            return [item for item in US_ENGLISH_PHRASES_DB if item["category"] == selected_category]
        return {
            "Amharic Fidel": AMHARIC_FIDEL_DB,
            "Amharic Days": AMHARIC_DAYS_DB,
            "Amharic Numbers": AMHARIC_NUMBERS_DB,
            "US English Phrases": US_ENGLISH_PHRASES_DB,
        }.get(mode, [])

    def on_english_phrase_category_changed(self, _event=None):
        self.library_bank = 0
        self.refresh_vocabulary_table()

    def set_library_bank(self, offset):
        entries = self._library_entries()
        if not entries:
            return
        bank_count = (len(entries) + 5) // 6
        self.library_bank = (self.library_bank + offset) % bank_count
        self.library_pad_candidate = None
        self.library_pad_since = None
        self.library_last_activation_key = None
        self.refresh_vocabulary_table()

    def _highlight_library_row(self, row_index):
        rows = self.tree.get_children()
        if not 0 <= row_index < len(rows):
            return
        self._suppress_table_event = True
        self.tree.selection_set(rows[row_index])
        self.tree.focus(rows[row_index])
        self.tree.see(rows[row_index])
        self.root.after_idle(lambda: setattr(self, "_suppress_table_event", False))

    def _process_number_hand(self, frame, hand_landmarks_list):
        number, confidence = self.number_recognizer.recognize(hand_landmarks_list)
        if number is None:
            self.number_prediction_history.clear()
            if len(hand_landmarks_list) != 1:
                self.confidence_var.set("Numbers: show one hand clearly in the camera.")
            else:
                self.confidence_var.set("Numbers: hold a clear 1–10 handshape; compound numbers are in the table.")
            return

        self.number_prediction_history.append(number)
        stable_number, count = Counter(self.number_prediction_history).most_common(1)[0]
        if count < 3 or len(self.number_prediction_history) < 4:
            return

        item_index = next(i for i, item in enumerate(AMHARIC_NUMBERS_DB) if item["num"] == stable_number)
        item = AMHARIC_NUMBERS_DB[item_index]
        cv2.putText(frame, f"NUMBER {stable_number}  ·  {item['english_word']}", (18, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (74, 222, 128), 2)
        if self.current_number_idx != item_index:
            self.current_number_idx = item_index
            target_bank = item_index // 6
            if self.library_bank != target_bank:
                self.library_bank = target_bank
                self.refresh_vocabulary_table()
            self.select_learning_item("Amharic Numbers", item_index, speak_now=False)
            self._highlight_library_row(item_index % 6)
            key = f"AMHARIC-NUMBER-{stable_number}"
            if self.auto_speak_var.get() and self.last_spoken_id != key:
                self.last_spoken_id = key
                pronunciation = item["amharic"].split("(")[-1].replace(")", "").strip()
                self.audio_engine.speak(
                    item["amharic"], item["english_word"], pronunciation, self.output_lang_var.get()
                )
        self.confidence_var.set(
            f"Detected {item['english_word']} ({item['num']} · {item['geez']}) · pose match {confidence * 100:.0f}%"
        )

    def _process_day_hand(self, frame, hand_landmarks_list):
        day_index, confidence = self.day_recognizer.recognize(hand_landmarks_list)
        if day_index is None:
            self.day_prediction_history.clear()
            self.confidence_var.set(
                "Days: form the matching handshape and complete the left/right shake; Sunday uses two hands in circles."
            )
            return
        self.day_prediction_history.append(day_index)
        stable_day, count = Counter(self.day_prediction_history).most_common(1)[0]
        if count < 3 or len(self.day_prediction_history) < 4:
            return
        item = AMHARIC_DAYS_DB[stable_day]
        cv2.putText(frame, f"DAY  ·  {item['english'].split('(')[0].strip()}", (18, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (74, 222, 128), 2)
        if self.current_day_idx != stable_day:
            self.current_day_idx = stable_day
            target_bank = stable_day // 6
            if self.library_bank != target_bank:
                self.library_bank = target_bank
                self.refresh_vocabulary_table()
            self.select_learning_item("Amharic Days", stable_day, speak_now=False)
            self._highlight_library_row(stable_day % 6)
            key = f"AMHARIC-DAY-{stable_day}"
            if self.auto_speak_var.get() and self.last_spoken_id != key:
                self.last_spoken_id = key
                pronunciation = item["amharic"].split("(")[-1].replace(")", "").strip()
                self.audio_engine.speak(
                    item["amharic"], item["english"].split("(")[0].strip(),
                    pronunciation, self.output_lang_var.get()
                )
        self.confidence_var.set(
            f"Detected {item['english'].split('(')[0].strip()} · handshape + motion {confidence * 100:.0f}%"
        )

    def _process_library_hand(self, frame, hand_landmarks_list):
        mode = self.recognition_mode_var.get()
        entries = self._library_entries(mode)
        height, width = frame.shape[:2]
        pad_width = int(width * 0.43)
        x_positions = (int(width * 0.05), int(width * 0.52))
        row_positions = ((int(height * 0.17), int(height * 0.38)),
                         (int(height * 0.41), int(height * 0.62)),
                         (int(height * 0.65), int(height * 0.86)))
        rectangles = [
            (x_positions[column], y1, x_positions[column] + pad_width, y2)
            for y1, y2 in row_positions for column in range(2)
        ]

        palm_center = None
        if hand_landmarks_list:
            landmarks = hand_landmarks_list[0].landmark
            palm = np.mean([[landmarks[i].x * width, landmarks[i].y * height]
                            for i in (0, 5, 9, 13, 17)], axis=0)
            if self.library_smoothed_center is None:
                self.library_smoothed_center = palm
            else:
                self.library_smoothed_center = 0.35 * palm + 0.65 * self.library_smoothed_center
            palm_center = tuple(np.round(self.library_smoothed_center).astype(int))
            cv2.circle(frame, palm_center, 9, (250, 204, 21), -1, cv2.LINE_AA)

        active_pad = None
        if palm_center is not None and self.library_pad_candidate is not None:
            x1, y1, x2, y2 = rectangles[self.library_pad_candidate]
            if x1 - 10 <= palm_center[0] < x2 + 10 and y1 - 10 <= palm_center[1] < y2 + 10:
                active_pad = self.library_pad_candidate
        if palm_center is not None and active_pad is None:
            for pad_idx, (x1, y1, x2, y2) in enumerate(rectangles):
                entry_idx = self.library_bank * 6 + pad_idx
                if entry_idx < len(entries) and x1 <= palm_center[0] < x2 and y1 <= palm_center[1] < y2:
                    active_pad = pad_idx
                    break

        overlay = frame.copy()
        for pad_idx, (x1, y1, x2, y2) in enumerate(rectangles):
            entry_idx = self.library_bank * 6 + pad_idx
            if entry_idx >= len(entries):
                continue
            item = entries[entry_idx]
            if mode == "Amharic Fidel":
                title = item["name"].split("(")[0].strip()
                subtitle = f"FIDEL {entry_idx + 1:02d}"
            elif mode == "Amharic Days":
                title = item["english"].split("(")[0].strip()
                subtitle = item["amharic"].split("(")[-1].replace(")", "").strip()
            else:
                title = f"NUMBER {item['num']}"
                subtitle = item["amharic"].split("(")[-1].replace(")", "").strip()

            over = active_pad == pad_idx
            color = (74, 222, 128) if over else (148, 163, 184)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 23, 42), -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if over else 1)
            cv2.putText(frame, title[:22], (x1 + 12, y1 + 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (248, 250, 252), 2)
            cv2.putText(frame, subtitle[:25], (x1 + 12, y1 + 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (56, 189, 248), 1)
            if over and self.library_pad_candidate == pad_idx and self.library_pad_since is not None:
                progress = min(1.0, (time.monotonic() - self.library_pad_since) / self.library_dwell_seconds)
                bar_end = x1 + int((x2 - x1) * progress)
                cv2.rectangle(frame, (x1, y2 - 6), (bar_end, y2 - 2), (74, 222, 128), -1)

        cv2.addWeighted(overlay, 0.28, frame, 0.72, 0, frame)

        cv2.putText(frame, "Move your palm into a tile and hold to select", (14, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (250, 204, 21), 2)

        if active_pad is None:
            self.library_pad_candidate = None
            self.library_pad_since = None
            self.library_last_activation_key = None
            return
        if self.library_pad_candidate != active_pad:
            self.library_pad_candidate = active_pad
            self.library_pad_since = time.monotonic()
            return
        if self.library_pad_since is None:
            self.library_pad_since = time.monotonic()
            return
        if time.monotonic() - self.library_pad_since < self.library_dwell_seconds:
            return

        entry_idx = self.library_bank * 6 + active_pad
        activation_key = (mode, self.library_bank, active_pad)
        if entry_idx < len(entries) and activation_key != self.library_last_activation_key:
            self.library_last_activation_key = activation_key
            rows = self.tree.get_children()
            if active_pad < len(rows):
                self._suppress_table_event = True
                self.tree.selection_set(rows[active_pad])
                self.tree.focus(rows[active_pad])
                self.tree.see(rows[active_pad])
                self.root.after_idle(lambda: setattr(self, "_suppress_table_event", False))
            self.select_learning_item(mode, entry_idx, speak_now=self.auto_speak_var.get())

    def refresh_vocabulary_table(self):
        if not hasattr(self, "tree"):
            return
        if self.recognition_mode_var.get() == "US English Phrases":
            self.us_phrase_category_menu.pack(side=tk.RIGHT, padx=(4, 6))
        else:
            self.us_phrase_category_menu.pack_forget()
        for child in self.tree.get_children():
            self.tree.delete(child)
        library_entries = self._library_entries()
        if library_entries:
            bank_count = (len(library_entries) + 5) // 6
            self.library_bank %= bank_count
            start = self.library_bank * 6
            visible_entries = list(enumerate(library_entries[start:start + 6], start))
            self.bank_status_var.set(f"{self.library_bank + 1}/{bank_count}")
            self.bank_controls.pack(side=tk.RIGHT)
        else:
            visible_entries = []
            self.bank_status_var.set("")
            self.bank_controls.pack_forget()
        if self.recognition_mode_var.get() == "ASL Alphabet":
            self.guide_title_var.set("ASL ALPHABET  ·  26 letters ·  Select a row to hear it")
            self.tree.heading("ID", text="Letter")
            self.tree.heading("Amharic", text="Example")
            self.tree.heading("English", text="Letter name")
            self.tree.heading("HowToSign", text="Handshape · Tip")
            for row_index, item in enumerate(ASL_ALPHABET_DB):
                self.tree.insert("", tk.END,
                                 values=(item["letter"], item["word"], f"Letter {item['letter']}",
                                         f"{item['instruction']} Tip: {item['tip']}"),
                                 tags=("even" if row_index % 2 == 0 else "odd",))
        elif self.recognition_mode_var.get() == "Amharic Fidel":
            self.guide_title_var.set("AMHARIC FIDEL  ·  34 base characters and seven orders")
            self.tree.heading("ID", text="#")
            self.tree.heading("Amharic", text="Fidel")
            self.tree.heading("English", text="Name / Example")
            self.tree.heading("HowToSign", text="Seven orders · Study note")
            for row_index, item in visible_entries:
                self.tree.insert("", tk.END,
                                 values=(row_index + 1, item["fidel"], item["name"],
                                         f"{item['orders']} · {item['instruction']}"),
                                 tags=("even" if row_index % 2 == 0 else "odd",))
        elif self.recognition_mode_var.get() == "Amharic Days":
            self.guide_title_var.set("ETHIOPIAN DAYS  ·  Handshape + movement recognition · Select row to hear")
            self.tree.heading("ID", text="#")
            self.tree.heading("Amharic", text="Amharic")
            self.tree.heading("English", text="English")
            self.tree.heading("HowToSign", text="Study note")
            for row_index, item in visible_entries:
                self.tree.insert("", tk.END,
                                 values=(row_index + 1, item["amharic"], item["english"], item["how_to_sign"]),
                                 tags=("even" if row_index % 2 == 0 else "odd",))
        elif self.recognition_mode_var.get() == "Amharic Numbers":
            self.guide_title_var.set("AMHARIC NUMBERS  ·  Pose recognition 1–10 · Compound numbers by reference")
            self.tree.heading("ID", text="#")
            self.tree.heading("Amharic", text="Number · Ge’ez · Amharic")
            self.tree.heading("English", text="English word")
            self.tree.heading("HowToSign", text="Handshape / sequence note")
            self.tree.column("ID", width=34, anchor="center")
            self.tree.column("Amharic", width=160, anchor="w")
            self.tree.column("English", width=100, anchor="w")
            self.tree.column("HowToSign", width=220, anchor="w")
            for row_index, item in visible_entries:
                self.tree.insert("", tk.END,
                                 values=(row_index + 1,
                                         f"{item['num']} · {item['geez']} · {item['amharic'].split('(')[0].strip()}",
                                         item["english_word"], item["how_to_sign"]),
                                 tags=("even" if row_index % 2 == 0 else "odd",))
        elif self.recognition_mode_var.get() == "US English Phrases":
            self.guide_title_var.set("60 US ENGLISH ASL PHRASES  ·  6 categories · Select a row to hear")
            self.tree.heading("ID", text="#")
            self.tree.heading("Amharic", text="Amharic aid")
            self.tree.heading("English", text="English phrase")
            self.tree.heading("HowToSign", text="Category · sign guide")
            for row_index, item in visible_entries:
                self.tree.insert("", tk.END,
                                 values=(item["id"] + 1, item["amharic_sub"], item["phrase"],
                                         f"{item['category']} · {item['how_to_sign']}"),
                                 tags=("even" if row_index % 2 == 0 else "odd",))
        else:
            self.guide_title_var.set("30 PHRASE QUICK REFERENCE  ·  Select a row to hear it")
            self.tree.heading("ID", text="#")
            self.tree.heading("Amharic", text="Amharic Phrase")
            self.tree.heading("English", text="English Meaning")
            self.tree.heading("HowToSign", text="How to Perform Sign in Camera")
            for row_index, item in enumerate(SIGN_DATABASE):
                self.tree.insert("", tk.END,
                                 values=(item["id"] + 1, item["amharic"], item["english"], item["how_to_sign"]),
                                 tags=("even" if row_index % 2 == 0 else "odd",))
        self.tree.tag_configure("even", background="#111C2E")
        self.tree.tag_configure("odd", background="#17243A")

    def _load_phrase_examples(self):
        """Load real labeled ASL clips supplied with the project."""
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "datasets", "clerc_epee_asl_subset")
        keypoint_dir = os.path.join(root, "keypoints")
        annotation_dir = os.path.join(root, "annotations")
        if not os.path.isdir(keypoint_dir) or not os.path.isdir(annotation_dir):
            return

        for filename in os.listdir(keypoint_dir):
            if not filename.endswith(".npy"):
                continue
            clip_id = filename[:-4]
            try:
                with open(os.path.join(annotation_dir, clip_id + ".json"), encoding="utf-8") as fh:
                    annotation = json.load(fh)
                source_id = int(annotation.get("phrase_id", -1))
                phrase_id = self.CLERC_TO_US_PHRASE.get(source_id)
                if phrase_id is None:
                    continue
                points = np.load(os.path.join(keypoint_dir, filename), allow_pickle=False)
                segments = annotation.get("segments", [])
                count = self.CLERC_PHRASE_SEGMENTS[source_id]
                if points.ndim != 3 or points.shape[1:] != (128, 3) or len(segments) < count:
                    continue
                fps = float(annotation.get("fps", 30.0))
                start = max(0, int(float(segments[0]["start"]) * fps))
                end = min(len(points), int(float(segments[count - 1]["end"]) * fps) + 1)
                clip = points[start:end, :42, :]
                sequence = np.asarray([
                    self._phrase_landmark_frame_from_points(frame.reshape(2, 21, 3))
                    for frame in clip
                ], dtype=np.float32)
                if len(sequence) >= 12:
                    self.phrase_examples[phrase_id].append(sequence)
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                continue

    def _user_phrase_examples_dir(self):
        return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "datasets", "user_asl_phrase_examples")

    def _load_user_phrase_examples(self):
        """Load locally recorded phrase examples without pickle deserialization."""
        root = self._user_phrase_examples_dir()
        if not os.path.isdir(root):
            return
        for filename in os.listdir(root):
            if not filename.endswith(".npz"):
                continue
            try:
                with np.load(os.path.join(root, filename), allow_pickle=False) as sample:
                    phrase_id = int(sample["phrase_id"])
                    sequence = np.asarray(sample["sequence"], dtype=np.float32)
                if not 0 <= phrase_id < len(US_ENGLISH_PHRASES_DB):
                    continue
                if sequence.ndim != 2 or sequence.shape[1] != 126 or len(sequence) < 12:
                    continue
                if not np.isfinite(sequence).all():
                    continue
                self.phrase_examples[phrase_id].append(sequence)
                self.user_phrase_examples[phrase_id].append(sequence)
                self.user_phrase_example_counts[phrase_id] += 1
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def start_us_phrase_example_recording(self):
        if self.recognition_mode_var.get() != "US English Phrases":
            self.confidence_var.set("Switch to US English Phrases mode to record a phrase example.")
            return
        phrase_id = self.current_us_phrase_idx
        if phrase_id is None:
            self.confidence_var.set("Select a phrase in the phrase list before recording an example.")
            return
        self.phrase_live_frames.clear()
        self.phrase_last_hand_time = None
        self.phrase_recording_target = phrase_id
        phrase = US_ENGLISH_PHRASES_DB[phrase_id]["phrase"]
        self.confidence_var.set(f"Recording example for “{phrase}” · sign it, then lower your hands")

    def _update_phrase_training_status(self):
        supported = sum(len(samples) >= 3 for samples in self.phrase_examples.values())
        personal_total = sum(self.user_phrase_example_counts.values())
        status = f"{supported}/60 phrases trained · {personal_total} personal examples saved"
        self.phrase_training_status_var.set(status)

    @staticmethod
    def _phrase_landmark_frame_from_points(hand_points):
        frame = np.zeros((2, 21, 3), dtype=np.float32)
        hands = [np.asarray(hand, dtype=np.float32) for hand in hand_points]
        hands = [hand for hand in hands if np.abs(hand).sum() > 1e-5]
        hands = sorted(hands, key=lambda hand: float(np.mean(hand[:, 0])))[:2]
        for hand_idx, points in enumerate(hands):
            # Remove camera position and hand-size differences while preserving
            # each finger's shape and movement relative to the wrist.
            points = points.copy()
            wrist = points[0].copy()
            palm_scale = float(np.linalg.norm(points[5, :2] - points[17, :2]))
            palm_scale = max(palm_scale, 1e-4)
            points[:, :2] = (points[:, :2] - wrist[:2]) / palm_scale
            points[:, 2] = (points[:, 2] - wrist[2]) / palm_scale
            frame[hand_idx] = points
        return frame.reshape(126)

    @staticmethod
    def _phrase_landmark_frame(hand_landmarks_list):
        hands = [np.asarray([[point.x, point.y, point.z] for point in hand.landmark], dtype=np.float32)
                 for hand in hand_landmarks_list]
        return EthioSignBridgeApp._phrase_landmark_frame_from_points(hands)

    @staticmethod
    def _resample_phrase_sequence(sequence, target_frames=32):
        sequence = np.asarray(sequence, dtype=np.float32)
        if sequence.ndim != 2 or sequence.shape[1] != 126 or len(sequence) < 2:
            return None
        if not np.isfinite(sequence).all():
            return None
        # Reshape landmarks before reducing: summing axis=1 first collapses each
        # frame to one scalar and makes the subsequent (2, 63) reshape invalid.
        hands = sequence.reshape(len(sequence), 2, 63)
        visible = np.any(np.abs(hands).sum(axis=2) > 1e-5, axis=1)
        sequence = sequence[visible]
        if len(sequence) < 2:
            return None
        source = np.linspace(0.0, 1.0, len(sequence))
        target = np.linspace(0.0, 1.0, target_frames)
        output = np.empty((target_frames, sequence.shape[1]), dtype=np.float32)
        for feature_idx in range(sequence.shape[1]):
            output[:, feature_idx] = np.interp(target, source, sequence[:, feature_idx])
        return output

    @staticmethod
    def _mirror_phrase_sequence(sequence):
        points = np.asarray(sequence, dtype=np.float32).reshape(-1, 2, 21, 3).copy()
        points[:, :, :, 0] *= -1.0
        return points[:, ::-1].reshape(-1, 126)

    def _predict_us_phrase(self, sequence):
        """DTW-based sequence matcher using real-data examples. Used for gesture-completion matching."""
        classes = {}
        for phrase_id, samples in self.phrase_examples.items():
            personal = self.user_phrase_examples.get(phrase_id, [])
            selected = personal if len(personal) >= 3 else samples
            if len(selected) >= 3:
                classes[phrase_id] = selected
        if not classes:
            return None, 0.0, ""
        query = self._resample_phrase_sequence(sequence)
        if query is None:
            return None, 0.0, "The hand movement was too short to classify."

        distances = {}
        thresholds = {}
        for phrase_id, samples in classes.items():
            templates = [self._resample_phrase_sequence(sample) for sample in samples]
            templates = [template for template in templates if template is not None]
            if len(templates) < 3:
                continue
            sample_distances = [min(
                float(np.mean(np.abs(query - template))),
                float(np.mean(np.abs(query - self._mirror_phrase_sequence(template))))
            ) for template in templates]
            distances[phrase_id] = float(np.mean(sorted(sample_distances)[:min(3, len(sample_distances))]))
            peer_distances = []
            for index, template in enumerate(templates):
                peers = [min(
                    float(np.mean(np.abs(template - other))),
                    float(np.mean(np.abs(template - self._mirror_phrase_sequence(other))))
                ) for other_index, other in enumerate(templates) if other_index != index]
                if peers:
                    peer_distances.append(min(peers))
            if peer_distances:
                # Relaxed threshold multiplier (was 1.5x, now 2.2x) to compensate for
                # the domain gap between CLERC studio clips and live webcam footage.
                thresholds[phrase_id] = max(0.08, min(0.80, float(np.quantile(peer_distances, 0.90) * 2.2)))

        ranked = sorted(distances.items(), key=lambda pair: pair[1])
        if not ranked:
            return None, 0.0, "No complete real-data templates are available."
        phrase_id, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else float("inf")
        # Use a generous default threshold (was 0.08, now 0.60) so live webcam
        # data at different distances/lighting still matches.
        threshold = thresholds.get(phrase_id, 0.60)
        margin = second - best
        # Relaxed margin condition (was best*0.04, now best*0.02)
        if best > threshold or margin < max(0.005, best * 0.02):
            return None, 0.0, ""
        confidence = max(0.0, min(1.0, 1.0 - best / threshold))
        return phrase_id, confidence, ""

    def _process_us_phrase_frame(self, frame, hand_landmarks_list):
        """Per-frame English phrase recognition using dual-path:
        1. Instant 10-D biomechanical feature matcher (works for all 60 phrases, every frame).
        2. Sequence DTW completion matcher (5 real-data phrases, gesture-level confirmation).
        """
        now = time.monotonic()
        h, w = frame.shape[:2]
        if self.phrase_ignore_until_release:
            return

        # ── PATH 1: Per-frame 10-D biomechanical feature matching (instant, all 60 phrases) ──
        feat = self.en_phrase_engine.extract_hand_features(hand_landmarks_list, w, h)
        if feat is not None:
            feat_phrase_id, feat_conf = self.en_phrase_engine.predict_phrase(feat)
            if feat_phrase_id is not None and feat_conf >= 0.42:
                self.en_phrase_prediction_history.append(feat_phrase_id)
                if len(self.en_phrase_prediction_history) >= 5:
                    most_common_id, vote_count = Counter(self.en_phrase_prediction_history).most_common(1)[0]
                    # Require majority vote for stability
                    if vote_count >= 4:
                        item = US_ENGLISH_PHRASES_DB[most_common_id]
                        speak_key = f"en_{most_common_id}"
                        self.detected_amharic_var.set(item.get("amharic_sub", ""))
                        self.detected_english_var.set(f"{item['symbol']}  {item['phrase']}  —  {item['how_to_sign'][:60]}…")
                        self.confidence_var.set(
                            f"ASL Phrase match {feat_conf * 100:.0f}%  ·  {item['category']}  ·  {item['phrase']}"
                        )
                        self.current_us_phrase_idx = most_common_id
                        if self.auto_speak_var.get() and speak_key != self.phrase_last_spoken_en:
                            self.phrase_last_spoken_en = speak_key
                            self.audio_engine.speak(
                                item.get("amharic_sub", item["phrase"]),
                                item["phrase"], item["phrase"], "English"
                            )
            else:
                self.en_phrase_prediction_history.clear()

        # ── PATH 2: Sequence (gesture completion) DTW — accumulate frames while hand visible ──
        self.phrase_live_frames.append(self._phrase_landmark_frame(hand_landmarks_list))
        self.phrase_last_hand_time = now
        if self.phrase_recording_target is not None:
            phrase = US_ENGLISH_PHRASES_DB[self.phrase_recording_target]["phrase"]
            instruction = f"REC '{phrase}' · lower hands to save example"
        else:
            instruction = "Hold & complete the sign · lower hands briefly to confirm"
        cv2.putText(frame, instruction,
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 149, 237), 1)
        if len(self.phrase_live_frames) > 180:
            self._finish_us_phrase_sequence()
            self.phrase_ignore_until_release = True

    def _process_us_phrase_no_hand(self):
        now = time.monotonic()
        if self.phrase_ignore_until_release:
            self.phrase_ignore_until_release = False
        # Clear per-frame history when hands drop
        self.en_phrase_prediction_history.clear()
        if (self.phrase_live_frames and self.phrase_last_hand_time is not None
                and now - self.phrase_last_hand_time >= 0.40):
            self._finish_us_phrase_sequence()

    def _finish_us_phrase_sequence(self):
        sequence = self.phrase_live_frames
        self.phrase_live_frames = []
        self.phrase_last_hand_time = None
        recording_target = self.phrase_recording_target
        if recording_target is not None:
            self.phrase_recording_target = None
            if len(sequence) < 12:
                self.confidence_var.set("Example too short · hold the complete sign, then lower your hands")
                return
            sequence = np.asarray(sequence, dtype=np.float32)
            try:
                root = self._user_phrase_examples_dir()
                os.makedirs(root, exist_ok=True)
                path = os.path.join(root, f"phrase_{recording_target}_{time.time_ns()}.npz")
                np.savez_compressed(path, phrase_id=np.asarray(recording_target, dtype=np.int32),
                                    sequence=sequence)
            except OSError as exc:
                self.confidence_var.set(f"Could not save phrase example: {exc}")
                return
            self.phrase_examples[recording_target].append(sequence)
            self.user_phrase_examples[recording_target].append(sequence)
            self.user_phrase_example_counts[recording_target] += 1
            self._update_phrase_training_status()
            phrase = US_ENGLISH_PHRASES_DB[recording_target]["phrase"]
            count = len(self.phrase_examples[recording_target])
            self.confidence_var.set(
                f"Saved example for {phrase} · {count} total · record at least 3 examples for personalized recognition"
            )
            return
        if len(sequence) < 12:
            return  # Too short — silently ignore (per-frame path already shows feedback)
        if time.monotonic() - self.phrase_last_result_time < 0.8:
            return
        self.phrase_last_result_time = time.monotonic()

        # DTW sequence match (boosts the 5 real-data phrases with extra confirmation)
        phrase_id, confidence, reason = self._predict_us_phrase(sequence)
        if phrase_id is not None:
            item = US_ENGLISH_PHRASES_DB[phrase_id]
            self.select_english_phrase(phrase_id, speak_now=self.auto_speak_var.get())
            self.confidence_var.set(
                f"Sequence match {confidence * 100:.0f}%  ·  {item['phrase']}"
            )

    def update_camera_frame(self):
        if not self.camera_running:
            return

        ret, frame = (False, None)
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()

        if not ret or frame is None:
            # Generate visual diagnostic canvas if no webcam is plugged in
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:] = (30, 41, 59)
            cv2.putText(frame, "WEBCAM FEED READY (Plug in USB/Laptop Camera)", (45, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (56, 189, 248), 2)
            cv2.putText(frame, "Select a row in the learning table to hear it.", (45, 260),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (148, 163, 184), 1)
        else:
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Draw Horizontal Height Zone Guides (High = Head, Mid = Chest, Low = Stomach)
            cv2.line(frame, (0, int(h * 0.42)), (w, int(h * 0.42)), (71, 85, 105), 1)
            cv2.line(frame, (0, int(h * 0.68)), (w, int(h * 0.68)), (71, 85, 105), 1)
            cv2.putText(frame, "HIGH ZONE (Head/Temple)", (10, int(h * 0.42) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1)
            cv2.putText(frame, "MID ZONE (Chin/Chest)", (10, int(h * 0.68) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1)
            cv2.putText(frame, "LOW ZONE (Lower Chest/Waist)", (10, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1)

            current_mode = self.recognition_mode_var.get()
            camera_mode = current_mode in (
                "Amharic Phrases", "ASL Alphabet", "Amharic Fidel", "Amharic Days", "Amharic Numbers",
                "US English Phrases"
            )
            if MEDIAPIPE_AVAILABLE and self.hands_detector and camera_mode:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands_detector.process(rgb)

                if results.multi_hand_landmarks:
                    self.no_hand_since = None
                    for hand_lms in results.multi_hand_landmarks:
                        self.mp_draw.draw_landmarks(
                            frame,
                            hand_lms,
                            self.mp_hands.HAND_CONNECTIONS
                        )

                    if current_mode == "ASL Alphabet":
                        self.prediction_history.clear()
                        letter, confidence = ASLAlphabetRecognizer.recognize(results.multi_hand_landmarks)
                        if letter:
                            self.asl_prediction_history.append(letter)
                            stable_letter, count = Counter(self.asl_prediction_history).most_common(1)[0]
                            if count >= 2 and len(self.asl_prediction_history) >= 3:
                                item = next(entry for entry in ASL_ALPHABET_DB if entry["letter"] == stable_letter)
                                key = f"ASL-{stable_letter}"
                                self.detected_amharic_var.set(f"ASL LETTER  {stable_letter}")
                                self.detected_english_var.set(
                                    f"Letter {stable_letter} · {item['word']} — {item['instruction']}"
                                )
                                self.confidence_var.set(
                                    f"ASL match {confidence * 100:.0f}% · Change handshape to spell the next letter"
                                )
                                self.current_asl_letter = stable_letter
                                if self.auto_speak_var.get() and key != self.last_spoken_id:
                                    self.last_spoken_id = key
                                    self.audio_engine.speak(stable_letter, stable_letter, stable_letter, "English")
                        else:
                            self.asl_prediction_history.clear()
                            self.confidence_var.set(
                                "ASL: hold a clear handshape; trace J down-and-curve or Z in three strokes"
                            )
                    elif current_mode == "US English Phrases":
                        self.asl_prediction_history.clear()
                        self._process_us_phrase_frame(frame, results.multi_hand_landmarks)
                    elif current_mode in ("Amharic Fidel", "Amharic Days", "Amharic Numbers"):
                        self.prediction_history.clear()
                        self.asl_prediction_history.clear()
                        if current_mode == "Amharic Numbers":
                            self._process_number_hand(frame, results.multi_hand_landmarks)
                        elif current_mode == "Amharic Days":
                            self._process_day_hand(frame, results.multi_hand_landmarks)
                        else:
                            self._process_library_hand(frame, results.multi_hand_landmarks)
                    else:
                        self.asl_prediction_history.clear()
                        feat = self.ai_engine.extract_hand_features(results.multi_hand_landmarks, w, h)
                        sign_id, conf = self.ai_engine.predict_sign(feat)

                        if sign_id is not None and conf >= 0.55:
                            self.prediction_history.append(sign_id)
                            most_common_id, count = Counter(self.prediction_history).most_common(1)[0]
                            if count >= 3 and len(self.prediction_history) >= 4:
                                matched = SIGN_DATABASE[most_common_id]
                                self.current_sign_item = matched
                                self.detected_amharic_var.set(matched["amharic"])
                                self.detected_english_var.set(f"{matched['english']}  —  [{matched['how_to_sign']}]")
                                zone_names = {0.0: "HIGH (Head)", 0.5: "MID (Chest)", 1.0: "LOW (Waist)"}
                                z_str = zone_names.get(float(feat[5]), "MID")
                                hands_cnt = int(feat[6]) + 1
                                self.confidence_var.set(
                                    f"AI Confidence: {conf*100:.1f}% | Hands: {hands_cnt} | Zone: {z_str}"
                                )

                                if self.auto_speak_var.get() and most_common_id != self.last_spoken_id:
                                    self.last_spoken_id = most_common_id
                                    self.speak_item(matched)
                else:
                    self.prediction_history.clear()
                    self.asl_prediction_history.clear()
                    if current_mode == "ASL Alphabet":
                        ASLAlphabetRecognizer.motion_history.clear()
                        ASLAlphabetRecognizer.pending_j_since = None
                        self.current_asl_letter = None
                    elif current_mode == "US English Phrases":
                        self._process_us_phrase_no_hand()
                    self.number_prediction_history.clear()
                    self.day_prediction_history.clear()
                    if self.no_hand_since is None:
                        self.no_hand_since = time.monotonic()
                    if current_mode == "ASL Alphabet":
                        self.confidence_var.set("No hand detected · show one full hand clearly in the camera")
                    if self.no_hand_since is not None and time.monotonic() - self.no_hand_since >= 0.65:
                        self.last_spoken_id = None
                        self.phrase_last_spoken_en = None
                        self.library_pad_candidate = None
                        self.library_pad_since = None
                        self.library_last_activation_key = None
                        self.library_smoothed_center = None
                        self.current_number_idx = None
                        self.number_recognizer.thumb_up_motion.clear()
                        self.current_day_idx = None
                        self.day_recognizer.reset()
            else:
                self.prediction_history.clear()
                self.asl_prediction_history.clear()
                self.number_prediction_history.clear()
                self.day_prediction_history.clear()
                if current_mode == "US English Phrases":
                    cv2.putText(frame, "US ENGLISH ASL PHRASES  ·  60 Phrases  ·  AI Biomechanical + Sequence Matching", (14, h - 46),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (74, 222, 128), 1)
                    cv2.putText(frame, "Show your hand & hold the sign  ·  Recognized instantly from handshape + zone",
                                (14, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (226, 232, 240), 1)
                elif not camera_mode:
                    cv2.putText(frame, "LEARNING LIBRARY  ·  Select a row in the table", (18, h - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (74, 222, 128), 2)

        # Convert OpenCV BGR -> Tkinter PhotoImage
        rgb_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(rgb_display)
        display_w = self.video_label.winfo_width()
        display_h = self.video_label.winfo_height()
        if display_w > 1 and display_h > 1:
            resampling = getattr(Image, "Resampling", Image)
            img_pil.thumbnail((display_w, display_h), resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(image=img_pil)
        self.video_label.imgtk = img_tk
        self.video_label.configure(image=img_tk)

        self.root.after(30, self.update_camera_frame)

    # -------------------------------------------------------------------------
    # INTERACTIVE ACTIONS: SPEAKING & LISTENING
    # -------------------------------------------------------------------------
    def on_table_row_clicked(self, event):
        if self._suppress_table_event:
            return
        selected = self.tree.selection()
        if not selected:
            return
        values = self.tree.item(selected[0], "values")
        if self.recognition_mode_var.get() == "US English Phrases":
            self.select_english_phrase(int(values[0]) - 1)
            return
        if self.recognition_mode_var.get() == "ASL Alphabet":
            letter = str(values[0])
            item = next((entry for entry in ASL_ALPHABET_DB if entry["letter"] == letter), None)
            if item is None:
                return
            self.current_asl_letter = letter
            self.detected_amharic_var.set(f"ASL LETTER  {letter}")
            self.detected_english_var.set(
                f"{item['word']}  —  {item['instruction']}  {item['tip']}"
            )
            self.confidence_var.set("Alphabet reference · J and Z require movement")
            self.audio_engine.speak(letter, letter, letter, "English")
            return
        learning_mode = self.recognition_mode_var.get()
        if learning_mode in ("Amharic Fidel", "Amharic Days", "Amharic Numbers"):
            item_index = int(values[0]) - 1
            self.select_learning_item(learning_mode, item_index)
            return
        sign_idx = int(values[0]) - 1
        matched = SIGN_DATABASE[sign_idx]
        self.current_asl_letter = None
        self.current_sign_item = matched
        self.detected_amharic_var.set(matched["amharic"])
        self.detected_english_var.set(f"{matched['english']}  —  [{matched['how_to_sign']}]")
        self.confidence_var.set("Reference phrase selected · prototype similarity is not an accuracy score")
        self.speak_item(matched)

    def select_learning_item(self, learning_mode, item_index, speak_now=True):
        if learning_mode == "Amharic Fidel":
            item = AMHARIC_FIDEL_DB[item_index]
            amharic, english = item["fidel"], item["name"].split("(")[0].strip()
            pronunciation = item["name"].split("(")[0].strip()
            title = f"ፊደል፡ {item['fidel']} — {item['name']}"
            detail = f"የፊደሉ ቤተሰብ፡ {item['orders']} — {item['instruction']}"
        elif learning_mode == "Amharic Days":
            item = AMHARIC_DAYS_DB[item_index]
            amharic = item["amharic"]
            english = item["english"].split("(")[0].strip()
            pronunciation = item["amharic"].split("(")[-1].replace(")", "").strip()
            title = f"የሳምንቱ ቀን፡ {item['amharic']}"
            detail = f"{item['english']} — {item['how_to_sign']}"
        else:
            item = AMHARIC_NUMBERS_DB[item_index]
            amharic, english = item["amharic"], item["english_word"]
            pronunciation = item["amharic"].split("(")[-1].replace(")", "").strip()
            title = f"ቁጥር {item['num']} ({item['geez']})፡ {item['amharic']} — {item['english_word']}"
            detail = f"English: {item['english_word']} — {item['how_to_sign']}"

        self.current_learning_item = (learning_mode, item_index)
        self.detected_amharic_var.set(title)
        self.detected_english_var.set(detail)
        self.confidence_var.set("Learning reference · Amharic pronunciation")
        if speak_now:
            self.audio_engine.speak(amharic, english, pronunciation, self.output_lang_var.get())

    def speak_item(self, item):
        self.audio_engine.speak(
            item["amharic"], item["english"], item["phonetic"], self.output_lang_var.get()
        )

    def select_english_phrase(self, phrase_index, speak_now=True):
        item = US_ENGLISH_PHRASES_DB[phrase_index]
        self.current_us_phrase_idx = phrase_index
        self.current_learning_item = None
        self.current_asl_letter = None
        self.detected_amharic_var.set(item["amharic_sub"])
        self.detected_english_var.set(f"{item['phrase']}  —  {item['category']}\n{item['how_to_sign']}")
        self.confidence_var.set(f"ASL English phrase {phrase_index + 1}/60 · Selected from reference library")
        self._update_phrase_training_status()
        if speak_now:
            # Always speak English for English phrases regardless of the global output language
            self.audio_engine.speak(item["amharic_sub"], item["phrase"], item["phrase"], "English")

    def animate_selected_english_phrase(self):
        if (self.recognition_mode_var.get() != "US English Phrases"
                or self.current_us_phrase_idx is None):
            self.confidence_var.set("Select a phrase in US English Phrases mode first.")
            return
        phrase = US_ENGLISH_PHRASES_DB[self.current_us_phrase_idx]["phrase"]
        self.open_gesture_avatar()
        self.avatar_input_var.set(phrase)
        self.start_gesture_animation(True, phrase)

    def manual_speak_current(self):
        if getattr(self, "current_learning_item", None):
            mode, item_index = self.current_learning_item
            self.select_learning_item(mode, item_index)
            return
        if (self.recognition_mode_var.get() == "US English Phrases"
                and self.current_us_phrase_idx is not None):
            self.select_english_phrase(self.current_us_phrase_idx)
            return
        if (self.recognition_mode_var.get() == "ASL Alphabet"
                and getattr(self, "current_asl_letter", None)):
            letter = self.current_asl_letter
            self.audio_engine.speak(letter, letter, letter, "English")
            return
        if hasattr(self, "current_sign_item") and self.current_sign_item:
            m = self.current_sign_item
            self.speak_item(m)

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
                "Run ./setup_ubuntu.sh first to install SpeechRecognition & PyAudio, or use the text box below to demonstrate live!"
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
        if self.hands_detector and hasattr(self.hands_detector, "close"):
            self.hands_detector.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = EthioSignBridgeApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
