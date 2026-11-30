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
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
import time
import math
import queue
import pickle
import threading
import subprocess
import re
import json
import hashlib
import shutil
from collections import deque, Counter
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk, messagebox
from sign_text import (LANGUAGES, FIELDS, Transcript, StableCommitter, phrase_token,
                       learning_token, motion_token, enrich_days, speech_payload)
from zone_calibration import ZoneCalibration, CalibrationWindow, hand_center

try:
    import customtkinter as ctk
    CTK_AVAILABLE = True
except ImportError:
    CTK_AVAILABLE = False

import numpy as np
import cv2
from PIL import Image, ImageTk, ImageDraw, ImageFont

# Legacy synthetic models are not loaded or trained by the live app.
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
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def process(self, rgb_frame):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = max(time.monotonic_ns() // 1_000_000, self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self.detector.detect_for_video(image, timestamp_ms)
        hands = [SimpleNamespace(landmark=landmarks) for landmarks in result.hand_landmarks]
        return SimpleNamespace(multi_hand_landmarks=hands, multi_handedness=result.handedness)

    def close(self):
        self.detector.close()


class MediaPipeDrawingAdapter:
    @staticmethod
    def draw_landmarks(frame, hand_landmarks, connections, hand_idx=0):
        height, width = frame.shape[:2]
        points = [
            (int(landmark.x * width), int(landmark.y * height))
            for landmark in hand_landmarks.landmark
        ]
        # Distinguish hand 1 (emerald green) vs hand 2 (cyber blue / orange)
        line_col = (74, 222, 128) if hand_idx == 0 else (248, 189, 56)
        pt_col = (250, 204, 21) if hand_idx == 0 else (0, 115, 255)
        for start, end in connections:
            cv2.line(frame, points[start], points[end], line_col, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 3, pt_col, -1, cv2.LINE_AA)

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

# State-of-the-Art Neural Ethiopian & African Voices (Edge-TTS)
try:
    import edge_tts
    import asyncio
    EDGE_TTS_AVAILABLE = True
except ImportError:
    EDGE_TTS_AVAILABLE = False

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


# =========================================================================================
# MULTI-ETHIOPIAN LANGUAGE SUPPORT (AFAAN OROMOO, TIGRINYA, SOMALI)
# =========================================================================================
ETHIOPIAN_PHRASE_TRANSLATIONS = {
    0: {
        "oromo": "Nagaa (Akkam)",
        "tigrinya": "ሰላም (Selam)",
        "somali": "Nabad",
        "phonetic_oromo": "Nagaa",
        "phonetic_tigrinya": "Selam",
        "phonetic_somali": "Nabad",
    },
    1: {
        "oromo": "Beeka / Hubadheera",
        "tigrinya": "ይፈልጥ እየ (Yifelt eye)",
        "somali": "Waan ogahay",
        "phonetic_oromo": "Beeka",
        "phonetic_tigrinya": "Yifelt eye",
        "phonetic_somali": "Waan ogahay",
    },
    2: {
        "oromo": "Hin beeku",
        "tigrinya": "ኣይፈልጥን (Ayfeltin)",
        "somali": "Ma aqaano",
        "phonetic_oromo": "Hin beeku",
        "phonetic_tigrinya": "Ayfeltin",
        "phonetic_somali": "Ma aqaano",
    },
    3: {
        "oromo": "Eeyyee",
        "tigrinya": "እወ (Ewe)",
        "somali": "Haa",
        "phonetic_oromo": "Eeyyee",
        "phonetic_tigrinya": "Ewe",
        "phonetic_somali": "Haa",
    },
    4: {
        "oromo": "Miti / Lakki",
        "tigrinya": "ኣይኮነን (Aykonen)",
        "somali": "Maya",
        "phonetic_oromo": "Lakki",
        "phonetic_tigrinya": "Aykonen",
        "phonetic_somali": "Maya",
    },
    5: {
        "oromo": "Mana Barumsaa",
        "tigrinya": "ቤት ትምህርቲ (Bet Timhirti)",
        "somali": "Dugsiga",
        "phonetic_oromo": "Mana Barumsaa",
        "phonetic_tigrinya": "Bet Timhirti",
        "phonetic_somali": "Dugsiga",
    },
    6: {
        "oromo": "Gaaffii qaba",
        "tigrinya": "ሕቶ ኣሎኒ (Hito aleni)",
        "somali": "Su'aal baan qabaa",
        "phonetic_oromo": "Gaaffii qaba",
        "phonetic_tigrinya": "Hito aleni",
        "phonetic_somali": "Suaal baan qabaa",
    },
    7: {
        "oromo": "Lakkoofsa Bilbilaa",
        "tigrinya": "ቁጽሪ ተሌፎን (Kutsri Telefon)",
        "somali": "Lambarka taleefanka",
        "phonetic_oromo": "Lakkoofsa Bilbilaa",
        "phonetic_tigrinya": "Kutsri Telefon",
        "phonetic_somali": "Lambarka taleefanka",
    },
    8: {
        "oromo": "Galatoomaa",
        "tigrinya": "የቐንየለይ (Yekenyeley)",
        "somali": "Mahadsanid",
        "phonetic_oromo": "Galatoomaa",
        "phonetic_tigrinya": "Yekenyeley",
        "phonetic_somali": "Mahadsanid",
    },
    9: {
        "oromo": "Fayyaa dha / Gaarii dha",
        "tigrinya": "ደሓን እየ (Dehan eye)",
        "somali": "Waan fiicanahay",
        "phonetic_oromo": "Fayyaa dha",
        "phonetic_tigrinya": "Dehan eye",
        "phonetic_somali": "Waan fiicanahay",
    },
    10: {
        "oromo": "Ana / Ani",
        "tigrinya": "ኣነ (Ane)",
        "somali": "Aniga",
        "phonetic_oromo": "Ani",
        "phonetic_tigrinya": "Ane",
        "phonetic_somali": "Aniga",
    },
    11: {
        "oromo": "Ilaali",
        "tigrinya": "ተመልከት (Temelket)",
        "somali": "Fiiri",
        "phonetic_oromo": "Ilaali",
        "phonetic_tigrinya": "Temelket",
        "phonetic_somali": "Fiiri",
    },
    12: {
        "oromo": "Bishaan barbaada",
        "tigrinya": "ማይ ደልየ (May deliye)",
        "somali": "Biyo baan rabaa",
        "phonetic_oromo": "Bishaan barbaada",
        "phonetic_tigrinya": "May deliye",
        "phonetic_somali": "Biyo baan rabaa",
    },
    13: {
        "oromo": "Dhiifama",
        "tigrinya": "ይቕሬታ (Yikreta)",
        "somali": "I cafi",
        "phonetic_oromo": "Dhiifama",
        "phonetic_tigrinya": "Yikreta",
        "phonetic_somali": "I cafi",
    },
    14: {
        "oromo": "Sin jaalladha",
        "tigrinya": "የፍቅረካ (Yefikreka)",
        "somali": "Waan ku jecelahay",
        "phonetic_oromo": "Sin jaalladha",
        "phonetic_tigrinya": "Yefikreka",
        "phonetic_somali": "Waan ku jecelahay",
    },
    15: {
        "oromo": "Nyaata / Nyaachuu",
        "tigrinya": "ምግቢ (Migbi)",
        "somali": "Cunto",
        "phonetic_oromo": "Nyaata",
        "phonetic_tigrinya": "Migbi",
        "phonetic_somali": "Cunto",
    },
    16: {
        "oromo": "Dhaabbadhu / Eegi",
        "tigrinya": "ደው በል (Dew bel)",
        "somali": "Joogso",
        "phonetic_oromo": "Dhaabbadhu",
        "phonetic_tigrinya": "Dew bel",
        "phonetic_somali": "Joogso",
    },
    17: {
        "oromo": "Daqiiqaa tokko",
        "tigrinya": "ሓንቲ ደቒቕ (Hanti dekik)",
        "somali": "Hal daqiiqo",
        "phonetic_oromo": "Daqiiqaa tokko",
        "phonetic_tigrinya": "Hanti dekik",
        "phonetic_somali": "Hal daqiiqo",
    },
    18: {
        "oromo": "Waliin haa deemnu",
        "tigrinya": "ብሓባር ንኺድ (Bihabar nikid)",
        "somali": "Aan isla tagno",
        "phonetic_oromo": "Waliin haa deemnu",
        "phonetic_tigrinya": "Bihabar nikid",
        "phonetic_somali": "Aan isla tagno",
    },
    19: {
        "oromo": "Gaarii dha",
        "tigrinya": "ጽቡቕ እዩ (Tsubuk eyu)",
        "somali": "Waa fiican tahay",
        "phonetic_oromo": "Gaarii dha",
        "phonetic_tigrinya": "Tsubuk eyu",
        "phonetic_somali": "Waa fiican tahay",
    },
    20: {
        "oromo": "Rakkon hin jiru",
        "tigrinya": "ጸገም የለን (Tsegem yelen)",
        "somali": "Dhib maleh",
        "phonetic_oromo": "Rakkon hin jiru",
        "phonetic_tigrinya": "Tsegem yelen",
        "phonetic_somali": "Dhib maleh",
    },
    21: {
        "oromo": "Tole / Hayyee",
        "tigrinya": "ሕራይ (Hray)",
        "somali": "Haye",
        "phonetic_oromo": "Tole",
        "phonetic_tigrinya": "Hray",
        "phonetic_somali": "Haye",
    },
    22: {
        "oromo": "Waaqayyo haa galatoomu",
        "tigrinya": "እግዚኣብሄር ይመስገን (Egziabher Yimesgen)",
        "somali": "Ilaah baa mahad leh",
        "phonetic_oromo": "Waaqayyo haa galatoomu",
        "phonetic_tigrinya": "Egziabher Yimesgen",
        "phonetic_somali": "Ilaah baa mahad leh",
    },
    23: {
        "oromo": "Akkam jirta?",
        "tigrinya": "ከመይ ኣለኻ? (Kemey aleka?)",
        "somali": "Sidee tahay?",
        "phonetic_oromo": "Akkam jirta",
        "phonetic_tigrinya": "Kemey aleka",
        "phonetic_somali": "Sidee tahay",
    },
    24: {
        "oromo": "Maaloo / Mee",
        "tigrinya": "በጃኻ (Bejaka)",
        "somali": "Fadlan",
        "phonetic_oromo": "Maaloo",
        "phonetic_tigrinya": "Bejaka",
        "phonetic_somali": "Fadlan",
    },
    25: {
        "oromo": "Gargaarsa barbaada",
        "tigrinya": "ሓገዝ እደሊ ኣለኹ (Hagez edeli aleku)",
        "somali": "Caawimaad baan rabaa",
        "phonetic_oromo": "Gargaarsa barbaada",
        "phonetic_tigrinya": "Hagez edeli aleku",
        "phonetic_somali": "Caawimaad baan rabaa",
    },
    26: {
        "oromo": "Maqaan kee eenyu?",
        "tigrinya": "ሽምካ መን እዩ? (Shimka men eyu?)",
        "somali": "Magacaa?",
        "phonetic_oromo": "Maqaan kee eenyu",
        "phonetic_tigrinya": "Shimka men eyu",
        "phonetic_somali": "Magacaa",
    },
    27: {
        "oromo": "Maatii / Hawaasa",
        "tigrinya": "ስድራቤት (Sidrabet)",
        "somali": "Qoys / Bulsho",
        "phonetic_oromo": "Maatii",
        "phonetic_tigrinya": "Sidrabet",
        "phonetic_somali": "Qoys",
    },
    28: {
        "oromo": "Hojii / Piroojektii",
        "tigrinya": "ስራሕ / ፕሮጀክት (Sirah)",
        "somali": "Shaqo / Mashruuc",
        "phonetic_oromo": "Hojii",
        "phonetic_tigrinya": "Sirah",
        "phonetic_somali": "Shaqo",
    },
    29: {
        "oromo": "Nagaan turi",
        "tigrinya": "ደሓን ኩን (Dehan kun)",
        "somali": "Nabad gelyo",
        "phonetic_oromo": "Nagaan turi",
        "phonetic_tigrinya": "Dehan kun",
        "phonetic_somali": "Nabad gelyo",
    },
}

MULTILINGUAL_PHRASES = ETHIOPIAN_PHRASE_TRANSLATIONS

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
    },
    # --- GROUP E: ADDITIONAL EVERYDAY & EMERGENCY ETHIOPIAN PHRASES ---
    {
        "id": 30,
        "amharic": "እንደምን አደሩ (Endemin Aderu)",
        "english": "Good morning",
        "phonetic": "Endemin Aderu",
        "how_to_sign": "Open 1 hand from chin moving upward towards forehead like the rising sun.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.0, 1.0],
        "oromo": "Akkam bultan? (Barii gaarii)",
        "tigrinya": "ከመይ ሓዲርኩም? (Kemey hadirkoom?)",
        "somali": "Subax wanaagsan",
        "phonetic_oromo": "Akkam bultan",
        "phonetic_tigrinya": "Kemey hadirkoom",
        "phonetic_somali": "Subax wanaagsan",
    },
    {
        "id": 31,
        "amharic": "እንደምን ዋሉ (Endemin Walu)",
        "english": "Good afternoon",
        "phonetic": "Endemin Walu",
        "how_to_sign": "Hold 1 flat open hand at mid chest height with palm facing down, sweeping smoothly.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.5, 0.0, 0.0],
        "oromo": "Akkam ooltan?",
        "tigrinya": "ከመይ ውዒልኩም? (Kemey weilkoom?)",
        "somali": "Galab wanaagsan",
        "phonetic_oromo": "Akkam ooltan",
        "phonetic_tigrinya": "Kemey weilkoom",
        "phonetic_somali": "Galab wanaagsan",
    },
    {
        "id": 32,
        "amharic": "እንኳን ደህና መጣህ (Enkwan Dehna Metah)",
        "english": "Welcome",
        "phonetic": "Enkwan Dehna Metah",
        "how_to_sign": "Hold BOTH open palms facing up at chest level, sweeping inwards towards yourself.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.6, 0.0, 1.0],
        "oromo": "Baga nagaan dhuftan",
        "tigrinya": "እንቋዕ ደሓን መጻእኩም (Enkwae dehan metsaekoom)",
        "somali": "Soo dhowow",
        "phonetic_oromo": "Baga nagaan dhuftan",
        "phonetic_tigrinya": "Enkwae dehan metsaekoom",
        "phonetic_somali": "Soo dhowow",
    },
    {
        "id": 33,
        "amharic": "ሐኪም / ህመም (Hakim / Himem)",
        "english": "Doctor / Sick or In Pain",
        "phonetic": "Hakim",
        "how_to_sign": "Tap your wrist or pulse area with 2 fingers (Index + Middle) at chest level.",
        "features": [0.0, 1.0, 1.0, 0.0, 0.0, 0.5, 1.0, 0.2, 0.0, 1.0],
        "oromo": "Doktora / Na dhukkuba",
        "tigrinya": "ሓኪም / የሕመኒ ኣሎ (Hakim / Yehmeni alo)",
        "somali": "Dhaqtar / Waan xanuunsanahay",
        "phonetic_oromo": "Doktora",
        "phonetic_tigrinya": "Hakim",
        "phonetic_somali": "Dhaqtar",
    },
    {
        "id": 34,
        "amharic": "መድኃኒት (Medhanit)",
        "english": "Medicine or Pharmacy",
        "phonetic": "Medhanit",
        "how_to_sign": "Rotate middle finger tip in the open palm of the other hand at chest level.",
        "features": [0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 1.0, 0.2, 0.0, 1.0],
        "oromo": "Qoricha",
        "tigrinya": "መድሃኒት (Medhanit)",
        "somali": "Daawo",
        "phonetic_oromo": "Qoricha",
        "phonetic_tigrinya": "Medhanit",
        "phonetic_somali": "Daawo",
    },
    {
        "id": 35,
        "amharic": "ድንገተኛ አደጋ (Dingetenya Adega)",
        "english": "Emergency or Urgent Help",
        "phonetic": "Dingetenya Adega",
        "how_to_sign": "Raise 1 closed FIST at high forehead level with thumb folded across.",
        "features": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
        "oromo": "Balaan tasaa / Ariifachiisaa",
        "tigrinya": "ድንገተይና ሓደጋ (Dingeteyna Hadega)",
        "somali": "Xaalad degdeg ah",
        "phonetic_oromo": "Balaan tasaa",
        "phonetic_tigrinya": "Dingeteyna Hadega",
        "phonetic_somali": "Degdeg",
    },
    {
        "id": 36,
        "amharic": "ስንት ነው? (Sint New?)",
        "english": "How much does it cost?",
        "phonetic": "Sint New",
        "how_to_sign": "Rub thumb and index fingertips together at chest level (Money / Price sign).",
        "features": [1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0],
        "oromo": "Meeqa gatiin isaa?",
        "tigrinya": "ክንዲ ክንደይ እዩ? (Kindi kindey eyu?)",
        "somali": "Waa meeqo?",
        "phonetic_oromo": "Meeqa",
        "phonetic_tigrinya": "Kindi kindey",
        "phonetic_somali": "Waa meeqo",
    },
    {
        "id": 37,
        "amharic": "የት ነው? (Yet New?)",
        "english": "Where is it?",
        "phonetic": "Yet New",
        "how_to_sign": "Hold BOTH open hands palms up at chest height and shrug slightly outward.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.8, 0.0, 1.0],
        "oromo": "Eessa jira?",
        "tigrinya": "ኣበይ ኣሎ? (Abey alo?)",
        "somali": "Haggee bay tahay?",
        "phonetic_oromo": "Eessa jira",
        "phonetic_tigrinya": "Abey alo",
        "phonetic_somali": "Haggee",
    },
    {
        "id": 38,
        "amharic": "እንገናኛለን (Enigenagnalen)",
        "english": "See you later / Meet again",
        "phonetic": "Enigenagnalen",
        "how_to_sign": "Touch both index finger knuckles together horizontally at mid-chest level.",
        "features": [0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.2, 0.0, 0.0],
        "oromo": "Wal agarra",
        "tigrinya": "ክንራኸብ ኢና (Kinrakheb eena)",
        "somali": "Waan is arki doonaa",
        "phonetic_oromo": "Wal agarra",
        "phonetic_tigrinya": "Kinrakheb eena",
        "phonetic_somali": "Waan is arki doonaa",
    },
    {
        "id": 39,
        "amharic": "እናት / አባት (Enat / Abat)",
        "english": "Parents / Mother / Father",
        "phonetic": "Enat Abat",
        "how_to_sign": "Touch thumb of open 5-finger hand to chin (Mother) or temple (Father).",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.5, 0.0, 1.0],
        "oromo": "Haadha / Abbaa",
        "tigrinya": "ኣደ / ኣቦ (Ade / Abo)",
        "somali": "Hooyo / Aabbo",
        "phonetic_oromo": "Haadha Abbaa",
        "phonetic_tigrinya": "Ade Abo",
        "phonetic_somali": "Hooyo Aabbo",
    },
    {
        "id": 40,
        "amharic": "ቤት / ማረፊያ (Bet / Marefiya)",
        "english": "Home / House / Shelter",
        "phonetic": "Bet",
        "how_to_sign": "Touch fingertips of BOTH flat hands together forming a roof / tent shape at chest height.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.2, 0.0, 0.0],
        "oromo": "Mana / Jireenya",
        "tigrinya": "ገዛ / መንበሪ (Geza)",
        "somali": "Guri",
        "phonetic_oromo": "Mana",
        "phonetic_tigrinya": "Geza",
        "phonetic_somali": "Guri",
    },
    {
        "id": 41,
        "amharic": "መጽሐፍ / ማንበብ (Metsihaf)",
        "english": "Book or To Read",
        "phonetic": "Metsihaf",
        "how_to_sign": "Open BOTH hands together like opening the pages of a book at chest height.",
        "features": [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.3, 0.0, 1.0],
        "oromo": "Kitaaba / Dubbisuu",
        "tigrinya": "መጽሓፍ / ምንባብ (Metsihaf)",
        "somali": "Buug / Akhris",
        "phonetic_oromo": "Kitaaba",
        "phonetic_tigrinya": "Metsihaf",
        "phonetic_somali": "Buug",
    },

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



# Enrich SIGN_DATABASE items with Afaan Oromoo, Tigrinya, and Somali
for _item in SIGN_DATABASE:
    _trans = ETHIOPIAN_PHRASE_TRANSLATIONS.get(_item["id"], {})
    _item.update(_trans)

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
    {"fidel": "ጰ", "name": "P'e (ጳጳስ / Papas)", "orders": "ጰ ጱ ጲ ጳ ጴ ጵ ጶ", "fingers": [0.7, 0.8, 0.6, 0.0, 0.0],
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

enrich_days(AMHARIC_DAYS_DB)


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
            for alias in self._aliases(*(item.get(key, "") for key in (*FIELDS.values(), "phonetic"))):
                self._add_alias(alias, ("phrase", index))
        for index, item in enumerate(US_ENGLISH_PHRASES_DB):
            self._add_alias(item.get("phrase", ""), ("us_phrase", index))
            for alias in set(item.get("keywords", [])) | self._aliases(item.get("phrase", "")):
                self._add_alias(alias, ("us_phrase", index))
        for index, item in enumerate(AMHARIC_DAYS_DB):
            for alias in self._aliases(*(item.get(key, "") for key in FIELDS.values())):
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
            self.aliases.setdefault(normalized, target)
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
                "pronunciation": item.get("phonetic", item["amharic"]), "step_audio_lang": None,
                "extra": item}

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
                "pronunciation": item["amharic"].split("(")[-1].rstrip(")"), "step_audio_lang": None, "extra": item}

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
    def __init__(self, model_path="pretrained_ethiopian_signs_model.pkl"):
        self.model_path = model_path
        self.model = None
        self.accuracy = None
        self.confusion_mat = None
        self.load_or_build_pretrained_model()

    def load_or_build_pretrained_model(self):
        """Precompute an interpretable matcher; no synthetic training or pickle I/O."""
        self.prototypes = np.asarray([item["features"] for item in SIGN_DATABASE], dtype=np.float32)
        self.prototype_ids = [item["id"] for item in SIGN_DATABASE]
        # Motion and palm orientation were constant in the extractor: do not pretend
        # they distinguish otherwise identical prototypes.
        self.weights = np.asarray([1.2, 1.4, 1.4, 1.3, 1.2, 2.2, 3.0, 1.8, 0.0, 0.0], dtype=np.float32)
        self.candidates = []

    @staticmethod
    def extract_hand_features(hand_landmarks_list, image_w, image_h, zone_bounds=(0.42, 0.68)):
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

        # Joint angles are more stable for raised/tilted hands than binary
        # tip-to-wrist distance. Correct normalized coordinates for image aspect.
        physical_xy = pts[:, :2] * np.array([image_w, image_h], dtype=np.float32)
        scores, _ = ASLAlphabetRecognizer._finger_scores(physical_xy)
        fingers_open = scores.tolist()

        # 2. Vertical Zone (using hand center Y coordinate in frame [0.0 top .. 1.0 bottom])
        hand_center_y = float(np.mean(pts[:, 1]))
        if hand_center_y < zone_bounds[0]:
            zone = 0.0   # High zone (Forehead / Head / Temple)
        elif hand_center_y < zone_bounds[1]:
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
        """Vectorized handshape proposals, rejecting ambiguous/weak matches."""
        if feature_vec is None:
            self.candidates = []
            return None, 0.0
        feature_vec = np.asarray(feature_vec, dtype=np.float32)
        if feature_vec.shape != (10,) or not np.isfinite(feature_vec).all():
            self.candidates = []
            return None, 0.0
        distances = np.sum(np.abs(self.prototypes - feature_vec) * self.weights, axis=1) / self.weights.sum()
        order = np.argsort(distances, kind="stable")
        self.candidates = [(self.prototype_ids[i], float(distances[i])) for i in order[:3]]
        best, runner = order[:2]
        similarity = max(0.0, 1.0 - float(distances[best]) * 1.45)
        if similarity < 0.72 or distances[runner] - distances[best] < 0.035:
            return None, similarity
        return self.prototype_ids[best], similarity


# =========================================================================================
# 2b. PRE-TRAINED ENGLISH PHRASE AI ENGINE  (60-phrase 10-D Random Forest model)
# =========================================================================================
# =========================================================================================
# 3. DUAL AUDIO ENGINE: TEXT-TO-SPEECH (SPEAKER) & SPEECH-TO-TEXT (MICROPHONE)
# =========================================================================================
VOICE_PERSONAS = {
    "Female": {
        "name": "Female",
        "label": "👩 Female (ሴት)",
        "edge_am": "am-ET-MekdesNeural",
        "edge_en": "en-KE-AsiliaNeural",  # Authentic East African / Ethiopian accent in English
        "edge_so": "so-SO-UbaxNeural",
        "pitch_str": "+0Hz",
        "rate_str": "+0%",
        "sapi_voice": "zira",
        "rate": 0,
        "pitch": 0,
        "gtts_slow": False,
        "description": "Natural Ethiopian & African female persona with clear melodious diction"
    },
    "Male": {
        "name": "Male",
        "label": "👨 Male (ወንድ)",
        "edge_am": "am-ET-AmehaNeural",
        "edge_en": "en-KE-ChilembaNeural", # Authentic East African / Ethiopian accent in English
        "edge_so": "so-SO-MuuseNeural",
        "pitch_str": "+0Hz",
        "rate_str": "+0%",
        "sapi_voice": "david",
        "rate": -1,
        "pitch": -2,
        "gtts_slow": False,
        "description": "Warm, confident Ethiopian & African male persona with steady natural cadence"
    },
    "Young": {
        "name": "Young",
        "label": "🧒 Youth (ወጣት)",
        "edge_am": "am-ET-MekdesNeural",
        "edge_en": "en-KE-AsiliaNeural",
        "edge_so": "so-SO-UbaxNeural",
        "pitch_str": "+26Hz",
        "rate_str": "+10%",
        "sapi_voice": "zira",
        "rate": 2,
        "pitch": 7,
        "gtts_slow": False,
        "description": "Energetic, bright youth/student persona with cheerful rhythm and clear accent"
    },
    "Elder": {
        "name": "Elder",
        "label": "🧓 Elder (አዛውንት)",
        "edge_am": "am-ET-AmehaNeural",
        "edge_en": "en-KE-ChilembaNeural",
        "edge_so": "so-SO-MuuseNeural",
        "pitch_str": "-16Hz",
        "rate_str": "-12%",
        "sapi_voice": "david",
        "rate": -2,
        "pitch": -5,
        "gtts_slow": True,
        "description": "Resonant, deliberate, wise elder persona with respectful pacing"
    }
}

# Alias UI labels and lowercase variants directly in VOICE_PERSONAS
VOICE_PERSONAS["👩 Female (ሴት)"] = VOICE_PERSONAS["Female"]
VOICE_PERSONAS["👨 Male (ወንድ)"] = VOICE_PERSONAS["Male"]
VOICE_PERSONAS["🧒 Youth (ወጣት)"] = VOICE_PERSONAS["Young"]
VOICE_PERSONAS["🧓 Elder (አዛውንት)"] = VOICE_PERSONAS["Elder"]


def resolve_persona(choice):
    """
    Robustly resolves persona from any source: canonical key ('Female', 'Male', 'Young', 'Elder'),
    UI label string ('👩 Female (ሴት)', etc.), or localized keywords.
    """
    if not choice:
        return "Female"
    if choice in ("Female", "Male", "Young", "Elder"):
        return choice
    if choice in VOICE_PERSONAS and "name" in VOICE_PERSONAS[choice]:
        return VOICE_PERSONAS[choice]["name"]
    choice_str = str(choice).lower().strip()
    if "male" in choice_str and "fe" not in choice_str:
        return "Male"
    if "young" in choice_str or "youth" in choice_str or "ወጣት" in choice_str or "ህፃን" in choice_str:
        return "Young"
    if "elder" in choice_str or "old" in choice_str or "senior" in choice_str or "አዛውንት" in choice_str:
        return "Elder"
    return "Female"


def naturalize_ethiopian_phonetics(text, mode="Amharic"):
    """
    Transforms romanized Ethiopian vocabulary into authentic syllable-timed
    phonetic strings tailored for text-to-speech synthesizers.
    Prevents robotic or distorted English mispronunciations of Ge'ez / Cushitic words.
    """
    if not text:
        return ""

    replacements = [
        # Common Ethiopian Phrases & Greetings
        (r'\bSelam\b', 'Seh-lahm'),
        (r'\bDehna\b', 'Deh-nah'),
        (r'\bDehna neh\b', 'Deh-nah neh'),
        (r'\bDehna nesh\b', 'Deh-nah nesh'),
        (r'\bDehna not\b', 'Deh-nah noht'),
        (r'\bDehna hun\b', 'Deh-nah hoon'),
        (r'\bDehna hugni\b', 'Deh-nah hoog-nee'),
        (r'\bAmesegenalehu\b', 'Ah-meh-seh-geh-nah-leh-hoo'),
        (r'\bMinim aydel\b', 'Mee-neem eye-dehl'),
        (r'\bEndemin aderk\b', 'En-deh-meen ah-dehrk'),
        (r'\bEndemin adersh\b', 'En-deh-meen ah-dehrsh'),
        (r'\bEndemin walu\b', 'En-deh-meen wah-loo'),
        (r'\bEndemin amesheh\b', 'En-deh-meen ah-meh-sheh'),
        (r'\bEndemin neh\b', 'En-deh-meen neh'),
        (r'\bTena yistillign\b', 'Teh-nah yees-tee-leen'),
        (r'\bIrdata\b', 'Eer-dah-tah'),
        (r'\bMetsihaf\b', 'Meht-see-hahf'),
        (r'\bBeteseb\b', 'Beh-teh-sehb'),
        (r'\bHakim\b', 'Hah-keem'),
        (r'\bBuna\b', 'Boo-nah'),
        (r'\bWoha\b|\bWuha\b', 'Woh-hah'),
        (r'\bEnqilf\b', 'En-keelf'),
        (r'\bEgziabher\b', 'Eg-zee-ah-b-hehr'),
        (r'\bSimih man new\b', 'See-meeh mahn neh-w'),
        (r'\bIshi\b|\bEshi\b', 'Eh-shee'),
        (r'\bAbet\b', 'Ah-beht'),
        (r'\bAwo\b', 'Ah-woh'),
        (r'\bAydelem\b', 'Eye-deh-lehm'),
        (r'\bAlgebbagnim\b', 'Ahl-gehb-bah-nyeem'),
        (r'\bYiqirta\b', 'Yee-keer-tah'),
        (r'\bChigir yellem\b', 'Chee-geer yehl-lehm'),
        (r'\bBatam\b', 'Bah-tahm'),
        (r'\bTiru\b', 'Tee-roo'),
        (r'\bKonjo\b', 'Kohn-joh'),
        (r'\bMaraki\b', 'Mah-rah-kee'),
        (r'\bNege\b', 'Neh-geh'),
        (r'\bZare\b', 'Zah-reh'),
        (r'\bSint new\b', 'Seent neh-w'),
        (r'\bEnigenagnalen\b', 'Eh-nee-geh-nah-nyah-lehn'),
        (r'\bDingetenya adega\b', 'Deen-geh-tehn-yah ah-deh-gah'),
        (r'\bMastaweqia\b', 'Mahs-tah-weh-kee-ah'),
        (r'\bTimhirt\b', 'Teem-heer-t'),
        (r'\bAstemari\b', 'Ahs-teh-mah-ree'),
        (r'\bTemari\b', 'Teh-mah-ree'),
        (r'\bManbeb\b', 'Mahn-behb'),
        (r'\bMesaf\b', 'Meh-tsahf'),
        (r'\bMekerat\b', 'Meh-keh-raht'),

        # Oromo Vocabulary
        (r'\bNagaa\b', 'Nah-gah'),
        (r'\bAkkam\b', 'Ahk-kahm'),
        (r'\bFayyaa\b', 'Fie-yah'),
        (r'\bGalatoomaa\b', 'Gah-lah-toh-mah'),
        (r'\bKitaaba\b', 'Kee-tah-bah'),
        (r'\bDubbisuu\b', 'Doob-bee-soo'),

        # Tigrinya Vocabulary
        (r'\bKemey alekha\b', 'Keh-mey ah-leh-khah'),
        (r'\bDehan do\b', 'Deh-hahn doh'),
        (r'\bYeqenyeley\b', 'Yeh-kehn-yeh-ley'),

        # Somali Vocabulary
        (r'\bNabad\b', 'Nah-bahd'),
        (r'\bSidee tahay\b', 'See-deh tah-hye'),
        (r'\bMahadsanid\b', 'Mah-hahd-sah-need'),
        (r'\bBuug\b', 'Boog'),
        (r'\bAkhris\b', 'Ahk-hrees'),

        # Days of the Week
        (r'\bSegno\b', 'Sehg-nyoh'),
        (r'\bMaksegno\b', 'Mahk-sehg-nyoh'),
        (r'\bErob\b', 'Eh-rohb'),
        (r'\bHamus\b', 'Hah-moos'),
        (r'\bArb\b', 'Ahr-b'),
        (r'\bKidame\b', 'Kee-dah-meh'),
        (r'\bEhud\b', 'Eh-hood'),

        # Numbers
        (r'\bAnd\b', 'Ahnd'),
        (r'\bHulat\b|\bHulät\b', 'Hoo-leht'),
        (r'\bSost\b', 'Sohst'),
        (r'\bArat\b', 'Ah-raht'),
        (r'\bAmist\b', 'Ah-meest'),
        (r'\bSidist\b', 'See-deest'),
        (r'\bSebat\b', 'Seh-baht'),
        (r'\bSimint\b', 'See-meent'),
        (r'\bZetegn\b', 'Zeh-teh-ny'),
        (r'\bAsir\b', 'Ah-seer'),
    ]

    result = text
    for pat, repl in replacements:
        result = re.sub(pat, repl, result, flags=re.IGNORECASE)

    # General smoothing for unmapped Ethiopian words
    if mode != "English":
        result = re.sub(r'gn([aeiou])', r'ny\1', result, flags=re.IGNORECASE)
        result = re.sub(r'\bgn', 'ny', result, flags=re.IGNORECASE)
        result = re.sub(r'q([aeiou])', r'k\1', result, flags=re.IGNORECASE)
        result = re.sub(r'zh([aeiou])', r'zh\1', result, flags=re.IGNORECASE)
        result = re.sub(r'ts([aeiou])', r'ts\1', result, flags=re.IGNORECASE)

    return result


class AudioBridgeEngine:
    def __init__(self):
        self.tts_queue = queue.Queue(maxsize=1)
        self._last_enqueued = None
        self._last_enqueued_at = 0.0
        self.voice_persona = "Female"
        self.closed = False
        self.online_enabled = True
        self.status = "Speech ready · cached / online / local fallback"
        self.enqueue_lock = threading.Lock()
        self.audio_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tts_cache")
        os.makedirs(self.audio_cache_dir, exist_ok=True)
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self.tts_thread.start()

    def set_persona(self, persona_choice):
        """Set voice speaker persona (Female, Male, Young, Elder)."""
        clean = resolve_persona(persona_choice)
        self.voice_persona = clean
        label = VOICE_PERSONAS.get(clean, {}).get("label", clean)
        print(f"[AUDIO ENGINE] Speaker Persona updated to: {clean} ({label})")

    def get_persona(self):
        return self.voice_persona

    def _play_audio_file(self, filepath):
        """Plays an audio file cleanly without blocking GUI or camera loop."""
        if not os.path.exists(filepath) or os.path.getsize(filepath) < 500:
            return False
        if sys.platform == "win32":
            try:
                import ctypes
                winmm = ctypes.windll.winmm
                alias = f"esb_audio_{int(time.time() * 1000) % 100000}"
                abs_path = os.path.abspath(filepath)
                winmm.mciSendStringW(f'close {alias}', None, 0, None)
                open_code = winmm.mciSendStringW(f'open "{abs_path}" type mpegvideo alias {alias}', None, 0, None)
                if open_code == 0:
                    winmm.mciSendStringW(f'play {alias} wait', None, 0, None)
                    winmm.mciSendStringW(f'close {alias}', None, 0, None)
                    return True
            except Exception as e:
                print(f"[MCI Playback Error] {e}")
        else:
            for player in (["mpg123"], ["ffplay", "-nodisp", "-autoexit"], ["aplay"]):
                try:
                    if not shutil.which(player[0]):
                        continue
                    subprocess.run(player + [filepath], check=True, timeout=60,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return True
                except Exception:
                    continue
        return False

    def speak(self, amharic_text, english_text, phonetic_text, mode="Amharic", extra=None, persona=None):
        """Speak selected Ethiopian language (Amharic, Afaan Oromoo, Tigrinya, Somali) or English."""
        if self.closed:
            return
        used_persona = resolve_persona(persona or self.voice_persona)
        identity = (amharic_text, english_text, mode, str(extra), used_persona)
        now = time.monotonic()
        if identity == self._last_enqueued and now - self._last_enqueued_at < 0.8:
            return
        self._last_enqueued = identity
        self._last_enqueued_at = now
        with self.enqueue_lock:
            while True:
                try:
                    self.tts_queue.get_nowait()
                    self.tts_queue.task_done()
                except queue.Empty:
                    break
            self.tts_queue.put_nowait((amharic_text, english_text, phonetic_text, mode, extra, used_persona))

    def close(self):
        self.closed = True
        with self.enqueue_lock:
            try:
                self.tts_queue.get_nowait()
                self.tts_queue.task_done()
            except queue.Empty:
                pass
            self.tts_queue.put_nowait(None)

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
                self.tts_queue.task_done()
                break
            amh, eng, phon, mode, extra, persona = item
            extra = extra or {}
            clean_persona = resolve_persona(persona)
            cfg = VOICE_PERSONAS.get(clean_persona, VOICE_PERSONAS["Female"])
            try:
                spoken = False
                self.status = "Preparing speech…"

                # 1. Determine spoken text and voice mapping for neural synthesis
                if mode == "Afaan Oromoo":
                    speech_text = extra.get("oromo", phon)
                    target_voice = cfg.get("edge_en", "en-KE-AsiliaNeural") # East African native voice for Oromo
                    fallback_text = extra.get("phonetic_oromo", extra.get("oromo", phon))
                elif mode == "Tigrinya":
                    speech_text = extra.get("tigrinya", amh)
                    target_voice = cfg.get("edge_am", "am-ET-MekdesNeural") # Native Ge'ez voice
                    fallback_text = extra.get("phonetic_tigrinya", phon)
                elif mode == "Somali":
                    speech_text = extra.get("somali", eng)
                    target_voice = cfg.get("edge_so", "so-SO-UbaxNeural")
                    fallback_text = extra.get("phonetic_somali", extra.get("somali", eng))
                elif mode == "English":
                    speech_text = eng
                    target_voice = cfg.get("edge_en", "en-KE-AsiliaNeural") # Authentic East African / Ethiopian English accent
                    fallback_text = eng
                elif mode == "Bilingual":
                    speech_text = f"{amh.split('(')[0].strip()}. {eng}"
                    target_voice = cfg.get("edge_am", "am-ET-MekdesNeural")
                    fallback_text = f"{phon}. {eng}"
                else:  # Amharic (default)
                    speech_text = amh.split("(")[0].strip()
                    target_voice = cfg.get("edge_am", "am-ET-MekdesNeural")
                    fallback_text = phon

                if not speech_text.strip():
                    self.status = f"No {mode} text available"
                    continue

                rate_str = cfg.get("rate_str", "+0%")
                pitch_str = cfg.get("pitch_str", "+0Hz")

                # 2. Local Neural Audio Cache check
                text_hash = hashlib.md5(speech_text.encode("utf-8")).hexdigest()[:12]
                cache_key = f"{clean_persona}_{mode}_{target_voice}_{pitch_str}_{rate_str}_{text_hash}.mp3"
                cache_path = os.path.join(self.audio_cache_dir, cache_key)

                if os.path.exists(cache_path) and os.path.getsize(cache_path) > 1000:
                    print(f"[AUDIO CACHE] Playing instant neural speech: {clean_persona} | {mode} | {speech_text}")
                    spoken = self._play_audio_file(cache_path)
                    if spoken:
                        self.status = f"Speech: cached {mode}"

                # 3. Edge-TTS State-of-the-Art Neural Synthesis (Online / Auto-Cached)
                if not spoken and EDGE_TTS_AVAILABLE and self.online_enabled and not self.closed:
                    try:
                        import asyncio
                        async def _synth():
                            comm = edge_tts.Communicate(speech_text, target_voice, pitch=pitch_str, rate=rate_str)
                            await asyncio.wait_for(comm.save(cache_path), timeout=8)
                        asyncio.run(_synth())
                        if os.path.exists(cache_path) and os.path.getsize(cache_path) > 1000:
                            print(f"[EDGE-TTS NEURAL] Synthesized & cached {clean_persona} ({target_voice}): {speech_text}")
                            spoken = self._play_audio_file(cache_path)
                            if spoken:
                                self.status = f"Speech: {mode}" + (" · approximate voice" if mode in ("Afaan Oromoo", "Tigrinya") else " · neural voice")
                    except Exception as ex_edge:
                        print(f"[EDGE-TTS NOTE] {ex_edge}")

                # 4. Google gTTS Fallback
                if not spoken and GTTS_AVAILABLE and self.online_enabled and not self.closed:
                    try:
                        g_lang = {"Amharic": "am", "Afaan Oromoo": "om", "Tigrinya": "ti", "Somali": "so", "English": "en", "Bilingual": "am"}[mode]
                        tts_obj = gTTS(text=speech_text, lang=g_lang, slow=cfg.get("gtts_slow", False), timeout=(3, 5))
                        tts_obj.save(cache_path)
                        if os.path.exists(cache_path) and os.path.getsize(cache_path) > 1000:
                            print(f"[GTTS CACHE] Synthesized via gTTS: {speech_text}")
                            spoken = self._play_audio_file(cache_path)
                            if spoken:
                                self.status = f"Speech: {mode} · online fallback"
                    except Exception as ex_gtts:
                        print(f"[GTTS NOTE] {ex_gtts}")

                # 5. Offline SAPI / pyttsx3 fallback with enhanced Ethiopian phonetics
                if not spoken and not self.closed:
                    ethio_phonetic = naturalize_ethiopian_phonetics(fallback_text, mode=mode)
                    if sys.platform == "win32":
                        try:
                            import win32com.client
                            sp = win32com.client.Dispatch("SAPI.SpVoice")
                            voices = sp.GetVoices()
                            target_voice_key = str(cfg.get("sapi_voice", "zira")).lower()
                            selected_voice = None
                            for i in range(voices.Count):
                                v = voices.Item(i)
                                if target_voice_key in v.GetDescription().lower():
                                    selected_voice = v
                                    break
                            if selected_voice is not None:
                                sp.Voice = selected_voice
                            elif voices.Count > 0:
                                sp.Voice = voices.Item(0)

                            rate_val = int(cfg.get("rate", 0))
                            pitch_val = int(cfg.get("pitch", 0))
                            sp.Rate = rate_val
                            sp.Volume = 100

                            spoken_content = speech_text if mode == "English" else ethio_phonetic
                            clean_xml = spoken_content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                            xml_phrase = f'<pitch absmiddle="{pitch_val}">{clean_xml}</pitch>'
                            print(f"[SAPI FALLBACK] Persona: {clean_persona} | Voice: {sp.Voice.GetDescription()}")
                            try:
                                sp.Speak(xml_phrase, 8)
                                spoken = True
                            except Exception:
                                sp.Speak(spoken_content, 0)
                                spoken = True
                        except Exception as ex_sapi:
                            print(f"[TTS SAPI] {ex_sapi}")

                    if not spoken and PYTTSX3_AVAILABLE:
                        try:
                            engine = pyttsx3.init()
                            engine.setProperty("rate", 150 + int(cfg.get("rate", 0)) * 15)
                            voices = engine.getProperty("voices")
                            target_key = str(cfg.get("sapi_voice", "zira")).lower()
                            for v in voices:
                                if target_key in v.name.lower() or target_key in str(getattr(v, 'id', '')).lower():
                                    engine.setProperty("voice", v.id)
                                    break
                            engine.say(speech_text if mode == "English" else ethio_phonetic)
                            engine.runAndWait()
                            spoken = True
                        except Exception as ex_pyttsx:
                            print(f"[TTS pyttsx3] {ex_pyttsx}")
                    self.status = (f"Speech: local voice · {mode}" + (" pronunciation approximate" if mode != "English" else "")
                                   if spoken else "Speech unavailable · text output remains active")

            except Exception as e:
                self.status = f"Speech unavailable: {str(e)[:80]}"
                print(f"[TTS INFO] Audio output notification: {e}")
            finally:
                self.tts_queue.task_done()


def capture_speech_audio(timeout_seconds=5, phrase_limit_seconds=7, sample_rate=16000):
    """Bounded voice capture, with native device-rate fallback and no silent upload."""
    if not SR_AVAILABLE:
        raise RuntimeError("SpeechRecognition is unavailable; install requirements-audio.txt.")
    primary_error = None
    try:
        import sounddevice as sd
        try:
            sd.check_input_settings(samplerate=sample_rate, channels=1, dtype="int16")
        except Exception:
            sample_rate = int(sd.query_devices(kind="input")["default_samplerate"])
        chunk_size = max(1, int(sample_rate / 10))
        chunks = []
        pre_roll = deque(maxlen=3)
        started_at = None
        silence = 0
        with sd.InputStream(samplerate=sample_rate, channels=1, dtype="int16") as stream:
            for index in range(int((timeout_seconds + phrase_limit_seconds) * 10)):
                data, overflowed = stream.read(chunk_size)
                if overflowed:
                    raise RuntimeError("Microphone buffer overflow; close other recording apps and retry.")
                pre_roll.append(data.copy())
                rms = float(np.sqrt(np.mean(data.astype(np.float32) ** 2)))
                if started_at is None:
                    if rms > 280:
                        started_at = index
                        chunks.extend(pre_roll)
                    elif index >= timeout_seconds * 10 - 1:
                        raise sr.WaitTimeoutError("No speech detected before the microphone timeout.")
                else:
                    chunks.append(data.copy())
                    silence = 0 if rms > 280 else silence + 1
                    if silence >= 12 or index - started_at >= phrase_limit_seconds * 10:
                        break
        if chunks:
            return sr.AudioData(np.concatenate(chunks).tobytes(), sample_rate, 2)
        raise sr.WaitTimeoutError("No speech detected.")
    except sr.WaitTimeoutError:
        raise
    except Exception as exc:
        primary_error = exc
    try:
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.3)
            return recognizer.listen(source, timeout=timeout_seconds, phrase_time_limit=phrase_limit_seconds)
    except Exception as exc:
        raise RuntimeError(f"Microphone unavailable: {primary_error}; fallback: {exc}") from exc


# =========================================================================================
# 4. MAIN UBUNTU DESKTOP GUI APPLICATION (TKINTER + OPENCV + MEDIAPIPE)
# =========================================================================================
class EthioSignBridgeApp:
    CLERC_TO_US_PHRASE = {12: 3, 13: 0, 14: 1, 17: 4, 20: 10}
    CLERC_PHRASE_SEGMENTS = {12: 3, 13: 2, 14: 2, 17: 2, 20: 3}

    MODE_MAP = {
        "✨ Amharic Phrases": "Amharic Phrases",
        "🔤 ASL Alphabet": "ASL Alphabet",
        "📜 Amharic Fidel": "Amharic Fidel",
        "📅 Amharic Days": "Amharic Days",
        "🔢 Amharic Numbers": "Amharic Numbers",
    }
    REVERSE_MODE_MAP = {v: k for k, v in MODE_MAP.items()}

    def __init__(self, root):
        self.root = root
        self.closing = False
        self.ui_events = queue.Queue()
        self.transcript = Transcript()
        self.committer = StableCommitter()
        self.current_text_token = None
        self.zone_calibration = ZoneCalibration(os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_calibration.json"))
        self.calibration_window = None
        self.live_phrase_matcher = None
        self.personal_candidate = None
        self.personal_count = 0
        self.personal_committed = None
        self.model_status_var = tk.StringVar(value="Handshape preview")
        self.transcript_window = None
        self.transcript_auto_var = tk.BooleanVar(value=True)
        self.text_output_var = tk.StringVar(value="Sign to text · waiting for a stable sign")
        self.root.title("ETHIO-SIGN BRIDGE | AI Two-Way Sign Language & Speech Communication System [Cyber-Tech Edition]")
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        window_w = min(1500, max(1000, screen_w - 32))
        window_h = min(940, max(640, screen_h - 72))
        self.root.geometry(f"{window_w}x{window_h}")
        self.root.minsize(min(980, screen_w - 24), min(620, screen_h - 48))

        if CTK_AVAILABLE and isinstance(self.root, ctk.CTk):
            self.root.configure(fg_color="#0B0F19")
        else:
            self.root.configure(bg="#0B0F19")

        # Initialize AI & Audio Engines
        self.ai_engine = SignLanguageAIEngine()
        self.audio_engine = AudioBridgeEngine()

        # State Variables
        self.camera_running = False
        self.cap = None
        self.prediction_history = deque(maxlen=12)
        self.last_spoken_id = None
        self.current_asl_letter = None
        self.no_hand_since = None
        self.auto_speak_var = tk.BooleanVar(value=True)
        self.voice_lang_var = tk.StringVar(value="Amharic (am-ET)")
        self.output_lang_var = tk.StringVar(value="Amharic")
        self.output_lang_var.trace_add("write", lambda *_: self.refresh_transcript())
        self.voice_persona_var = tk.StringVar(value="👩 Female (ሴት)")
        self.recognition_mode_var = tk.StringVar(value="Amharic Phrases")
        self.asl_prediction_history = deque(maxlen=3)
        self.current_us_phrase_idx = None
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
        self.avatar_after_id = None
        self.guide_title_var = tk.StringVar(value="42 ETHIOPIAN PHRASES MATRIX  ·  Select row to hear authentic audio")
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
        self.latest_hand_landmarks = None
        self.latest_feature_vec = None
        self.tutor_window = None
        self.motion_lab_window = None
        self.sign_database = SIGN_DATABASE
        self.asl_database = ASL_ALPHABET_DB
        self.fidel_database = AMHARIC_FIDEL_DB
        self.days_database = AMHARIC_DAYS_DB
        self.numbers_database = AMHARIC_NUMBERS_DB

        # Live Search & Trace variables
        self.search_query_var = tk.StringVar(value="")
        self.confidence_var = tk.StringVar(value="Confidence: --% | Zone: --")
        self.confidence_var.trace_add("write", self._on_confidence_var_changed)

        # Style Treeview with Cyber-Tech Dark aesthetic
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", background="#0D1526", foreground="#F1F5F9",
                        fieldbackground="#0D1526", rowheight=32, borderwidth=0,
                        font=("Segoe UI", 10))
        style.configure("Treeview.Heading", background="#1E293B", foreground="#38BDF8",
                        relief="flat", font=("Segoe UI", 10, "bold"))
        style.map("Treeview", background=[("selected", "#0284C7")],
                  foreground=[("selected", "#FFFFFF")])
        style.configure("TCombobox", fieldbackground="#0D1526", background="#1E293B",
                        foreground="#F8FAFC", arrowcolor="#38BDF8")

        # The worker owns camera capture and inference; Tk only paints results.
        self.mp_hands = MediaPipeHandsAdapter
        self.mp_draw = MediaPipeDrawingAdapter()
        self.hands_detector = None  # Kept for backwards-compatible test fixtures.
        self.vision_pipeline = None
        self.camera_after_id = None
        self.last_packet_at = 0.0
        self.camera_index_var = tk.StringVar(value="0")
        self.camera_status_var = tk.StringVar(value="Camera starting")
        self.audio_status_var = tk.StringVar(value="Speech ready")
        self.online_voice_var = tk.BooleanVar(value=True)
        self.online_voice_var.trace_add("write", lambda *_: setattr(self.audio_engine, "online_enabled", self.online_voice_var.get()))

        self._build_ui()
        self.ui_after_id = self.root.after(100, self._poll_ui_events)
        self.start_camera()

    def post_ui(self, callback, *args):
        if not self.closing:
            self.ui_events.put((callback, args))

    def _poll_ui_events(self):
        if self.closing:
            return
        for _ in range(30):
            try:
                callback, args = self.ui_events.get_nowait()
            except queue.Empty:
                break
            callback(*args)
        self.audio_status_var.set(getattr(self.audio_engine, "status", "Speech ready"))
        self.ui_after_id = self.root.after(100, self._poll_ui_events)

    def open_transcript(self):
        from transcript_ui import TranscriptWindow
        if self.transcript_window and not self.transcript_window.closed:
            self.transcript_window.window.lift()
        else:
            self.transcript_window = TranscriptWindow(self)

    def open_calibration(self):
        if self.calibration_window and self.calibration_window.window.winfo_exists():
            self.calibration_window.window.lift()
        else:
            self.calibration_window = CalibrationWindow(self)

    def activate_motion_study(self, study):
        from phrase_runtime import LivePhraseMatcher
        matcher = LivePhraseMatcher(study)
        if self.live_phrase_matcher:
            self.live_phrase_matcher.close()
        self.live_phrase_matcher = matcher
        self.model_status_var.set(f"Personal motion · {len(matcher.labels)} labels")
        self.recognition_mode_var.set("Amharic Phrases")
        self.on_recognition_mode_changed()

    def use_handshape_preview(self):
        if self.live_phrase_matcher:
            self.live_phrase_matcher.close()
        self.live_phrase_matcher = None
        self.model_status_var.set("Handshape preview")
        self.on_recognition_mode_changed()

    def _process_personal_phrase(self):
        result = self.live_phrase_matcher.poll()
        if result is None:
            if not self.personal_candidate:
                self.confidence_var.set("Personal motion · perform a complete gesture over about 2 seconds")
            return
        label = result["prediction"]
        if label == "[uncertain]":
            self.personal_candidate, self.personal_count = None, 0
            self.confidence_var.set("Personal motion uncertain · " + result["reason"])
            return
        self.personal_count = self.personal_count + 1 if label == self.personal_candidate else 1
        self.personal_candidate = label
        self.confidence_var.set(f"Personal motion: {label} · distance {result['distance']:.3f} · {result['latency_ms']:.0f} ms")
        if self.personal_count < 2:
            return
        token = motion_token(label, SIGN_DATABASE, self.live_phrase_matcher.translations.get(label))
        is_new = self.personal_committed != label
        self.accept_text(token, automatic=False, immediate=is_new)
        self.detected_amharic_var.set(token.text("Amharic"))
        self.detected_english_var.set(token.text("English") + " · personal motion model")
        self.detected_multilingual_var.set(" · ".join(token.text(lang) for lang in ("Afaan Oromoo", "Tigrinya", "Somali")))
        if is_new:
            self.personal_committed = label
            if self.auto_speak_var.get():
                self.speak_text_token(token)

    def refresh_transcript(self):
        if self.current_text_token:
            self.text_output_var.set(self.current_text_token.text(self.output_lang_var.get()))
        if self.transcript_window and not self.transcript_window.closed:
            self.transcript_window.refresh()

    def accept_text(self, token, automatic=True, immediate=False):
        if automatic:
            self._frame_token_seen = True
        changed = self.current_text_token is None or self.current_text_token.key != token.key or self.current_text_token.source != token.source
        self.current_text_token = token
        commit = immediate or (automatic and self.committer.observe(token.key))
        if commit and self.transcript_auto_var.get():
            try:
                self.transcript.append(token)
            except ValueError as exc:
                self.confidence_var.set(str(exc))
        if changed or commit:
            self.refresh_transcript()
        return commit

    def append_current_text(self):
        if self.current_text_token:
            try:
                self.transcript.append(self.current_text_token)
                self.refresh_transcript()
            except ValueError as exc:
                self.confidence_var.set(str(exc))

    def accept_motion_text(self, label, translations=None):
        self.accept_text(motion_token(label, SIGN_DATABASE, translations), immediate=True)

    def speak_text_token(self, token):
        mode = self.output_lang_var.get()
        if mode in LANGUAGES and not token.texts.get(mode):
            self.audio_status_var.set(f"No {mode} translation supplied for this gesture.")
            return
        payload = speech_payload(token)
        self.audio_engine.speak(payload["amharic"], payload["english"], payload["amharic"], mode,
                                extra=payload, persona=self.voice_persona_var.get())

    def _on_confidence_var_changed(self, *args):
        """Update confidence progress bar dynamically based on confidence_var text."""
        if not hasattr(self, "confidence_bar"):
            return
        val_str = self.confidence_var.get()
        m = re.search(r'(\d+(?:\.\d+)?)%', val_str)
        if m:
            try:
                score = float(m.group(1)) / 100.0
                clamped = min(1.0, max(0.0, score))
                self.confidence_bar.set(clamped)
                if score >= 0.70:
                    self.confidence_bar.configure(progress_color="#10B981") # Cyber Emerald
                elif score >= 0.45:
                    self.confidence_bar.configure(progress_color="#F59E0B") # Cyber Amber
                else:
                    self.confidence_bar.configure(progress_color="#0284C7") # Cyber Cyan
            except Exception:
                pass
        elif "No hand" in val_str or "--" in val_str:
            self.confidence_bar.set(0.0)
            self.confidence_bar.configure(progress_color="#334155")

    def _on_segment_changed(self, selected_label):
        """Handle 1-click segmented mode bar change."""
        actual_mode = self.MODE_MAP.get(selected_label, selected_label)
        self.recognition_mode_var.set(actual_mode)
        self.on_recognition_mode_changed()

    def _build_ui(self):
        """Construct state-of-the-art Cyber-Tech Dark UI with CustomTkinter."""
        # ---------------- TOP CYBER HEADER ----------------
        top_bar = ctk.CTkFrame(self.root, fg_color="#111827", corner_radius=12, border_width=1, border_color="#1E293B", height=66)
        top_bar.pack(fill=tk.X, padx=12, pady=(10, 6))

        # Brand / Logo
        brand_frame = ctk.CTkFrame(top_bar, fg_color="transparent")
        brand_frame.pack(side=tk.LEFT, padx=16, pady=10)

        title_lbl = ctk.CTkLabel(
            brand_frame,
            text="✦ ETHIO-SIGN BRIDGE ✦",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color="#38BDF8"
        )
        title_lbl.pack(anchor="w")

        sub_lbl = ctk.CTkLabel(
            brand_frame,
            text="SIGN · TEXT · SPEECH · LEARNING",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            text_color="#94A3B8"
        )
        sub_lbl.pack(anchor="w")

        # Top Right Controls & Status Pills
        top_right = ctk.CTkFrame(top_bar, fg_color="transparent")
        top_right.pack(side=tk.RIGHT, padx=14, pady=10)

        # Visual Sign Tutor & Library Modal Launcher Button
        self.tutor_btn = ctk.CTkButton(
            top_right,
            text="🎓 Sign Library",
            command=self.open_sign_tutor_library,
            fg_color="#10B981",
            hover_color="#059669",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            height=34,
            corner_radius=8
        )
        self.tutor_btn.pack(side=tk.RIGHT, padx=(8, 0))

        # Avatar Modal Launcher Button
        avatar_btn = ctk.CTkButton(
            top_right,
            text="Gesture Animator",
            command=self.open_gesture_avatar,
            fg_color="#6366F1",
            hover_color="#4F46E5",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            height=34,
            corner_radius=8
        )
        avatar_btn.pack(side=tk.RIGHT, padx=(8, 0))

        # Auto-Speak Switch
        auto_speak_sw = ctk.CTkSwitch(
            top_right,
            text="Auto speech",
            variable=self.auto_speak_var,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            text_color="#F8FAFC",
            progress_color="#00E5FF",
            button_color="#FFFFFF"
        )
        auto_speak_sw.pack(side=tk.RIGHT, padx=12)

        # Status Badges
        badge_ai = ctk.CTkLabel(
            top_right,
            text="● LOCAL VISION",
            font=ctk.CTkFont(family="Consolas", size=10, weight="bold"),
            text_color="#10B981",
            fg_color="#064E3B",
            corner_radius=6,
            padx=8,
            pady=3
        )
        # Actual camera/audio state is shown in the runtime status row below.

        badge_audio = ctk.CTkLabel(
            top_right,
            text="● SPEECH TOOLS",
            font=ctk.CTkFont(family="Consolas", size=10, weight="bold"),
            text_color="#38BDF8",
            fg_color="#0C4A6E",
            corner_radius=6,
            padx=8,
            pady=3
        )

        # ---------------- PROMINENT SEGMENTED MODE NAVIGATION ----------------
        mode_container = ctk.CTkFrame(self.root, fg_color="transparent")
        mode_container.pack(fill=tk.X, padx=12, pady=(0, 6))

        self.transcript_btn = ctk.CTkButton(mode_container, text="Sign → Text", command=self.open_transcript,
                                           width=115, height=36, fg_color="#13674D")
        self.transcript_btn.pack(side=tk.RIGHT, padx=(8, 0))

        self.motion_lab_btn = ctk.CTkButton(
            mode_container, text="Motion Lab", command=self.open_motion_lab,
            width=120, height=36, fg_color="#087E96", hover_color="#0E7490",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"))
        self.motion_lab_btn.pack(side=tk.RIGHT, padx=(8, 0))

        self.mode_segmented = ctk.CTkSegmentedButton(
            mode_container,
            values=["✨ Amharic Phrases", "🔤 ASL Alphabet", "📜 Amharic Fidel", "📅 Amharic Days", "🔢 Amharic Numbers"],
            command=self._on_segment_changed,
            selected_color="#0284C7",
            selected_hover_color="#0369A1",
            unselected_color="#111827",
            unselected_hover_color="#1E293B",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            height=36,
            corner_radius=8
        )
        self.mode_segmented.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.mode_segmented.set("✨ Amharic Phrases")

        runtime_bar = ctk.CTkFrame(self.root, fg_color="#111827", height=30)
        runtime_bar.pack(fill=tk.X, padx=12, pady=(0, 6))
        ctk.CTkOptionMenu(runtime_bar, variable=self.camera_index_var, values=["0", "1", "2", "3"], width=65, height=26).pack(side=tk.LEFT, padx=6)
        ctk.CTkButton(runtime_bar, text="Retry camera", command=self.start_camera, width=100, height=26).pack(side=tk.LEFT)
        ctk.CTkButton(runtime_bar, text="Calibrate zones", command=self.open_calibration, width=115, height=26,
                       fg_color="#087E96").pack(side=tk.LEFT, padx=5)
        ctk.CTkSwitch(runtime_bar, text="Online voices", variable=self.online_voice_var, width=110,
                       font=("Segoe UI", 10)).pack(side=tk.RIGHT, padx=8)
        ctk.CTkLabel(runtime_bar, textvariable=self.model_status_var, font=("Segoe UI", 11)).pack(side=tk.LEFT, padx=8)
        ctk.CTkButton(runtime_bar, text="Handshape", command=self.use_handshape_preview, width=85, height=26, fg_color="#334155").pack(side=tk.LEFT)
        status_row = ctk.CTkFrame(self.root, fg_color="transparent")
        status_row.pack(fill=tk.X, padx=14, pady=(0, 4))
        ctk.CTkLabel(status_row, textvariable=self.camera_status_var, font=("Segoe UI", 10), height=16).pack(side=tk.LEFT)
        ctk.CTkLabel(status_row, textvariable=self.audio_status_var, font=("Segoe UI", 10), height=16, text_color="#94A3B8").pack(side=tk.RIGHT)

        # ---------------- MAIN 2-COLUMN WORKSPACE CONTAINER ----------------
        main_frame = ctk.CTkFrame(self.root, fg_color="transparent")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 10))

        # Left Column (Vision & Detection Hub) - 55% width
        left_panel = ctk.CTkFrame(main_frame, fg_color="#111827", corner_radius=14, border_width=1, border_color="#1E293B")
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        # Right Column (Speech-to-Text & Interactive Matrix) - 45% width
        right_panel = ctk.CTkFrame(main_frame, fg_color="transparent", width=520)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(6, 0))
        right_panel.pack_propagate(False)
        self.root.bind("<Configure>", lambda event: right_panel.configure(width=min(520, max(340, int(event.width * 0.42))))
                       if event.widget is self.root else None, add="+")

        # ---------------- LEFT PANEL: VISION HUD & DETECTION CARD ----------------
        cam_header = ctk.CTkFrame(left_panel, fg_color="transparent")
        cam_header.pack(fill=tk.X, padx=14, pady=(10, 6))

        ctk.CTkLabel(
            cam_header,
            text="1. DEAF ➔ HEARING (Camera Sign Language to Voice)",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            text_color="#F8FAFC"
        ).pack(side=tk.LEFT)

        cam_tools = ctk.CTkFrame(cam_header, fg_color="transparent")
        cam_tools.pack(side=tk.RIGHT)

        ctk.CTkLabel(cam_tools, text="Lang:", text_color="#94A3B8",
                     font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold")).pack(side=tk.LEFT, padx=(0, 3))

        lang_opt = ctk.CTkOptionMenu(
            cam_tools,
            variable=self.output_lang_var,
            values=["Amharic", "Afaan Oromoo", "Tigrinya", "Somali", "English", "Bilingual"],
            fg_color="#1E293B",
            button_color="#0284C7",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            width=96,
            height=26,
            corner_radius=6
        )
        lang_opt.pack(side=tk.LEFT, padx=(0, 6))

        ctk.CTkLabel(cam_tools, text="Voice:", text_color="#94A3B8",
                     font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold")).pack(side=tk.LEFT, padx=(0, 3))

        persona_opt = ctk.CTkOptionMenu(
            cam_tools,
            variable=self.voice_persona_var,
            values=["👩 Female (ሴት)", "👨 Male (ወንድ)", "🧒 Youth (ወጣት)", "🧓 Elder (አዛውንት)"],
            command=self._on_voice_persona_changed,
            fg_color="#1E293B",
            button_color="#10B981",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            width=116,
            height=26,
            corner_radius=6
        )
        persona_opt.pack(side=tk.LEFT, padx=(0, 4))

        self.test_voice_btn = ctk.CTkButton(
            cam_tools,
            text="🔊 Test",
            command=self._test_voice_persona,
            width=50,
            height=26,
            fg_color="#065F46",
            hover_color="#047857",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            corner_radius=6
        )
        self.test_voice_btn.pack(side=tk.LEFT)

        # Video Viewport Frame with Neon Border
        video_viewport = ctk.CTkFrame(left_panel, fg_color="#000000", corner_radius=10, border_width=1, border_color="#0284C7")
        video_viewport.pack(padx=12, pady=4, fill=tk.BOTH, expand=True)

        self.video_label = tk.Label(video_viewport, bg="#000000")
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        # Detection Result Card (Cyber Glow Card)
        sign_card = ctk.CTkFrame(left_panel, fg_color="#0D1526", corner_radius=12, border_width=1, border_color="#0284C7")
        sign_card.pack(fill=tk.X, padx=12, pady=(6, 12))

        self.detected_amharic_var = tk.StringVar(value="ምልክት ያሳዩ... (Show a Sign in Camera)")
        self.detected_english_var = tk.StringVar(value="Waiting for hand sign detection...")

        # Detected Amharic Sign Heading
        sign_top = ctk.CTkFrame(sign_card, fg_color="transparent")
        sign_top.pack(fill=tk.X, padx=14, pady=(10, 2))

        self.amharic_display_lbl = ctk.CTkLabel(
            sign_top,
            textvariable=self.detected_amharic_var,
            font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"),
            text_color="#10B981",
            anchor="w"
        )
        self.amharic_display_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.detected_multilingual_var = tk.StringVar(value="🟢 Oromoo: --   |   🔵 ትግርኛ: --   |   🟣 Somali: --")
        self.multi_lang_lbl = ctk.CTkLabel(
            sign_card,
            textvariable=self.detected_multilingual_var,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            text_color="#38BDF8",
            anchor="w"
        )
        self.multi_lang_lbl.pack(fill=tk.X, padx=14, pady=(0, 2))

        self.direct_text_label = ctk.CTkLabel(sign_card, textvariable=self.text_output_var,
                                             font=("Segoe UI", 21, "bold"), text_color="#67E8F9",
                                             wraplength=580, anchor="w", justify="left")
        self.direct_text_label.pack(fill=tk.X, padx=14, pady=(4, 5))

        # English Meaning & Guide
        self.english_display_lbl = ctk.CTkLabel(
            sign_card,
            textvariable=self.detected_english_var,
            font=ctk.CTkFont(family="Segoe UI", size=13),
            text_color="#E2E8F0",
            anchor="w",
            justify="left",
            wraplength=600
        )
        self.english_display_lbl.pack(fill=tk.X, padx=14, pady=(0, 6))

        # Dynamic Animated Confidence Bar
        conf_bar_frame = ctk.CTkFrame(sign_card, fg_color="transparent")
        conf_bar_frame.pack(fill=tk.X, padx=14, pady=(0, 6))

        self.confidence_bar = ctk.CTkProgressBar(conf_bar_frame, height=7, corner_radius=3, fg_color="#1E293B", progress_color="#10B981")
        self.confidence_bar.pack(fill=tk.X, pady=(2, 4))
        self.confidence_bar.set(0.0)

        conf_row = ctk.CTkFrame(sign_card, fg_color="transparent")
        conf_row.pack(fill=tk.X, padx=14, pady=(0, 10))

        self.confidence_readout_lbl = ctk.CTkLabel(
            conf_row,
            textvariable=self.confidence_var,
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color="#94A3B8", wraplength=480, justify="left", anchor="w"
        )
        self.confidence_readout_lbl.pack(fill=tk.X)

        action_box = ctk.CTkFrame(conf_row, fg_color="transparent")
        action_box.pack(fill=tk.X, pady=(5, 0))

        btn_tutorial = ctk.CTkButton(
            action_box,
            text="Tutor",
            command=self.open_sign_tutor_library,
            fg_color="#10B981",
            hover_color="#059669",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            height=30,
            corner_radius=6,
            width=75
        )
        btn_tutorial.pack(side=tk.RIGHT, padx=(6, 0))

        btn_animate = ctk.CTkButton(
            action_box,
            text="Animate",
            command=self.animate_current_sign,
            fg_color="#6366F1",
            hover_color="#4F46E5",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            height=30,
            corner_radius=6,
            width=80
        )
        btn_animate.pack(side=tk.RIGHT, padx=(6, 0))

        btn_speak = ctk.CTkButton(
            action_box,
            text="Speak",
            command=self.manual_speak_current,
            fg_color="#0284C7",
            hover_color="#0369A1",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            height=30,
            corner_radius=6,
            width=75
        )
        btn_speak.pack(side=tk.RIGHT)
        ctk.CTkButton(action_box, text="Teach motion", command=self.teach_current_phrase,
                       width=100, height=30, fg_color="#087E96").pack(side=tk.LEFT)
        def resize_detection_card(event):
            width = max(200, event.width - 32)
            for label in (self.amharic_display_lbl, self.english_display_lbl, self.multi_lang_lbl,
                          self.direct_text_label, self.confidence_readout_lbl):
                label.configure(wraplength=width)
        sign_card.bind("<Configure>", resize_detection_card, add="+")

        # ---------------- RIGHT PANEL: TWO-WAY SPEECH & KNOWLEDGE MATRIX ----------------
        # 1. TOP SUB-CARD: SPEECH-TO-TEXT CYBER TERMINAL
        stt_card = ctk.CTkFrame(right_panel, fg_color="#111827", corner_radius=14, border_width=1, border_color="#1E293B")
        stt_card.pack(fill=tk.X, pady=(0, 6))

        stt_header = ctk.CTkFrame(stt_card, fg_color="transparent")
        stt_header.pack(fill=tk.X, padx=14, pady=(10, 6))

        ctk.CTkLabel(
            stt_header,
            text="2. HEARING ➔ DEAF (Speech Recognition Terminal)",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            text_color="#F8FAFC"
        ).pack(side=tk.LEFT)

        stt_controls = ctk.CTkFrame(stt_card, fg_color="transparent")
        stt_controls.pack(fill=tk.X, padx=14, pady=4)

        ctk.CTkLabel(stt_controls, text="Mic:", text_color="#94A3B8",
                     font=ctk.CTkFont(family="Segoe UI", size=11)).pack(side=tk.LEFT, padx=(0, 4))

        mic_menu = ctk.CTkOptionMenu(
            stt_controls,
            variable=self.voice_lang_var,
            values=["Amharic (am-ET)", "Oromo (om-ET)", "Tigrinya (ti-ET)", "Somali (so-ET)", "English (en-US)"],
            fg_color="#1E293B",
            button_color="#0284C7",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            width=140,
            height=32,
            corner_radius=6
        )
        mic_menu.pack(side=tk.LEFT, padx=(0, 8))

        self.mic_btn = ctk.CTkButton(
            stt_controls,
            text="🎤 Speak Into Mic (Listen)",
            command=self.listen_microphone_once,
            fg_color="#10B981",
            hover_color="#059669",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            height=32,
            corner_radius=6
        )
        self.mic_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Quick Type / Hall Demo Input
        quick_frame = ctk.CTkFrame(stt_card, fg_color="transparent")
        quick_frame.pack(fill=tk.X, padx=14, pady=4)

        self.manual_speech_entry = ctk.CTkEntry(
            quick_frame,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            fg_color="#0D1526",
            border_color="#334155",
            placeholder_text="Type speech here (e.g. ሰላም! ደህና ነህ?)...",
            height=30,
            corner_radius=6
        )
        self.manual_speech_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.manual_speech_entry.insert(0, "ደህና ነህ? (How are you?)")

        quick_display_btn = ctk.CTkButton(
            quick_frame,
            text="⚡ Display",
            command=self.simulate_speech_input,
            fg_color="#334155",
            hover_color="#475569",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            width=75,
            height=30,
            corner_radius=6
        )
        quick_display_btn.pack(side=tk.RIGHT)

        # Accessible Large Text Box for Deaf Person
        self.stt_display = ctk.CTkTextbox(
            stt_card,
            height=85,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            fg_color="#0D1526",
            text_color="#F8FAFC",
            border_width=1,
            border_color="#0284C7",
            corner_radius=8,
            wrap="word"
        )
        self.stt_display.pack(fill=tk.X, padx=14, pady=(4, 12))
        self.stt_display.insert(tk.END, "🎤  Spoken transcription appears here for Deaf communication.\n\nምሳሌ፡ ሰላም! እንኳን ደህና መጣህ ወደ Ethio-Sign Bridge!")

        # 2. BOTTOM SUB-CARD: INTERACTIVE SIGN REFERENCE MATRIX
        guide_card = ctk.CTkFrame(right_panel, fg_color="#111827", corner_radius=14, border_width=1, border_color="#1E293B")
        guide_card.pack(fill=tk.BOTH, expand=True)

        guide_top = ctk.CTkFrame(guide_card, fg_color="transparent")
        guide_top.pack(fill=tk.X, padx=14, pady=(10, 4))

        ctk.CTkLabel(
            guide_top,
            textvariable=self.guide_title_var,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color="#38BDF8"
        ).pack(side=tk.LEFT)

        # Bank navigation
        self.bank_controls = ctk.CTkFrame(guide_top, fg_color="transparent")
        ctk.CTkButton(self.bank_controls, text="‹", width=28, height=24, fg_color="#1E293B", hover_color="#334155",
                      font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
                      command=lambda: self.set_library_bank(-1)).pack(side=tk.LEFT, padx=2)
        ctk.CTkLabel(self.bank_controls, textvariable=self.bank_status_var, text_color="#CBD5E1",
                     font=ctk.CTkFont(family="Consolas", size=10, weight="bold"), width=55).pack(side=tk.LEFT)
        ctk.CTkButton(self.bank_controls, text="›", width=28, height=24, fg_color="#1E293B", hover_color="#334155",
                      font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
                      command=lambda: self.set_library_bank(1)).pack(side=tk.LEFT, padx=2)

        # Search Bar & Filter Row
        search_filter_row = ctk.CTkFrame(guide_card, fg_color="transparent")
        search_filter_row.pack(fill=tk.X, padx=14, pady=(2, 6))

        self.search_entry = ctk.CTkEntry(
            search_filter_row,
            textvariable=self.search_query_var,
            placeholder_text="🔍 Instant search dictionary (Amharic or English)...",
            fg_color="#0D1526",
            border_color="#334155",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            height=28,
            corner_radius=6
        )
        self.search_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.search_entry.bind("<KeyRelease>", lambda e: self.refresh_vocabulary_table())

        tutor_sub_btn = ctk.CTkButton(
            search_filter_row,
            text="🎓 Tutorial",
            command=self.open_sign_tutor_library,
            fg_color="#10B981",
            hover_color="#059669",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            width=96,
            height=28,
            corner_radius=6
        )
        tutor_sub_btn.pack(side=tk.RIGHT)

        # Table Container
        table_container = ctk.CTkFrame(guide_card, fg_color="#0D1526", corner_radius=8, border_width=1, border_color="#1E293B")
        table_container.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 10))

        cols = ("ID", "Amharic", "English", "HowToSign")
        self.tree = ttk.Treeview(table_container, columns=cols, show="headings", height=7)
        self.tree.heading("ID", text="#")
        self.tree.heading("Amharic", text="Amharic Phrase")
        self.tree.heading("English", text="English Meaning")
        self.tree.heading("HowToSign", text="How to Perform Sign in Camera")

        self.tree.column("ID", width=34, anchor="center", stretch=False)
        self.tree.column("Amharic", width=130, anchor="w", stretch=False)
        self.tree.column("English", width=120, anchor="w", stretch=False)
        self.tree.column("HowToSign", width=250, anchor="w", stretch=True)

        scrollbar = ttk.Scrollbar(table_container, orient=tk.VERTICAL, command=self.tree.yview)
        h_scrollbar = ttk.Scrollbar(table_container, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscroll=scrollbar.set, xscrollcommand=h_scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(2, 0), pady=2)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=2)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X, padx=2, pady=(0, 2))

        self.refresh_vocabulary_table()
        self.tree.bind("<<TreeviewSelect>>", self.on_table_row_clicked)
        self.tree.bind("<Double-1>", self.on_table_row_double_clicked)

    def open_motion_lab(self):
        from motion_lab_ui import MotionLabWindow
        if self.motion_lab_window and not self.motion_lab_window.closed:
            self.motion_lab_window.window.lift()
            self.motion_lab_window.window.focus_force()
            return
        try:
            self.motion_lab_window = MotionLabWindow(self.root, self)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            messagebox.showerror("Motion Lab", f"Could not open the study: {exc}", parent=self.root)

    def teach_current_phrase(self):
        self.open_motion_lab()
        if self.motion_lab_window and not self.motion_lab_window.closed:
            if self.current_text_token:
                self.motion_lab_window.label.set(self.current_text_token.text("English"))
            self.motion_lab_window.action.set("Teach")

    def open_gesture_avatar(self):
        """Open modern Cyber-Tech 3D/Gesture Animation Modal."""
        if self.avatar_window is not None and self.avatar_window.winfo_exists():
            self.avatar_window.deiconify()
            self.avatar_window.lift()
            return

        if CTK_AVAILABLE:
            window = ctk.CTkToplevel(self.root)
            window.configure(fg_color="#0B0F19")
        else:
            window = tk.Toplevel(self.root)
            window.configure(bg="#0B0F19")

        self.avatar_window = window
        window.title("Text / Voice to Sign Avatar · Ethio-Sign Bridge")
        window.geometry("980x700")
        window.minsize(820, 600)
        window.protocol("WM_DELETE_WINDOW", self._close_gesture_avatar)
        self.avatar_input_var = tk.StringVar(value="Selam, how are you? ሰኞ ፪")
        self.avatar_speed_var = tk.StringVar(value="Normal")
        self.avatar_loop_var = tk.BooleanVar(value=False)
        self.avatar_speak_var = tk.BooleanVar(value=True)

        ctk.CTkLabel(window, text="✦ TEXT / VOICE ➔ SIGN AVATAR ✦", text_color="#38BDF8",
                     font=ctk.CTkFont(family="Segoe UI", size=17, weight="bold")).pack(anchor="w", padx=18, pady=(14, 2))
        ctk.CTkLabel(window, text="Phrases, weekdays and numbers use the library; other words are fingerspelled automatically.",
                     text_color="#CBD5E1", font=ctk.CTkFont(family="Segoe UI", size=11)).pack(anchor="w", padx=18, pady=(0, 8))

        input_row = ctk.CTkFrame(window, fg_color="transparent")
        input_row.pack(fill=tk.X, padx=18)
        self.avatar_entry = ctk.CTkEntry(input_row, textvariable=self.avatar_input_var,
                                         font=ctk.CTkFont(family="Segoe UI", size=13),
                                         fg_color="#1E293B", text_color="#F8FAFC", border_color="#334155", height=38, corner_radius=8)
        self.avatar_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.avatar_entry.bind("<Return>", lambda _event: self.start_gesture_animation(True))

        ctk.CTkButton(input_row, text="▶ Translate & Play", command=lambda: self.start_gesture_animation(True),
                     fg_color="#10B981", hover_color="#059669",
                     font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"), height=38, corner_radius=8).pack(side=tk.LEFT, padx=3)

        self.avatar_speak_btn = ctk.CTkButton(input_row, text="🔊 Speak (Text➔Voice)", command=self.speak_avatar_text,
                                              fg_color="#6366F1", hover_color="#4F46E5",
                                              font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"), height=38, corner_radius=8)
        self.avatar_speak_btn.pack(side=tk.LEFT, padx=3)

        self.avatar_mic_button = ctk.CTkButton(input_row, text="🎤 Voice to Text", command=self.listen_for_gesture,
                                               fg_color="#0284C7", hover_color="#0369A1",
                                               font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"), height=38, corner_radius=8)
        self.avatar_mic_button.pack(side=tk.LEFT, padx=3)

        samples = ctk.CTkFrame(window, fg_color="transparent")
        samples.pack(fill=tk.X, padx=18, pady=(6, 0))
        ctk.CTkLabel(samples, text="Try:", text_color="#94A3B8",
                     font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold")).pack(side=tk.LEFT, padx=(0, 4))
        for label, value in (("Amharic", "ሰላም እንዴት ነህ"), ("Weekdays + numbers", "Monday ሰኞ ፪"),
                             ("English spelling", "Hello Addis")):
            ctk.CTkButton(samples, text=label,
                          command=lambda phrase=value: (self.avatar_input_var.set(phrase),
                                                        self.start_gesture_animation(True, phrase)),
                          fg_color="#1E293B", hover_color="#334155", text_color="#E2E8F0",
                          font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
                          height=26, corner_radius=6).pack(side=tk.LEFT, padx=3)

        control_row = ctk.CTkFrame(window, fg_color="transparent")
        control_row.pack(fill=tk.X, padx=18, pady=8)
        ctk.CTkButton(control_row, text="⏸ Pause / Resume", command=self.toggle_gesture_animation,
                      fg_color="#334155", hover_color="#475569", height=28, corner_radius=6,
                      font=ctk.CTkFont(family="Segoe UI", size=11)).pack(side=tk.LEFT, padx=3)
        ctk.CTkButton(control_row, text="‹ Previous", command=lambda: self.step_gesture_animation(-1),
                      fg_color="#334155", hover_color="#475569", height=28, corner_radius=6,
                      font=ctk.CTkFont(family="Segoe UI", size=11)).pack(side=tk.LEFT, padx=3)
        ctk.CTkButton(control_row, text="Next ›", command=lambda: self.step_gesture_animation(1),
                      fg_color="#334155", hover_color="#475569", height=28, corner_radius=6,
                      font=ctk.CTkFont(family="Segoe UI", size=11)).pack(side=tk.LEFT, padx=3)

        speed_menu = ctk.CTkOptionMenu(control_row, variable=self.avatar_speed_var,
                                       values=["Slow", "Normal", "Fast"],
                                       fg_color="#1E293B", button_color="#0284C7", width=95, height=28, corner_radius=6)
        speed_menu.pack(side=tk.LEFT, padx=6)

        ctk.CTkSwitch(control_row, text="Loop", variable=self.avatar_loop_var,
                      progress_color="#00E5FF", button_color="#FFFFFF",
                      font=ctk.CTkFont(family="Segoe UI", size=11)).pack(side=tk.LEFT, padx=6)
        ctk.CTkSwitch(control_row, text="Speak each step", variable=self.avatar_speak_var,
                      progress_color="#10B981", button_color="#FFFFFF",
                      font=ctk.CTkFont(family="Segoe UI", size=11)).pack(side=tk.LEFT, padx=6)

        body = ctk.CTkFrame(window, fg_color="transparent")
        body.pack(fill=tk.BOTH, expand=True, padx=18, pady=(0, 14))

        self.avatar_canvas = tk.Canvas(body, width=420, height=400, bg="#0D1526",
                                      highlightthickness=2, highlightbackground="#10B981")
        self.avatar_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        info = ctk.CTkFrame(body, fg_color="#111827", corner_radius=10, border_width=1, border_color="#1E293B", width=360)
        info.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.avatar_badge_var = tk.StringVar(value="Ready")
        self.avatar_title_var = tk.StringVar(value="Enter text to build a sign sequence")
        self.avatar_detail_var = tk.StringVar(value="This is a visual learning aid; phrase-by-phrase output is not fluent sign-language translation.")

        ctk.CTkLabel(info, textvariable=self.avatar_badge_var, text_color="#0F172A", fg_color="#38BDF8",
                     font=ctk.CTkFont(family="Consolas", size=10, weight="bold"), corner_radius=6, padx=8, pady=3).pack(anchor="w", padx=12, pady=(12, 4))
        ctk.CTkLabel(info, textvariable=self.avatar_title_var, text_color="#FACC15",
                     font=ctk.CTkFont(family="Segoe UI", size=15, weight="bold"), wraplength=320, justify="left").pack(anchor="w", padx=12, pady=4)
        ctk.CTkLabel(info, textvariable=self.avatar_detail_var, text_color="#E2E8F0",
                     font=ctk.CTkFont(family="Segoe UI", size=11), wraplength=320, justify="left").pack(anchor="w", padx=12, pady=(0, 8))

        ctk.CTkLabel(info, text="SEQUENCE · Select a step", text_color="#38BDF8",
                     font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold")).pack(anchor="w", padx=12)
        self.avatar_list = tk.Listbox(info, height=11, font=("Consolas", 10),
                                      bg="#0D1526", fg="#E2E8F0", selectbackground="#0284C7",
                                      relief=tk.FLAT, borderwidth=0)
        self.avatar_list.pack(fill=tk.BOTH, expand=True, padx=12, pady=(4, 12))
        self.avatar_list.bind("<<ListboxSelect>>", self.on_gesture_step_selected)
        self._render_gesture_frame(None, 0)
    def _close_gesture_avatar(self):
        self.avatar_playing = False
        if self.avatar_window is not None:
            if self.avatar_after_id:
                self.avatar_window.after_cancel(self.avatar_after_id)
                self.avatar_after_id = None
            self.avatar_window.destroy()
        self.avatar_window = None

    def start_gesture_animation(self, play=True, text=None):
        if self.avatar_window is None or not self.avatar_window.winfo_exists():
            self.open_gesture_avatar()
        if self.avatar_after_id:
            self.avatar_window.after_cancel(self.avatar_after_id)
            self.avatar_after_id = None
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
            persona = getattr(self, "voice_persona_var", None)
            persona_val = persona.get() if persona else "Female"
            extra = step.get("extra", {})
            self.audio_engine.speak(step["amharic"], step["english"], step["pronunciation"], language, extra=extra, persona=persona_val)

    def _animate_gesture_tick(self):
        self.avatar_after_id = None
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
        self.avatar_after_id = self.avatar_window.after(delay, self._animate_gesture_tick)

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
        if self.avatar_after_id:
            self.avatar_window.after_cancel(self.avatar_after_id)
            self.avatar_after_id = None
        self.avatar_playing = not self.avatar_playing
        if self.avatar_playing:
            self._animate_gesture_tick()

    def step_gesture_animation(self, delta):
        if not self.avatar_sequence:
            return
        self.avatar_playing = False
        if self.avatar_after_id:
            self.avatar_window.after_cancel(self.avatar_after_id)
            self.avatar_after_id = None
        self.avatar_step_index = (self.avatar_step_index + delta) % len(self.avatar_sequence)
        self._load_gesture_step(speak=True)

    def on_gesture_step_selected(self, _event=None):
        selected = self.avatar_list.curselection()
        if selected:
            self.avatar_playing = False
            self.avatar_step_index = int(selected[0])
            self._load_gesture_step(speak=True)

    def speak_avatar_text(self):
        """Text-to-Voice: Speaks the full text entered in the Avatar input box out loud."""
        text = self.avatar_input_var.get().strip()
        if not text:
            if hasattr(self, "avatar_badge_var"):
                self.avatar_badge_var.set("Please enter text to speak")
            return

        lang = getattr(self, "output_lang_var", None)
        lang_mode = lang.get() if lang else "Amharic"
        persona = getattr(self, "voice_persona_var", None)
        persona_val = persona.get() if persona else "Female"

        normalized_query = TextToGestureCompiler._normalize(text)
        matched_item = None
        for item in SIGN_DATABASE:
            if (TextToGestureCompiler._normalize(item.get("amharic", "")) == normalized_query or
                TextToGestureCompiler._normalize(item.get("english", "")) == normalized_query or
                TextToGestureCompiler._normalize(item.get("phonetic", "")) == normalized_query):
                matched_item = item
                break

        if matched_item:
            amharic_txt = matched_item["amharic"]
            english_txt = matched_item["english"]
            phonetic_txt = matched_item.get("phonetic", amharic_txt)
            extra = matched_item
        else:
            amharic_txt = text
            english_txt = text
            phonetic_txt = text
            extra = {}

        if hasattr(self, "avatar_badge_var"):
            self.avatar_badge_var.set(f"🔊 SPEAKING: {text[:28]}")
        self.audio_engine.speak(amharic_txt, english_txt, phonetic_txt, mode=lang_mode, extra=extra, persona=persona_val)

    def listen_for_gesture(self):
        if self.is_listening or getattr(self, "avatar_is_listening", False):
            return

        if not SR_AVAILABLE:
            self.avatar_badge_var.set("Microphone recognition unavailable; type your text instead.")
            return
        v_str = self.voice_lang_var.get()
        self.avatar_is_listening = True
        try:
            self.avatar_mic_button.configure(text="🔴 Listening…", fg_color="#DC2626")
        except Exception:
            pass
        if hasattr(self, "avatar_badge_var"):
            self.avatar_badge_var.set("🎤 LISTENING... Speak into your microphone now!")

        def worker():
            try:
                recognizer = sr.Recognizer()
                recognizer.operation_timeout = 8
                if "Oromo" in v_str:
                    language = "om-ET"
                elif "Tigrinya" in v_str:
                    language = "ti-ET"
                elif "Somali" in v_str:
                    language = "so-ET"
                elif "English" in v_str:
                    language = "en-US"
                else:
                    language = "am-ET"

                audio = capture_speech_audio(timeout_seconds=5, phrase_limit_seconds=7)
                if self.closing:
                    return
                if audio:
                    self.post_ui(lambda: self.avatar_badge_var.set("⏳ Transcribing speech..."))
                    text = recognizer.recognize_google(audio, language=language)
                    self.post_ui(self._on_gesture_speech, text)
            except sr.UnknownValueError:
                self.post_ui(lambda: self.avatar_badge_var.set("⚠️ Speech unclear. Please try speaking closer to the mic."))
            except sr.RequestError:
                self.post_ui(lambda: self.avatar_badge_var.set("⚠️ Speech service offline. You can type directly."))
            except Exception as exc:
                self.post_ui(lambda error=str(exc): self.avatar_title_var.set(f"Could not transcribe speech: {error}"))
            finally:
                self.post_ui(self._reset_gesture_mic)

        threading.Thread(target=worker, daemon=True).start()

    def _on_gesture_speech(self, text):
        if self.avatar_window is None or not self.avatar_window.winfo_exists():
            return
        self.avatar_input_var.set(text)
        if hasattr(self, "avatar_badge_var"):
            self.avatar_badge_var.set(f"🎤 TRANSCRIBED: {text[:28]}")
        self.start_gesture_animation(True, text)

    def _reset_gesture_mic(self):
        self.avatar_is_listening = False
        if self.avatar_window is not None and self.avatar_window.winfo_exists():
            try:
                self.avatar_mic_button.configure(text="🎤 Voice to Text", fg_color="#0284C7")
            except Exception:
                pass

    # -------------------------------------------------------------------------
    # CAMERA & REAL-TIME MEDIAPIPE INFERENCE LOOP
    # -------------------------------------------------------------------------
    def start_camera(self):
        from vision_runtime import CameraPipeline
        if self.vision_pipeline and not self.vision_pipeline.stop():
            self.camera_status_var.set("Previous camera is still stopping; click Retry shortly.")
            return
        if self.camera_after_id:
            self.root.after_cancel(self.camera_after_id)
        self.vision_pipeline = CameraPipeline(int(self.camera_index_var.get()),
                                             MediaPipeHandsAdapter if MEDIAPIPE_AVAILABLE else None).start()
        self.camera_running = True
        self.current_sign_item = None
        self.last_packet_at = 0.0
        self.update_camera_frame()

    def on_recognition_mode_changed(self, event=None):
        self.personal_candidate, self.personal_count, self.personal_committed = None, 0, None
        if self.live_phrase_matcher:
            self.live_phrase_matcher.reset()
        self.committer.reset()
        self.current_text_token = None
        self.current_sign_item = None
        self.text_output_var.set("Sign to text · waiting for a stable sign")
        self.detected_multilingual_var.set("")
        if hasattr(self, "mode_segmented"):
            rev = self.REVERSE_MODE_MAP.get(self.recognition_mode_var.get())
            if rev and self.mode_segmented.get() != rev:
                self.mode_segmented.set(rev)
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
        self.current_learning_item = None
        self.library_bank = 0
        self.library_pad_candidate = None
        self.library_pad_since = None
        self.library_last_activation_key = None
        self.library_smoothed_center = None
        self.refresh_vocabulary_table()
        if hasattr(self, 'phrase_training_bar'):
            self.phrase_training_bar.pack_forget()
        if self.recognition_mode_var.get() == "ASL Alphabet":
            self.detected_amharic_var.set("ASL ALPHABET  ·  Hold a letter handshape")
            self.detected_english_var.set("Hold one clear handshape; trace J or Z with your finger.")
            self.confidence_var.set("Original landmark ASL alphabet recognizer active")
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
        return {
            "Amharic Fidel": AMHARIC_FIDEL_DB,
            "Amharic Days": AMHARIC_DAYS_DB,
            "Amharic Numbers": AMHARIC_NUMBERS_DB,
        }.get(mode, SIGN_DATABASE)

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
        self.accept_text(learning_token("Amharic Numbers", item, item_index))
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
        self.accept_text(learning_token("Amharic Days", item, stable_day))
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
                    pronunciation, self.output_lang_var.get(), extra=item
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
            self.accept_text(learning_token(mode, entries[entry_idx], entry_idx, source="hand-selection"), immediate=True)

    def refresh_vocabulary_table(self):
        if not hasattr(self, "tree"):
            return
        if hasattr(self, "us_phrase_category_menu"):
            self.us_phrase_category_menu.pack_forget()
        for child in self.tree.get_children():
            self.tree.delete(child)
        library_entries = self._library_entries()
        search_kw = self.search_query_var.get().strip().lower() if hasattr(self, "search_query_var") else ""
        if search_kw and library_entries:
            filtered = []
            for item in library_entries:
                vals = [str(v).lower() for v in item.values() if isinstance(v, (str, int))]
                if any(search_kw in v for v in vals):
                    filtered.append(item)
            library_entries = filtered
        if library_entries:
            bank_count = max(1, (len(library_entries) + 5) // 6)
            self.library_bank %= bank_count
            start = self.library_bank * 6
            visible_entries = list(enumerate(library_entries[start:start + 6], start))
            self.bank_status_var.set(f"{self.library_bank + 1}/{bank_count}")
            if hasattr(self, "bank_controls"):
                self.bank_controls.pack(side=tk.RIGHT)
        else:
            visible_entries = []
            self.bank_status_var.set("")
            if hasattr(self, "bank_controls"):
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
        else:
            self.guide_title_var.set("42 ETHIOPIAN PHRASES MATRIX  ·  Select row to hear in chosen language")
            self.tree.heading("ID", text="#")
            self.tree.heading("Amharic", text="Amharic (አማርኛ)")
            self.tree.heading("English", text="Afaan Oromoo · ትግርኛ")
            self.tree.heading("HowToSign", text="English Meaning · How to Perform Sign")
            self.tree.column("ID", width=34, anchor="center", stretch=False)
            self.tree.column("Amharic", width=130, anchor="w", stretch=False)
            self.tree.column("English", width=160, anchor="w", stretch=False)
            self.tree.column("HowToSign", width=220, anchor="w", stretch=True)
            entries = SIGN_DATABASE
            if search_kw:
                entries = [
                    item for item in entries
                    if search_kw in item["amharic"].lower()
                    or search_kw in item["english"].lower()
                    or search_kw in item["phonetic"].lower()
                    or search_kw in item.get("oromo", "").lower()
                    or search_kw in item.get("tigrinya", "").lower()
                    or search_kw in item.get("somali", "").lower()
                    or search_kw in item["how_to_sign"].lower()
                ]
            for row_index, item in enumerate(entries):
                oromo_part = item.get("oromo", "").split("(")[0].strip()
                tig_part = item.get("tigrinya", "").split("(")[0].strip()
                ethio_langs = f"Or: {oromo_part} | Ti: {tig_part}"
                desc = f"{item['english']}  [{item['how_to_sign']}]"
                self.tree.insert("", tk.END,
                                 values=(item["id"] + 1, item["amharic"], ethio_langs, desc),
                                 tags=("even" if row_index % 2 == 0 else "odd",))
        self.tree.tag_configure("even", background="#0D1526")
        self.tree.tag_configure("odd", background="#131F37")

    def update_camera_frame(self):
        if not self.camera_running:
            return

        packet = self.vision_pipeline.latest() if self.vision_pipeline else None
        now = time.monotonic()
        if packet and now - packet["captured_at"] > 0.6:
            packet = None
        if packet is None and self.last_packet_at and now - self.last_packet_at < 0.6:
            self.camera_after_id = self.root.after(20, self.update_camera_frame)
            return
        self._frame_token_seen = False

        # Never reuse stale landmarks after camera loss.
        self.latest_hand_landmarks = None
        self.latest_feature_vec = None
        lab_hands, lab_handedness = [], []
        lab_active = self.motion_lab_window is not None and not self.motion_lab_window.closed

        ret, frame = (packet is not None, packet["frame"] if packet else None)
        if packet:
            self.last_packet_at = now
            self.camera_status_var.set(f"Camera {self.camera_index_var.get()} · {packet['fps']:.0f} FPS · {packet['latency_ms']:.0f} ms" +
                                       ("" if packet["detector_ok"] else " · detector unavailable"))
        elif self.vision_pipeline:
            self.camera_status_var.set(self.vision_pipeline.status)

        if not ret or frame is None:
            self.personal_candidate, self.personal_count, self.personal_committed = None, 0, None
            if self.live_phrase_matcher:
                self.live_phrase_matcher.reset()
            # Generate visual diagnostic cyber canvas if no webcam is plugged in
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:] = (17, 24, 39)
            # Cyber grid lines
            for gy in range(0, 480, 40):
                cv2.line(frame, (0, gy), (640, gy), (26, 36, 56), 1)
            for gx in range(0, 640, 40):
                cv2.line(frame, (gx, 0), (gx, 480), (26, 36, 56), 1)
            cv2.putText(frame, "CYBER-VISION CAM STANDBY", (140, 210),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 229, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "Webcam feed ready · Connect USB camera or test signs below", (100, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1, cv2.LINE_AA)
        else:
            h, w, _ = frame.shape
            current_mode = self.recognition_mode_var.get()

            # Cyber Reticle brackets on frame corners
            reticle_len = 22
            col_cyan = (248, 189, 56)
            cv2.line(frame, (10, 10), (10 + reticle_len, 10), col_cyan, 2)
            cv2.line(frame, (10, 10), (10, 10 + reticle_len), col_cyan, 2)
            cv2.line(frame, (w - 10, 10), (w - 10 - reticle_len, 10), col_cyan, 2)
            cv2.line(frame, (w - 10, 10), (w - 10, 10 + reticle_len), col_cyan, 2)
            cv2.line(frame, (10, h - 10), (10 + reticle_len, h - 10), col_cyan, 2)
            cv2.line(frame, (10, h - 10), (10, h - 10 - reticle_len), col_cyan, 2)
            cv2.line(frame, (w - 10, h - 10), (w - 10 - reticle_len, h - 10), col_cyan, 2)
            cv2.line(frame, (w - 10, h - 10), (w - 10, h - 10 - reticle_len), col_cyan, 2)

            # Top HUD Bar Overlay
            cv2.rectangle(frame, (38, 10), (w - 38, 30), (15, 23, 42), -1)
            cv2.putText(frame, f"ETHIO-SIGN AI HUD  |  MODE: {current_mode.upper()}  |  TRACKER: ACTIVE", (46, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 245, 255), 1, cv2.LINE_AA)

            # Draw Horizontal Height Zone Guides (High = Head, Mid = Chest, Low = Stomach)
            cv2.line(frame, (0, int(h * self.zone_calibration.bounds[0])), (w, int(h * self.zone_calibration.bounds[0])), (71, 85, 105), 1)
            cv2.line(frame, (0, int(h * self.zone_calibration.bounds[1])), (w, int(h * self.zone_calibration.bounds[1])), (71, 85, 105), 1)
            cv2.putText(frame, "▲ HIGH ZONE (Head/Temple)", (12, int(h * self.zone_calibration.bounds[0]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (56, 189, 248), 1, cv2.LINE_AA)
            cv2.putText(frame, "■ MID ZONE (Chin/Chest)", (12, int(h * self.zone_calibration.bounds[1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (74, 222, 128), 1, cv2.LINE_AA)
            cv2.putText(frame, "▼ LOW ZONE (Lower Chest/Waist)", (12, h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (148, 163, 184), 1, cv2.LINE_AA)

            current_mode = self.recognition_mode_var.get()
            camera_mode = current_mode in (
                "Amharic Phrases", "ASL Alphabet", "Amharic Fidel", "Amharic Days", "Amharic Numbers"
            )
            if packet["detector_ok"] and camera_mode:
                results = packet["results"]
                lab_hands = results.multi_hand_landmarks or []
                lab_handedness = getattr(results, "multi_handedness", [])
                if self.live_phrase_matcher and current_mode == "Amharic Phrases" and not lab_active:
                    from motion_lab import pack_hands
                    self.live_phrase_matcher.push(pack_hands(lab_hands, lab_handedness), packet["captured_at"])

                if results.multi_hand_landmarks:
                    self.latest_hand_landmarks = results.multi_hand_landmarks
                    self.latest_feature_vec = self.ai_engine.extract_hand_features(results.multi_hand_landmarks, w, h, self.zone_calibration.bounds)
                    self.latest_feature_vec[5] = self.zone_calibration.stable_zone(hand_center(results.multi_hand_landmarks))
                    zone_name = {0.0: "UPPER", 0.5: "MIDDLE", 1.0: "LOWER"}.get(float(self.latest_feature_vec[5]), "")
                    cv2.putText(frame, f"HAND ZONE: {zone_name}", (18, h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (74, 222, 128), 2)
                    self.no_hand_since = None
                    for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                        if isinstance(self.mp_draw, MediaPipeDrawingAdapter):
                            self.mp_draw.draw_landmarks(frame, hand_lms, self.mp_hands.HAND_CONNECTIONS, hand_idx=idx)
                        else:
                            self.mp_draw.draw_landmarks(frame, hand_lms, self.mp_hands.HAND_CONNECTIONS)

                    if lab_active:
                        self.prediction_history.clear()
                        self.asl_prediction_history.clear()
                        self.confidence_var.set("Motion Lab active · record a complete gesture in the lab")
                    elif self.live_phrase_matcher and current_mode == "Amharic Phrases":
                        self._process_personal_phrase()
                    elif current_mode == "ASL Alphabet":
                        self.prediction_history.clear()
                        letter, confidence = ASLAlphabetRecognizer.recognize(results.multi_hand_landmarks)
                        if letter:
                            self.asl_prediction_history.append(letter)
                            stable_letter, count = Counter(self.asl_prediction_history).most_common(1)[0]
                            if count >= 2 and len(self.asl_prediction_history) >= 3:
                                item = next(entry for entry in ASL_ALPHABET_DB if entry["letter"] == stable_letter)
                                self.accept_text(learning_token("ASL Alphabet", item, 0))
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
                        feat = self.latest_feature_vec
                        self.latest_feature_vec = feat
                        sign_id, conf = self.ai_engine.predict_sign(feat)

                        if sign_id is not None and conf >= 0.55:
                            self.prediction_history.append(sign_id)
                            most_common_id, count = Counter(self.prediction_history).most_common(1)[0]
                            if count >= 3 and len(self.prediction_history) >= 4:
                                matched = SIGN_DATABASE[most_common_id]
                                self.accept_text(phrase_token(matched))
                                self.current_sign_item = matched
                                self.detected_amharic_var.set(matched["amharic"])
                                self.detected_english_var.set(f"{matched['english']}  —  [{matched['how_to_sign']}]")
                                oromo_text = matched.get("oromo", "")
                                tigrinya_text = matched.get("tigrinya", "")
                                somali_text = matched.get("somali", "")
                                self.detected_multilingual_var.set(f"🟢 Oromoo: {oromo_text}   |   🔵 ትግርኛ: {tigrinya_text}   |   🟣 Somali: {somali_text}")
                                zone_names = {0.0: "HIGH (Head)", 0.5: "MID (Chest)", 1.0: "LOW (Waist)"}
                                z_str = zone_names.get(float(feat[5]), "MID")
                                hands_cnt = int(feat[6]) + 1
                                self.confidence_var.set(
                                    f"Prototype similarity: {conf*100:.1f}% | Hands: {hands_cnt} | Zone: {z_str}"
                                )

                                if self.auto_speak_var.get() and most_common_id != self.last_spoken_id:
                                    self.last_spoken_id = most_common_id
                                    self.speak_item(matched)
                        else:
                            self.prediction_history.clear()
                            candidates = getattr(self.ai_engine, "candidates", [])
                            names = " / ".join(SIGN_DATABASE[i]["english"] for i, _ in candidates[:2])
                            self.confidence_var.set("Uncertain handshape · teach the full motion in Motion Lab")
                            self.detected_english_var.set(f"Possible matches: {names}" if names else "Show a clear handshape")
                else:
                    self.latest_hand_landmarks = None
                    self.latest_feature_vec = None
                    self.prediction_history.clear()
                    self.asl_prediction_history.clear()
                    if current_mode == "ASL Alphabet":
                        ASLAlphabetRecognizer.motion_history.clear()
                        ASLAlphabetRecognizer.pending_j_since = None
                        self.current_asl_letter = None
                    self.number_prediction_history.clear()
                    self.day_prediction_history.clear()
                    if self.no_hand_since is None:
                        self.no_hand_since = time.monotonic()
                    if current_mode == "ASL Alphabet":
                        self.confidence_var.set("No hand detected · show one full hand clearly in the camera")
                    if self.no_hand_since is not None and time.monotonic() - self.no_hand_since >= 0.65:
                        self.personal_candidate, self.personal_count, self.personal_committed = None, 0, None
                        self.zone_calibration.previous_zone = None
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
                if not camera_mode:
                    cv2.putText(frame, "LEARNING LIBRARY  ·  Select a row in the table", (18, h - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (74, 222, 128), 2)

        if ret and lab_active:
            self.motion_lab_window.on_camera_frame(frame, lab_hands, lab_handedness, timestamp=packet["captured_at"])

        if not self._frame_token_seen:
            self.committer.observe(None)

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

        # Forward live annotated camera frame to tutor window & popout video if open
        if hasattr(self, "tutor_window") and self.tutor_window and hasattr(self.tutor_window, "window"):
            try:
                if self.tutor_window.window.winfo_exists():
                    self.tutor_window.on_camera_frame(
                        frame,
                        None,
                        getattr(self, "latest_hand_landmarks", None),
                        getattr(self, "latest_feature_vec", None)
                    )
            except Exception:
                pass

        self.camera_after_id = self.root.after(20, self.update_camera_frame)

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
        if self.recognition_mode_var.get() == "ASL Alphabet":
            letter = str(values[0])
            item = next((entry for entry in ASL_ALPHABET_DB if entry["letter"] == letter), None)
            if item is None:
                return
            self.current_asl_letter = letter
            self.accept_text(learning_token("ASL Alphabet", item, 0, source="reference"), automatic=False)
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
        self.accept_text(phrase_token(matched, source="reference"), automatic=False)
        self.detected_amharic_var.set(matched["amharic"])
        self.detected_english_var.set(f"{matched['english']}  —  [{matched['how_to_sign']}]")
        oromo_text = matched.get("oromo", "")
        tigrinya_text = matched.get("tigrinya", "")
        somali_text = matched.get("somali", "")
        self.detected_multilingual_var.set(f"🟢 Oromoo: {oromo_text}   |   🔵 ትግርኛ: {tigrinya_text}   |   🟣 Somali: {somali_text}")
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
        self.accept_text(learning_token(learning_mode, item, item_index, source="reference"), automatic=False)
        self.detected_amharic_var.set(title)
        self.detected_english_var.set(detail)
        self.confidence_var.set("Learning reference · Amharic pronunciation")
        if speak_now:
            self.audio_engine.speak(amharic, english, pronunciation, self.output_lang_var.get(), extra=item)

    def speak_item(self, item):
        mode = self.output_lang_var.get()
        extra = {
            "oromo": item.get("oromo", item.get("phonetic", "")),
            "tigrinya": item.get("tigrinya", item.get("amharic", "")),
            "somali": item.get("somali", item.get("english", "")),
            "phonetic_oromo": item.get("phonetic_oromo", item.get("oromo", "")),
            "phonetic_tigrinya": item.get("phonetic_tigrinya", item.get("phonetic", "")),
            "phonetic_somali": item.get("phonetic_somali", item.get("somali", "")),
        }
        self.audio_engine.speak(
            item["amharic"], item["english"], item["phonetic"], mode, extra,
            persona=self.voice_persona_var.get()
        )

    def _on_voice_persona_changed(self, choice):
        self.audio_engine.set_persona(choice)
        self._test_voice_persona()

    def _test_voice_persona(self):
        sample_words = {
            "Amharic": ("ሰላም!", "Hello!", "Selam"),
            "Afaan Oromoo": ("Nagaa!", "Peace!", "Nagaa"),
            "Tigrinya": ("ሰላም!", "Hello!", "Selam"),
            "Somali": ("Nabad!", "Peace!", "Nabad"),
            "English": ("Hello! Voice persona active.", "Hello! Voice persona active.", "Hello! Voice persona active."),
            "Bilingual": ("ሰላም! Hello!", "Hello!", "Selam. Hello")
        }
        lang = self.output_lang_var.get()
        amh, eng, phon = sample_words.get(lang, ("ሰላም!", "Hello!", "Selam"))
        self.audio_engine.speak(amh, eng, phon, lang,
                                extra={"oromo": amh, "tigrinya": amh, "somali": amh,
                                       "phonetic_oromo": phon, "phonetic_tigrinya": phon, "phonetic_somali": phon},
                                persona=self.voice_persona_var.get())

    def animate_current_sign(self):
        """Send the currently recognized or selected sign into the 3D/Gesture Avatar."""
        if self.current_text_token:
            phrase = self.current_text_token.text("Amharic")
        elif getattr(self, "current_sign_item", None):
            phrase = self.current_sign_item.get("amharic", "ሰላም").split("(")[0].strip()
        else:
            phrase = "ሰላም"
        self.open_gesture_avatar()
        self.avatar_input_var.set(phrase)
        self.start_gesture_animation(True, phrase)

    def open_sign_tutor_library(self, initial_uid=None):
        """Open the interactive Visual Sign Language Gesture Tutor & Library Window."""
        try:
            # If no initial_uid specified, default to currently detected sign if available
            if initial_uid is None and getattr(self, "current_sign_item", None):
                sign_id = self.current_sign_item.get("id")
                if sign_id is not None:
                    initial_uid = f"phrase_{sign_id}"

            if getattr(self, "tutor_window", None) and hasattr(self.tutor_window, "window"):
                try:
                    exists = self.tutor_window.window.winfo_exists()
                except Exception:
                    exists = False
                if exists:
                    self.tutor_window.window.deiconify()
                    self.tutor_window.window.lift()
                    self.tutor_window.window.focus_force()
                    try:
                        self.tutor_window.window.attributes("-topmost", True)
                        self.tutor_window.window.after(350, lambda: self.tutor_window.window.attributes("-topmost", False) if hasattr(self, "tutor_window") and self.tutor_window and self.tutor_window.window.winfo_exists() else None)
                    except Exception:
                        pass
                    if initial_uid:
                        self.tutor_window.select_by_uid(initial_uid)
                    return

            from sign_tutor_library import SignGestureTutorLibrary
            self.tutor_window = SignGestureTutorLibrary(self.root, app_controller=self, initial_uid=initial_uid)
        except Exception as err:
            import traceback
            traceback.print_exc()
            messagebox.showerror("Tutorial Notice", f"Could not launch Sign Gesture Tutorial:\n{err}")

    def on_table_row_double_clicked(self, event=None):
        """Double clicking a table row opens the visual tutor on that sign directly."""
        selected = self.tree.selection()
        if not selected:
            return
        item_vals = self.tree.item(selected[0], "values")
        mode = self.recognition_mode_var.get()
        if mode == "ASL Alphabet":
            letter = str(item_vals[0]).strip()
            self.open_sign_tutor_library(f"asl_{letter}")
        elif mode == "Amharic Fidel":
            idx = int(item_vals[0]) - 1
            self.open_sign_tutor_library(f"fidel_{idx}")
        elif mode == "Amharic Days":
            idx = int(item_vals[0]) - 1
            self.open_sign_tutor_library(f"day_{idx}")
        elif mode == "Amharic Numbers":
            idx = int(item_vals[0]) - 1
            num_key = AMHARIC_NUMBERS_DB[idx]["num"] if idx < len(AMHARIC_NUMBERS_DB) else "1"
            self.open_sign_tutor_library(f"number_{num_key}")
        else:
            sign_idx = int(item_vals[0]) - 1
            self.open_sign_tutor_library(f"phrase_{sign_idx}")

    def manual_speak_current(self):
        if self.current_text_token:
            self.speak_text_token(self.current_text_token)
            return
        if getattr(self, "current_learning_item", None):
            mode, item_index = self.current_learning_item
            self.select_learning_item(mode, item_index)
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
        if self.is_listening or getattr(self, "avatar_is_listening", False):
            return
        if not SR_AVAILABLE:
            messagebox.showinfo(
                "Microphone Module",
                "Install requirements-audio.txt to enable microphone recognition, or type in the text box."
            )
            return

        self.is_listening = True
        try:
            self.mic_btn.configure(text="🔴 Listening... Speak Now!", fg_color="#DC2626")
        except Exception:
            self.mic_btn.configure(text="🔴 Listening... Speak Now!", bg="#DC2626")
        threading.Thread(target=self._record_and_transcribe, args=(self.voice_lang_var.get(),), daemon=True).start()

    def _record_and_transcribe(self, v_choice):
        recognizer = sr.Recognizer()
        recognizer.operation_timeout = 8
        if "Oromo" in v_choice:
            lang_choice = "om-ET"
        elif "Tigrinya" in v_choice:
            lang_choice = "ti-ET"
        elif "Somali" in v_choice:
            lang_choice = "so-ET"
        elif "English" in v_choice:
            lang_choice = "en-US"
        else:
            lang_choice = "am-ET" 
        try:
            audio = capture_speech_audio(timeout_seconds=5, phrase_limit_seconds=6)
            if self.closing:
                return
            text = recognizer.recognize_google(audio, language=lang_choice)
            self.post_ui(self._update_stt_box, f"🗣️ የተነገረው (Spoken [{lang_choice}]):\n{text}")
        except sr.UnknownValueError:
            self.post_ui(
                self._update_stt_box,
                "⚠️ Mic Notice: Could not hear clearly. Please try speaking closer to the mic!\nTip: Use the Quick Speech input box above during noisy hall demos!"
            )
        except Exception as e:
            self.post_ui(
                self._update_stt_box,
                f"⚠️ Mic Notice: Speech recognition offline or error ({e}).\nTip: Use the Quick Speech input box above during noisy hall demos!"
            )
        finally:
            self.post_ui(self._reset_mic_btn)

    def _update_stt_box(self, message):
        self.stt_display.delete("1.0", tk.END)
        self.stt_display.insert(tk.END, message)

    def _reset_mic_btn(self):
        self.is_listening = False
        if hasattr(self.mic_btn, "configure"):
            try:
                self.mic_btn.configure(text="🎤 Speak Into Mic (Listen)", fg_color="#10B981")
            except Exception:
                self.mic_btn.configure(text="🎤 Speak Into Mic (Listen)", bg="#16A34A")

    def on_closing(self):
        if self.closing:
            return
        self.closing = True
        self.camera_running = False
        for after_id in (self.camera_after_id, self.ui_after_id):
            if after_id:
                self.root.after_cancel(after_id)
        if self.vision_pipeline:
            self.vision_pipeline.stop()
        if self.live_phrase_matcher:
            self.live_phrase_matcher.close()
        if self.transcript_window and not self.transcript_window.closed:
            self.transcript_window.close()
        if self.calibration_window:
            self.calibration_window.close()
        if self.tutor_window and self.tutor_window.window.winfo_exists():
            self.tutor_window.on_close()
        self._close_gesture_avatar()
        if hasattr(self.audio_engine, "close"):
            self.audio_engine.close()
        if self.motion_lab_window and not self.motion_lab_window.closed:
            self.motion_lab_window.close()
        if self.cap and self.cap.isOpened():
            self.cap.release()
        if self.hands_detector and hasattr(self.hands_detector, "close"):
            self.hands_detector.close()
        self.root.destroy()


if __name__ == "__main__":
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    if CTK_AVAILABLE:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        root = ctk.CTk()
    else:
        root = tk.Tk()
    app = EthioSignBridgeApp(root)
    if "--sign-text" in sys.argv:
        root.after(250, app.open_transcript)
    if "--motion-lab" in sys.argv:
        root.after(250, app.open_motion_lab)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
