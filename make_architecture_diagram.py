import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

os.makedirs('assets/presentation_images', exist_ok=True)

# 1. ARCHITECTURE DIAGRAM
fig, ax = plt.subplots(figsize=(12, 6.75), dpi=300)
fig.patch.set_facecolor('#0B0F19')
ax.set_facecolor('#0B0F19')
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Title
ax.text(50, 93, "ETHIO-SIGN BRIDGE: SYSTEM ARCHITECTURE", fontsize=20, fontweight='bold',
        color='#00E5FF', ha='center', va='center', fontfamily='sans-serif')
ax.text(50, 88, "End-to-End Real-Time Computer Vision & Speech Synthesis Pipeline", fontsize=11,
        color='#94A3B8', ha='center', va='center', fontfamily='sans-serif')

def draw_card(ax, x, y, w, h, title, subtitle, items, border_color='#00E5FF', bg_color='#161F30'):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.8,rounding_size=2",
                                  linewidth=1.8, edgecolor=border_color, facecolor=bg_color)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - 4, title, fontsize=12, fontweight='bold', color=border_color,
            ha='center', va='top', fontfamily='sans-serif')
    if subtitle:
        ax.text(x + w/2, y + h - 8, subtitle, fontsize=8.5, color='#CBD5E1',
                ha='center', va='top', fontfamily='sans-serif')
    for idx, item in enumerate(items):
        ax.text(x + 3, y + h - 14 - idx*4.8, f"• {item}", fontsize=8.5, color='#E2E8F0',
                ha='left', va='top', fontfamily='sans-serif')

# Boxes
draw_card(ax, 3, 20, 20, 58, "1. VISION INPUT", "Webcam & MediaPipe",
          ["Live RGB Stream (30 FPS)", "Dual-Hand 3D Tracking", "21 Landmark Nodes x 2",
           "Upper Body Pose Anchor", "Bounding Box & Centroid", "Real-time Cyber HUD",
           "Lighting Invariance Filter"], border_color='#00E5FF')

draw_card(ax, 27, 20, 20, 58, "2. KINEMATIC ENGINE", "Feature Engineering",
          ["18D Feature Vector", "5 Finger Curl Ratios", "Inter-Finger Spread",
           "Elevation Zones (3)", "Two-Hand Proximity", "Wrist Pitch & Roll",
           "Dynamic Trajectory Buffer"], border_color='#00E676')

draw_card(ax, 51, 20, 21, 58, "3. RECOGNITION CORE", "Multi-Mode Ensemble",
          ["42 Ethiopian Phrases", "ASL Alphabet (A-Z)", "Amharic Fidel Shapes",
           "Numbers (1 - 10)", "Amharic Days of Week", "Cosine/DTW Similarity",
           "Confidence Thresholding"], border_color='#FFD600')

draw_card(ax, 76, 20, 21, 58, "4. MULTI-MODAL OUTPUT", "Speech & Avatar Bridge",
          ["Amharic (አማርኛ) Audio", "Afaan Oromoo TTS", "Tigrinya (ትግርኛ) Audio",
           "Somali & English TTS", "Offline SAPI + gTTS", "Speech-to-Text (am-ET)",
           "Gesture Avatar Compiler"], border_color='#B388FF')

# Connecting Arrows
def draw_arrow(ax, x1, y1, x2, y2, color='#38BDF8'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(facecolor=color, edgecolor=color, width=2.5, headwidth=9, shrink=0.05))

draw_arrow(ax, 23, 49, 27, 49, '#00E5FF')
draw_arrow(ax, 47, 49, 51, 49, '#00E676')
draw_arrow(ax, 72, 49, 76, 49, '#FFD600')

# Status Bar
stat_rect = patches.FancyBboxPatch((3, 5), 94, 9, boxstyle="round,pad=0.5,rounding_size=1.5",
                                   linewidth=1, edgecolor='#334155', facecolor='#0F172A')
ax.add_patch(stat_rect)
ax.text(12, 9.5, "⚡ LATENCY: < 45 ms", fontsize=9.5, fontweight='bold', color='#00E5FF', fontfamily='sans-serif')
ax.text(37, 9.5, "🌐 LANGUAGES: 5 Horn of Africa", fontsize=9.5, fontweight='bold', color='#00E676', fontfamily='sans-serif')
ax.text(68, 9.5, "🎯 RECOGNITION: 5 Focused Modes", fontsize=9.5, fontweight='bold', color='#FFD600', fontfamily='sans-serif')

plt.tight_layout()
plt.savefig('assets/presentation_images/architecture_diagram.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved architecture_diagram.png")
