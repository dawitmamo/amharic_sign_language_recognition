import re, ast, numpy as np, joblib
from collections import Counter

with open('ethio_sign_bridge.py', 'r', encoding='utf-8') as f:
    src = f.read()

m = re.search(r'US_ENGLISH_PHRASES_DB\s*=\s*(\[.*?\n\])', src, re.DOTALL)
DB = ast.literal_eval(m.group(1))

d = joblib.load('pretrained_60_english_phrases_model.pkl')
clf = d['model']

weights = np.array([1.2, 1.4, 1.4, 1.3, 1.2, 2.4, 3.0, 1.6, 0.1, 1.2], dtype=np.float32)

print('=== Per-class: kinematic self-similarity margin ===')
print('margin = best_sim(self) - best_sim(next closest)')
print()
low_margin = []
for item in DB:
    feat = np.array(item['features'], dtype=np.float32)
    sims = []
    for other in DB:
        proto = np.array(other['features'], dtype=np.float32)
        diff = np.abs(feat - proto) * weights
        dist = float(np.sum(diff) / np.sum(weights))
        sim = max(0.0, 1.0 - dist * 1.45)
        sims.append((sim, other['id'], other['phrase']))
    sims.sort(reverse=True)
    best_sim = sims[0][0]; second_sim = sims[1][0]
    margin = best_sim - second_sim
    pid = item['id']
    phrase = item['phrase'][:40]
    second_phrase = sims[1][2][:35]
    marker = ' <<<AMBIGUOUS' if margin < 0.10 else ''
    print(f"  id={pid:2d} margin={margin:.3f} 2nd={sims[1][1]:2d}[{second_phrase}]{marker}")
    if margin < 0.10:
        low_margin.append(pid)

print()
print(f"Ambiguous IDs (margin<0.10): {low_margin}")

# What do the duplicate feature vectors look like?
print()
print('=== Phrase feature vectors grouped by (two_hands, zone, fingers) ===')
groups = {}
for item in DB:
    f = item['features']
    # Discretize: fingers=tuple of binary values, zone, two_hands
    fingers_bin = tuple(1 if x > 0.5 else 0 for x in f[:5])
    zone = round(f[5], 1)
    two_hands = 1 if f[6] > 0.5 else 0
    key = (two_hands, zone, fingers_bin)
    groups.setdefault(key, []).append(item['id'])

print("Groups with >1 phrase sharing same 3-key signature:")
for key, ids in sorted(groups.items(), key=lambda x: -len(x[1])):
    if len(ids) > 1:
        phrases = [DB[i]['phrase'][:35] for i in ids]
        print(f"  {key} -> {ids}: {phrases}")
