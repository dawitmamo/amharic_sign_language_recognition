import asyncio
import edge_tts
import hashlib
import os
import sys

# Import SIGN_DATABASE from ethio_sign_bridge
import ethio_sign_bridge as esb

cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tts_cache")
os.makedirs(cache_dir, exist_ok=True)

personas = {
    "Female": {"edge_am": "am-ET-MekdesNeural", "edge_en": "en-KE-AsiliaNeural", "edge_so": "so-SO-UbaxNeural", "pitch": "+0Hz", "rate": "+0%"},
    "Male": {"edge_am": "am-ET-AmehaNeural", "edge_en": "en-KE-ChilembaNeural", "edge_so": "so-SO-MuuseNeural", "pitch": "+0Hz", "rate": "+0%"},
    "Young": {"edge_am": "am-ET-MekdesNeural", "edge_en": "en-KE-AsiliaNeural", "edge_so": "so-SO-UbaxNeural", "pitch": "+26Hz", "rate": "+10%"},
    "Elder": {"edge_am": "am-ET-AmehaNeural", "edge_en": "en-KE-ChilembaNeural", "edge_so": "so-SO-MuuseNeural", "pitch": "-16Hz", "rate": "-12%"},
}

async def precache():
    print(f"Precaching natural Ethiopian neural voices for {len(esb.SIGN_DATABASE)} signs...")
    count = 0
    for sign in esb.SIGN_DATABASE:
        amh = sign["amharic"].split("(")[0].strip()
        eng = sign["english"]
        oromo = sign.get("oromo", amh)
        somali = sign.get("somali", eng)

        for p_name, cfg in personas.items():
            # 1. Amharic
            key_am = f"{p_name}_Amharic_{cfg['edge_am']}_{cfg['pitch']}_{cfg['rate']}_{hashlib.md5(amh.encode('utf-8')).hexdigest()[:12]}.mp3"
            path_am = os.path.join(cache_dir, key_am)
            if not os.path.exists(path_am):
                try:
                    c = edge_tts.Communicate(amh, cfg["edge_am"], pitch=cfg["pitch"], rate=cfg["rate"])
                    await c.save(path_am)
                    count += 1
                except Exception as e:
                    pass

            # 2. English (with East African / Ethiopian accent)
            key_en = f"{p_name}_English_{cfg['edge_en']}_{cfg['pitch']}_{cfg['rate']}_{hashlib.md5(eng.encode('utf-8')).hexdigest()[:12]}.mp3"
            path_en = os.path.join(cache_dir, key_en)
            if not os.path.exists(path_en):
                try:
                    c = edge_tts.Communicate(eng, cfg["edge_en"], pitch=cfg["pitch"], rate=cfg["rate"])
                    await c.save(path_en)
                    count += 1
                except Exception as e:
                    pass

    print(f"Precached {count} audio files into tts_cache/ successfully!")

if __name__ == "__main__":
    asyncio.run(precache())
