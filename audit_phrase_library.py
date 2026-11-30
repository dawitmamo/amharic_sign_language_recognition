"""Audit metadata and static-prototype ambiguity, NOT human recognition accuracy."""
import json
from pathlib import Path
from ethio_sign_bridge import SIGN_DATABASE, SignLanguageAIEngine
from sign_text import LANGUAGES, phrase_token


def audit():
    engine = SignLanguageAIEngine()
    rows = []
    for item in SIGN_DATABASE:
        prediction, _ = engine.predict_sign(item["features"])
        token = phrase_token(item)
        rows.append({"row": item["id"] + 1, "phrase": item["english"], "zone": item["features"][5],
                     "translations_complete": all(token.texts.get(lang) for lang in LANGUAGES),
                     "static_prototype_distinguishable": prediction == item["id"],
                     "nearest": [{"phrase": SIGN_DATABASE[index]["english"], "distance": distance}
                                 for index, distance in engine.candidates]})
    return {"scope": "Metadata and exact hand-written prototype checks, not measured signer accuracy.",
            "phrases": len(rows), "complete_translations": sum(r["translations_complete"] for r in rows),
            "need_motion_enrollment": sum(not r["static_prototype_distinguishable"] for r in rows), "rows": rows}


if __name__ == "__main__":
    report = audit()
    folder = Path(__file__).resolve().parent / "output"
    folder.mkdir(exist_ok=True)
    (folder / "phrase_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Phrase-library audit", "", report["scope"], "",
             f"{report['phrases']} phrases; {report['complete_translations']} have all five text fields; "
             f"{report['need_motion_enrollment']} need motion enrollment under the current static thresholds.", "",
             "All 42 phrase meanings can be selected for personal motion enrollment. Static uniqueness does not establish real recognition accuracy.", "",
             "| Row | Phrase | Prototype zone | Route |", "|---:|---|---:|---|"]
    for row in report["rows"]:
        route = "Handshape preview + validation" if row["static_prototype_distinguishable"] else "Enroll motion examples"
        lines.append(f"| {row['row']} | {row['phrase']} | {row['zone']} | {route} |")
    (folder / "PHRASE_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Audited {report['phrases']} phrases: {report['need_motion_enrollment']} require motion examples; output/PHRASE_AUDIT.md")
