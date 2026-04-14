#!/usr/bin/env python3
# =========================================================
# Model   22: Vitamin D Deficiency Screener
# Domain : Health & Medicine
# File   : vitamin_d_deficiency_screener.onnx
# Output : vit_d_risk_score
# =========================================================
# Screens for vitamin D deficiency risk from sun exposure, diet, and demographic factors.
#
# Input features (shape [1, 5]):
#   [0] sun_exposure_inv               — 1 - sun_hours_per_day/4
#   [1] dairy_fish_intake_inv          — 1 - servings/day/3
#   [2] dark_skin                      — Darker skin tone increases risk 0–1
#   [3] indoor_occupation              — Works indoors 0 or 1
#   [4] age_norm                       — Age / 80
#
# Score < 0.5 → LIKELY SUFFICIENT ✅
# Score ≥ 0.5 → LIKELY DEFICIENT ⚠️
#
# Run : py run_vitamin_d_deficiency_screener.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vitamin_d_deficiency_screener.onnx")

print(f"\nLoading vitamin_d_deficiency_screener.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "LIKELY DEFICIENT ⚠️" if score >= 0.5 else "LIKELY SUFFICIENT ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Vitamin D Deficiency Screener — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Outdoor worker sunny climate", "values": [0.0, 0.3, 0.3, 0.0, 0.3], "expected": "SUFFICIENT"},
    {"label": "Indoor worker dark skin winter", "values": [0.9, 0.9, 0.9, 1.0, 0.5], "expected": "DEFICIENT"},
    {"label": "Moderate risk", "values": [0.5, 0.6, 0.5, 1.0, 0.3], "expected": "DEFICIENT"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: sun_exposure_inv, dairy_fish_intake_inv, dark_skin, indoor_occupation, age_norm\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
