from __future__ import annotations

import csv
import json
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "configs" / "dataset.local.yaml"
RESULT_DIR = ROOT / "results" / "final_test"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    (
        "TensorRT_FP16",
        ROOT / "models" / "kaist_ots_fp16.engine",
    ),
    (
        "Early_Mixed_Optimized",
        ROOT
        / "models"
        / "optimization"
        / "candidate_early_fp16.engine",
    ),
]

rows = []

for label, model_path in MODELS:
    print()
    print("=" * 72)
    print("TEST:", label)
    print("=" * 72)

    model = YOLO(
        str(model_path),
        task="detect",
    )

    metrics = model.val(
        data=str(DATA_PATH),
        split="test",
        imgsz=640,
        batch=1,
        device="0",
        workers=0,
        plots=False,
        channels=4,
        use_simotm="RGBT",
        pairs_rgb_ir=["visible", "infrared"],
        project=str(RESULT_DIR / "runs"),
        name=label.lower(),
        exist_ok=True,
    )

    results = metrics.results_dict
    inference_ms = float(metrics.speed["inference"])

    row = {
        "model": label,
        "images": 395,
        "size_mb": round(
            model_path.stat().st_size / 1024 / 1024,
            3,
        ),
        "precision": float(
            results["metrics/precision(B)"]
        ),
        "recall": float(
            results["metrics/recall(B)"]
        ),
        "map50": float(
            results["metrics/mAP50(B)"]
        ),
        "map50_95": float(
            results["metrics/mAP50-95(B)"]
        ),
        "preprocess_ms": float(
            metrics.speed["preprocess"]
        ),
        "inference_ms": inference_ms,
        "postprocess_ms": float(
            metrics.speed["postprocess"]
        ),
        "fps": 1000.0 / inference_ms,
    }

    rows.append(row)

csv_path = RESULT_DIR / "test_comparison.csv"
json_path = RESULT_DIR / "test_comparison.json"

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8-sig",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys(),
    )
    writer.writeheader()
    writer.writerows(rows)

json_path.write_text(
    json.dumps(
        rows,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("=" * 72)
print("FINAL TEST RESULTS")
print("=" * 72)

for row in rows:
    print()
    print("MODEL =", row["model"])
    print("PRECISION =", row["precision"])
    print("RECALL =", row["recall"])
    print("MAP50 =", row["map50"])
    print("MAP50_95 =", row["map50_95"])
    print("INFERENCE_MS =", row["inference_ms"])
    print("FPS =", row["fps"])
    print("SIZE_MB =", row["size_mb"])

print()
print("CSV =", csv_path)
print("JSON =", json_path)
