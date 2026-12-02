from __future__ import annotations

import csv
import gc
import json
import statistics
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "configs" / "dataset.local.yaml"
RESULT_DIR = ROOT / "results" / "optimized_verification"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    (
        "TensorRT_FP16",
        ROOT / "models" / "kaist_ots_fp16.engine",
    ),
    (
        "Early_Mixed",
        ROOT
        / "models"
        / "optimization"
        / "candidate_early_fp16.engine",
    ),
]

REPEATS = 3

rows = []

for label, model_path in MODELS:
    for repeat in range(1, REPEATS + 1):
        print()
        print("=" * 72)
        print(label, "REPEAT", repeat)
        print("=" * 72)

        model = YOLO(
            str(model_path),
            task="detect",
        )

        metrics = model.val(
            data=str(DATA_PATH),
            split="val",
            imgsz=640,
            batch=1,
            device="0",
            workers=0,
            plots=False,
            channels=4,
            use_simotm="RGBT",
            pairs_rgb_ir=["visible", "infrared"],
            project=str(RESULT_DIR / "runs"),
            name=f"{label.lower()}_{repeat}",
            exist_ok=True,
        )

        results = metrics.results_dict
        inference_ms = float(metrics.speed["inference"])

        row = {
            "model": label,
            "repeat": repeat,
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

        del model
        del metrics
        gc.collect()
        torch.cuda.empty_cache()

csv_path = RESULT_DIR / "repeat_results.csv"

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

summaries = []

for label, _ in MODELS:
    selected = [
        row for row in rows
        if row["model"] == label
    ]

    summary = {
        "model": label,
        "size_mb": selected[0]["size_mb"],
        "map50": statistics.mean(
            row["map50"] for row in selected
        ),
        "map50_95": statistics.mean(
            row["map50_95"] for row in selected
        ),
        "precision": statistics.mean(
            row["precision"] for row in selected
        ),
        "recall": statistics.mean(
            row["recall"] for row in selected
        ),
        "inference_ms_mean": statistics.mean(
            row["inference_ms"] for row in selected
        ),
        "inference_ms_stdev": statistics.pstdev(
            row["inference_ms"] for row in selected
        ),
    }

    summary["fps_from_mean"] = (
        1000.0 / summary["inference_ms_mean"]
    )

    summaries.append(summary)

json_path = RESULT_DIR / "summary.json"

json_path.write_text(
    json.dumps(
        summaries,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("=" * 72)
print("FINAL VERIFICATION SUMMARY")
print("=" * 72)

for summary in summaries:
    print()
    print("MODEL =", summary["model"])
    print("SIZE_MB =", summary["size_mb"])
    print("MAP50 =", summary["map50"])
    print("MAP50_95 =", summary["map50_95"])
    print("PRECISION =", summary["precision"])
    print("RECALL =", summary["recall"])
    print(
        "INFERENCE_MS_MEAN =",
        summary["inference_ms_mean"],
    )
    print(
        "INFERENCE_MS_STDEV =",
        summary["inference_ms_stdev"],
    )
    print(
        "FPS =",
        summary["fps_from_mean"],
    )

print()
print("CSV =", csv_path)
print("JSON =", json_path)
