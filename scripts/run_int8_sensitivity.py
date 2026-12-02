from __future__ import annotations

import csv
import gc
import json
import os
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

MODEL_PATH = ROOT / "models" / "kaist_ots_best.pt"
DATA_PATH = ROOT / "configs" / "dataset.local.yaml"
ENGINE_DIR = ROOT / "models" / "optimization"
RESULT_DIR = ROOT / "results" / "sensitivity"

ENGINE_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

FP16_REFERENCE_MAP50 = 0.9179042726388109
FP16_REFERENCE_MAP50_95 = 0.545867520576897

BASE = {
    0, 1, 2, 3,
    11, 12, 13,
    *range(24, 39),
}

EARLY = {
    4, 5, 6,
    14, 15, 16,
}

MIDDLE = {
    7, 8,
    17, 18,
}

LATE = {
    9, 10,
    19, 20,
}

FUSION = {
    21, 22, 23,
}

CONFIGS = [
    ("candidate_base", BASE),
    ("candidate_early_fp16", BASE | EARLY),
    ("candidate_middle_fp16", BASE | MIDDLE),
    ("candidate_late_fp16", BASE | LATE),
    ("candidate_fusion_fp16", BASE | FUSION),
    ("candidate_early_middle_fp16", BASE | EARLY | MIDDLE),
    ("candidate_middle_late_fp16", BASE | MIDDLE | LATE),
    (
        "candidate_all_backbone_fp16",
        BASE | set(range(4, 24)),
    ),
]

FIELDNAMES = [
    "candidate",
    "fp16_indices",
    "size_mb",
    "precision",
    "recall",
    "map50",
    "map50_95",
    "map50_drop_points",
    "map50_95_drop_points",
    "preprocess_ms",
    "inference_ms",
    "postprocess_ms",
    "fps",
    "export_seconds",
]

rows = []
errors = []

for number, (name, indices) in enumerate(CONFIGS, start=1):
    print()
    print("=" * 78)
    print(f"[{number}/{len(CONFIGS)}] {name}")
    print("=" * 78)

    engine_path = ENGINE_DIR / f"{name}.engine"
    export_seconds = 0.0

    try:
        if name == "candidate_base" and engine_path.is_file():
            print("使用已存在的 candidate_base.engine")
        else:
            indices_text = ",".join(
                str(index) for index in sorted(indices)
            )
            os.environ["RGBT_FP16_INDICES"] = indices_text

            print("FP16_INDICES =", indices_text)

            start_export = time.perf_counter()

            export_model = YOLO(str(MODEL_PATH))

            exported = export_model.export(
                format="engine",
                imgsz=640,
                batch=1,
                device=0,
                int8=True,
                half=True,
                dynamic=False,
                simplify=True,
                data=str(DATA_PATH),
                channels=4,
                use_simotm="RGBT",
                pairs_rgb_ir=["visible", "infrared"],
            )

            export_seconds = time.perf_counter() - start_export

            exported_path = Path(str(exported))
            shutil.copy2(exported_path, engine_path)

            del export_model
            gc.collect()
            torch.cuda.empty_cache()

        print("驗證模型：", engine_path)

        validation_model = YOLO(
            str(engine_path),
            task="detect",
        )

        metrics = validation_model.val(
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
            name=name,
            exist_ok=True,
        )

        results = metrics.results_dict
        inference_ms = float(metrics.speed["inference"])

        row = {
            "candidate": name,
            "fp16_indices": ",".join(
                str(index) for index in sorted(indices)
            ),
            "size_mb": round(
                engine_path.stat().st_size / 1024 / 1024,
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
            "map50_drop_points": (
                FP16_REFERENCE_MAP50
                - float(results["metrics/mAP50(B)"])
            ) * 100.0,
            "map50_95_drop_points": (
                FP16_REFERENCE_MAP50_95
                - float(results["metrics/mAP50-95(B)"])
            ) * 100.0,
            "preprocess_ms": float(
                metrics.speed["preprocess"]
            ),
            "inference_ms": inference_ms,
            "postprocess_ms": float(
                metrics.speed["postprocess"]
            ),
            "fps": 1000.0 / inference_ms,
            "export_seconds": export_seconds,
        }

        rows.append(row)

        with (
            RESULT_DIR / "sensitivity_results.csv"
        ).open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=FIELDNAMES,
            )
            writer.writeheader()
            writer.writerows(rows)

        (
            RESULT_DIR / "sensitivity_results.json"
        ).write_text(
            json.dumps(
                rows,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print()
        print("RESULT_CANDIDATE =", name)
        print("RESULT_MAP50 =", row["map50"])
        print("RESULT_MAP50_95 =", row["map50_95"])
        print(
            "RESULT_MAP50_DROP_POINTS =",
            row["map50_drop_points"],
        )
        print("RESULT_INFERENCE_MS =", inference_ms)
        print("RESULT_SIZE_MB =", row["size_mb"])

        del validation_model
        del metrics
        gc.collect()
        torch.cuda.empty_cache()

    except Exception as error:
        error_record = {
            "candidate": name,
            "error": repr(error),
        }
        errors.append(error_record)

        print()
        print("CANDIDATE_FAILED =", name)
        print("ERROR =", repr(error))

        (
            RESULT_DIR / "errors.json"
        ).write_text(
            json.dumps(
                errors,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        gc.collect()
        torch.cuda.empty_cache()

ranking = sorted(
    rows,
    key=lambda item: (
        item["map50"],
        item["map50_95"],
    ),
    reverse=True,
)

with (
    RESULT_DIR / "sensitivity_ranking.csv"
).open(
    "w",
    newline="",
    encoding="utf-8-sig",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=FIELDNAMES,
    )
    writer.writeheader()
    writer.writerows(ranking)

print()
print("=" * 78)
print("SENSITIVITY TEST COMPLETED")
print("=" * 78)

for rank, row in enumerate(ranking, start=1):
    print(
        rank,
        row["candidate"],
        "mAP50=",
        round(row["map50"], 6),
        "drop=",
        round(row["map50_drop_points"], 3),
        "size=",
        row["size_mb"],
        "inference=",
        round(row["inference_ms"], 3),
    )

print()
print(
    "RESULT_FILE =",
    RESULT_DIR / "sensitivity_ranking.csv",
)
