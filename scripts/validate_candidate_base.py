from pathlib import Path

from ultralytics import YOLO


root = Path(__file__).resolve().parents[1]

model_path = root / "models" / "optimization" / "candidate_base.engine"
data_path = root / "configs" / "dataset.local.yaml"
output_path = root / "results" / "sensitivity"

model = YOLO(str(model_path), task="detect")

metrics = model.val(
    data=str(data_path),
    split="val",
    imgsz=640,
    batch=1,
    device="0",
    workers=0,
    plots=False,
    channels=4,
    use_simotm="RGBT",
    pairs_rgb_ir=["visible", "infrared"],
    project=str(output_path),
    name="candidate_base",
    exist_ok=True,
)

results = metrics.results_dict

print()
print("BASE_PRECISION =", float(results["metrics/precision(B)"]))
print("BASE_RECALL =", float(results["metrics/recall(B)"]))
print("BASE_MAP50 =", float(results["metrics/mAP50(B)"]))
print("BASE_MAP50_95 =", float(results["metrics/mAP50-95(B)"]))
print("BASE_INFERENCE_MS =", float(metrics.speed["inference"]))
