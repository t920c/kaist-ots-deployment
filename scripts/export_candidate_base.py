from pathlib import Path
import shutil

from ultralytics import YOLO


root = Path(__file__).resolve().parents[1]

model_path = root / "models" / "kaist_ots_best.pt"
data_path = root / "configs" / "dataset.local.yaml"
output_dir = root / "models" / "optimization"
output_dir.mkdir(parents=True, exist_ok=True)

print("MODEL =", model_path)
print("DATA =", data_path)

model = YOLO(str(model_path))

result = model.export(
    format="engine",
    imgsz=640,
    batch=1,
    device=0,
    int8=True,
    half=True,
    dynamic=False,
    simplify=True,
    data=str(data_path),
    channels=4,
    use_simotm="RGBT",
    pairs_rgb_ir=["visible", "infrared"],
)

exported_path = Path(str(result))
destination = output_dir / "candidate_base.engine"

shutil.copy2(exported_path, destination)

print("EXPORT_SOURCE =", exported_path)
print("EXPORT_SAVED =", destination)
print("SIZE_MB =", round(destination.stat().st_size / 1024 / 1024, 2))
