import argparse
import json
import os
import sys
import traceback
from pathlib import Path

# Ensure PyTorch CPU backend is used for Keras 3
os.environ["KERAS_BACKEND"] = "torch"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

def sample_video_frames(video_path: str, target_len: int = 16, target_size: tuple = (224, 224)):
    """Sample exactly 16 RGB frames resized to 224x224 from a video file."""
    import cv2
    import numpy as np

    resolved_path = str(Path(video_path).resolve())
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Video file does not exist: {resolved_path}")

    cap = cv2.VideoCapture(resolved_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {resolved_path}")

    total = 0
    try:
        while True:
            ret, _frame = cap.read()
            if not ret:
                break
            total += 1
    finally:
        cap.release()
    del _frame

    if total == 0:
        raise ValueError(f"No valid frames extracted from: {resolved_path}")

    if total >= target_len:
        indices = np.round(np.linspace(0, total - 1, target_len)).astype(int)
        selected_indices = set(indices.tolist())
    else:
        selected_indices = set(range(total))

    cap = cv2.VideoCapture(resolved_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not reopen video file: {resolved_path}")

    sampled = []
    try:
        frame_index = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_index in selected_indices:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(
                    frame_rgb,
                    (target_size[1], target_size[0]),
                    interpolation=cv2.INTER_AREA,
                )
                sampled.append(resized)
            frame_index += 1
    finally:
        cap.release()

    if not sampled:
        raise ValueError(f"No valid frames extracted from: {resolved_path}")

    while len(sampled) < target_len:
        sampled.append(sampled[-1].copy())

    return np.array(sampled, dtype=np.float32)


def run_inference(video_path: str, model_path: str, mapping_path: str):
    """Run model prediction on a video path and return dictionary result."""
    import cv2
    import keras
    import numpy as np
    import torch

    print(
        "SIGNBRIDGE_IMPORTS "
        + json.dumps(
            {
                "python": sys.executable,
                "keras": keras.__version__,
                "torch": torch.__version__,
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                "keras_backend": os.environ.get("KERAS_BACKEND"),
            },
            sort_keys=True,
        ),
        file=sys.stderr,
        flush=True,
    )

    resolved_model = str(Path(model_path).resolve())
    resolved_mapping = str(Path(mapping_path).resolve())

    if not os.path.exists(resolved_model):
        raise FileNotFoundError(f"Model file not found: {resolved_model}")
    if not os.path.exists(resolved_mapping):
        raise FileNotFoundError(f"Class mapping not found: {resolved_mapping}")

    with open(resolved_mapping, "r", encoding="utf-8") as f:
        class_mapping = json.load(f)

    model = keras.models.load_model(resolved_model)
    input_tensor = sample_video_frames(video_path, target_len=16, target_size=(224, 224))
    batch_input = np.expand_dims(input_tensor, axis=0)

    preds = model.predict(batch_input, verbose=0)[0]
    preds = np.asarray(preds)

    top_idx = int(np.argmax(preds))
    top_label = class_mapping.get(str(top_idx), "Unknown")
    confidence = float(preds[top_idx])

    order = np.argsort(preds)[::-1][:5]
    top3 = []
    for rank_idx in order[:3]:
        lbl = class_mapping.get(str(rank_idx), "Unknown")
        top3.append({
            "sign": lbl,
            "confidence": float(preds[rank_idx])
        })

    top5 = []
    for rank_idx in order[:5]:
        lbl = class_mapping.get(str(rank_idx), "Unknown")
        top5.append({
            "sign": lbl,
            "confidence": float(preds[rank_idx])
        })

    return {
        "success": True,
        "predicted_sign": top_label,
        "confidence": confidence,
        "top3": top3,
        "top5": top5,
    }


def main():
    parser = argparse.ArgumentParser(description="Standalone Dynamic Sign Recognition Bridge")
    parser.add_argument("--video", required=True, help="Absolute or relative path to video file")
    parser.add_argument("--model", default="", help="Path to dynamic_model.keras")
    parser.add_argument("--mapping", default="", help="Path to class_mapping.json")

    args = parser.parse_args()

    print(
        "SIGNBRIDGE_RUNTIME "
        + json.dumps(
            {
                "python": sys.executable,
                "cwd": str(Path.cwd()),
                "pythonhome": os.environ.get("PYTHONHOME"),
                "pythonpath": os.environ.get("PYTHONPATH"),
                "keras_backend": os.environ.get("KERAS_BACKEND"),
            },
            sort_keys=True,
        ),
        file=sys.stderr,
        flush=True,
    )

    project_root = Path(__file__).resolve().parents[2]
    model_path = args.model if args.model else str(project_root / "models" / "dynamic" / "dynamic_model.keras")
    mapping_path = args.mapping if args.mapping else str(project_root / "models" / "dynamic" / "class_mapping.json")

    try:
        result = run_inference(args.video, model_path, mapping_path)
        print(json.dumps(result))
        sys.exit(0)
    except Exception as e:
        error_traceback = traceback.format_exc()
        print("SIGNBRIDGE_TRACEBACK " + error_traceback, file=sys.stderr, flush=True)
        err_res = {
            "success": False,
            "error": str(e),
            "traceback": error_traceback,
            "python": sys.executable,
        }
        print(json.dumps(err_res))
        sys.exit(1)


if __name__ == "__main__":
    main()
