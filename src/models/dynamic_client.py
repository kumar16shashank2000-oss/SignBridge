import json
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PYTHON_EXE = PROJECT_ROOT / ".venv_dynamic_test" / "Scripts" / "python.exe"
BRIDGE_SCRIPT = PROJECT_ROOT / "src" / "models" / "dynamic_infer_bridge.py"


def predict_dynamic_video(video_path: str, timeout: int = 25) -> Dict[str, Any]:
    """
    Execute dynamic model inference inside the isolated .venv_dynamic_test environment.
    Returns dictionary with predicted_sign, confidence, top3, and success flag.
    """
    resolved_video = Path(video_path).resolve()
    if not resolved_video.exists():
        return {
            "success": False,
            "error": f"Video file not found: {resolved_video}",
            "predicted_sign": "Error",
            "confidence": 0.0,
            "top3": [],
        }

    if not PYTHON_EXE.exists():
        return {
            "success": False,
            "error": f"Dynamic Python environment not found at: {PYTHON_EXE}",
            "predicted_sign": "Error",
            "confidence": 0.0,
            "top3": [],
        }

    cmd = [
        str(PYTHON_EXE),
        str(BRIDGE_SCRIPT),
        "--video",
        str(resolved_video),
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(PROJECT_ROOT)
        )

        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()

        if proc.returncode != 0:
            error_msg = stderr or stdout or f"Process exited with code {proc.returncode}"
            # Attempt to parse JSON error if printed
            try:
                data = json.loads(stdout)
                if "error" in data:
                    error_msg = data["error"]
            except Exception:
                pass
            return {
                "success": False,
                "error": error_msg,
                "predicted_sign": "Error",
                "confidence": 0.0,
                "top3": [],
            }

        # Parse JSON output
        result = json.loads(stdout)
        return result

    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "error": f"Dynamic inference timed out after {timeout} seconds",
            "predicted_sign": "Timeout",
            "confidence": 0.0,
            "top3": [],
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"Inference bridge error: {str(e)}",
            "predicted_sign": "Error",
            "confidence": 0.0,
            "top3": [],
        }
