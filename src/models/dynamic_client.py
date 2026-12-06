import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Dict, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BRIDGE_SCRIPT = PROJECT_ROOT / "src" / "models" / "dynamic_infer_bridge.py"
WINDOWS_DYNAMIC_PYTHON = PROJECT_ROOT / ".venv_dynamic_test" / "Scripts" / "python.exe"
_INFERENCE_LOCK = threading.Lock()


def _resolve_python_executable() -> Path:
    """Use an explicit runtime, the local Windows dynamic venv, or this Python."""
    configured_python = os.getenv("SIGNBRIDGE_DYNAMIC_PYTHON", "").strip()
    if configured_python:
        return Path(configured_python).expanduser()
    if os.name == "nt" and WINDOWS_DYNAMIC_PYTHON.is_file():
        return WINDOWS_DYNAMIC_PYTHON
    return Path(sys.executable).resolve()


PYTHON_EXE = _resolve_python_executable()


def _default_timeout() -> int:
    try:
        return max(1, int(os.getenv("SIGNBRIDGE_DYNAMIC_TIMEOUT_SECONDS", "120")))
    except ValueError:
        return 120


def predict_dynamic_video(video_path: str, timeout: Optional[int] = None) -> Dict[str, Any]:
    """
    Execute inference with the local Windows venv or the current Linux runtime.
    Returns dictionary with predicted_sign, confidence, top3, and success flag.
    """
    timeout = max(1, timeout if timeout is not None else _default_timeout())
    resolved_video = Path(video_path).resolve()
    if not resolved_video.exists():
        return {
            "success": False,
            "error": f"Video file not found: {resolved_video}",
            "predicted_sign": "Error",
            "confidence": 0.0,
            "top3": [],
        }

    if not PYTHON_EXE.is_file():
        return {
            "success": False,
            "error": f"Dynamic Python interpreter not found at: {PYTHON_EXE}",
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

    if not _INFERENCE_LOCK.acquire(timeout=timeout):
        return {
            "success": False,
            "error": "Another dynamic inference is still running. Please retry shortly.",
            "predicted_sign": "Busy",
            "confidence": 0.0,
            "top3": [],
        }

    try:
        process_env = os.environ.copy()
        process_env.setdefault("OMP_NUM_THREADS", "1")
        process_env.setdefault("MKL_NUM_THREADS", "1")
        process_env.setdefault("OPENBLAS_NUM_THREADS", "1")
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(PROJECT_ROOT),
            env=process_env,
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

    finally:
        _INFERENCE_LOCK.release()
