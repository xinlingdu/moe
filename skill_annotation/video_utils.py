
from __future__ import annotations
from pathlib import Path
from typing import Dict, List

def _import_cv2():
    try:
        import cv2
        return cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV (cv2) is required for real video processing. Install opencv-python, or use --mode dry_run --vlm_mode mock without a real video.") from exc

def get_video_metadata(video_path: str | Path) -> Dict[str, float | int]:
    cv2 = _import_cv2(); path = Path(video_path)
    if not path.exists(): raise FileNotFoundError(f"Video path does not exist: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise RuntimeError(f"Failed to open video with OpenCV: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0); total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0); cap.release()
    if fps <= 0 or total_frames <= 0: raise RuntimeError(f"Invalid video metadata: fps={fps}, total_frames={total_frames}, path={path}")
    return {"fps": fps, "total_frames": total_frames, "duration": total_frames / fps}

def sample_video_frames(video_path: str | Path, output_dir: str | Path, sample_fps: float = 2.0) -> List[str]:
    cv2 = _import_cv2(); path = Path(video_path); out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    meta = get_video_metadata(path); stride = max(int(round(float(meta["fps"]) / sample_fps)), 1)
    cap = cv2.VideoCapture(str(path)); saved=[]; frame_idx=0
    while True:
        ok, frame = cap.read()
        if not ok: break
        if frame_idx % stride == 0:
            p = out / f"frame_{frame_idx:06d}.jpg"; cv2.imwrite(str(p), frame); saved.append(str(p))
        frame_idx += 1
    cap.release()
    if not saved: raise RuntimeError(f"No frames sampled from video: {path}")
    return saved

def frame_idx_to_time(frame_idx: int, fps: float) -> float:
    if fps <= 0: raise ValueError("fps must be positive")
    return float(frame_idx) / float(fps)

def time_to_frame_idx(time_sec: float, fps: float) -> int:
    if fps <= 0: raise ValueError("fps must be positive")
    return max(int(round(float(time_sec) * float(fps))), 0)

def mock_video_metadata() -> Dict[str, float | int]:
    return {"fps": 30.0, "total_frames": 240, "duration": 8.0}
