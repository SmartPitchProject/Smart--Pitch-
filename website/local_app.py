from __future__ import annotations

import json
import os
import re
import shutil
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "smartpitch_local_data"
UPLOAD_ROOT = DATA_ROOT / "uploads"
RESULTS_ROOT = DATA_ROOT / "results"
INDEX_FILE = WEB_DIR / "index.html"
MAX_UPLOAD_BYTES = 2_000_000_000
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

for folder in (UPLOAD_ROOT, RESULTS_ROOT):
    folder.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Smart Pitch Local", version="1.0.0")
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
# One analysis at a time: the engine uses module-level settings and the laptop
# has limited GPU memory. A single worker prevents overlapping model runs.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="smartpitch")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def update_job(job_id: str, **changes: Any) -> None:
    with _jobs_lock:
        record = dict(_jobs.get(job_id) or {})
        record.update(changes)
        record["updated_at"] = utc_now()
        _jobs[job_id] = record


def run_analysis(job_id: str, input_path: str, config: dict[str, Any]) -> None:
    import time
    started = utc_now()
    output_dir = RESULTS_ROOT / job_id
    output_dir.mkdir(parents=True, exist_ok=True)
    clock = time.monotonic()

    def progress(processed: int, total: int) -> None:
        percent = 0 if total <= 0 else int(round(processed * 100 / total))
        update_job(
            job_id,
            status="running",
            stage="detect_track",
            progress=min(88, 8 + int(percent * 0.80)),
            current_frame=int(processed),
            total_frames=int(total),
            elapsed_seconds=round(time.monotonic() - clock, 1),
            message=f"Detecting and tracking players: {processed}/{total} frames.",
        )

    try:
        update_job(
            job_id,
            status="running",
            stage="initializing",
            progress=1,
            message="Loading the original Smart Pitch analysis engine on this laptop.",
            started_at=started,
        )
        import colab_engine

        update_job(
            job_id,
            stage="detect_track",
            progress=5,
            message="Running YOLO, DeepSORT, team assignment and jersey OCR locally. CPU mode may take time.",
        )
        result = colab_engine.run_colab_pipeline(
            video=input_path,
            corners=config["corners"],
            size=(float(config["field_length"]), float(config["field_width"])),
            output_dir=str(output_dir),
            seconds=int(config["seconds"]),
            stride=int(config["stride"]),
            model=str(config["model"]),
            confidence=float(config["confidence"]),
            jersey_ocr=True,
            ocr_min_height=55,
            tile=1280,
            progress_callback=progress,
        )
        update_job(
            job_id,
            stage="finalizing",
            progress=94,
            message="Preparing match metrics, annotated video and downloadable reports.",
        )
        summary = json.loads(result["summary"].head(25).to_json(orient="records"))
        cz = result.get("controlzone")
        territory = None
        if cz:
            territory = {
                "team_a_pct": round(float(cz["territory"][0]) * 100, 1),
                "team_b_pct": round(float(cz["territory"][1]) * 100, 1),
            }
        artifact_paths = {
            "annotated_video": result.get("video"),
            "report_pdf": result.get("pdf"),
            "player_metrics_csv": result.get("csv"),
            "tracking_log_csv": result.get("log"),
            "database": result.get("db"),
            "team_a_heatmap": result.get("team_a_heatmap"),
            "team_b_heatmap": result.get("team_b_heatmap"),
            "controlzone_map": result.get("controlzone_image"),
            "territory_timeline": result.get("timeline"),
            "results_zip": result.get("zip"),
        }
        available: dict[str, str] = {}
        for key, value in artifact_paths.items():
            if value and Path(value).is_file():
                available[key] = Path(value).name

        update_job(
            job_id,
            status="completed",
            stage="completed",
            progress=100,
            message="Analysis completed successfully on this laptop.",
            completed_at=utc_now(),
            metrics={
                "players": int(result["players"]),
                "raw_ids": int(result["raw_ids"]),
                "avg_players_per_frame": round(float(result["avg_per_frame"]), 1),
                "peak_players_per_frame": int(result["peak_players_now"]),
                "median_track_life_seconds": round(float(result["quality"]["median_life"]), 1),
                "analyzed_frames": int(result["frames"]),
                "analysis_seconds": round(float(result["duration"]), 1),
                "field_length": float(result["field_length"]),
                "field_width": float(result["field_width"]),
                "territory": territory,
            },
            player_table=summary,
            artifacts=available,
        )
    except Exception as exc:
        trace = traceback.format_exc()
        update_job(
            job_id,
            status="failed",
            stage="failed",
            progress=0,
            message="Analysis failed. Review the local error details.",
            error=f"{type(exc).__name__}: {exc}",
            error_trace=trace[-5000:],
            completed_at=utc_now(),
        )
        print(trace, flush=True)
    finally:
        try:
            Path(input_path).unlink(missing_ok=True)
        except Exception:
            pass


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    if not INDEX_FILE.is_file():
        raise HTTPException(status_code=500, detail="website/index.html was not found.")
    return HTMLResponse(INDEX_FILE.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "smart-pitch-local",
        "gpu_jobs": "local_cpu_or_compatible_gpu",
        "access_key_configured": False,
    }


@app.post("/api/analyze")
async def create_analysis(
    video: UploadFile = File(...),
    corners: str = Form(...),
    field_length: float = Form(105.0),
    field_width: float = Form(68.0),
    seconds: int = Form(60),
    stride: int = Form(2),
    model: str = Form("yolov8m.pt"),
    confidence: float = Form(0.25),
) -> dict[str, str]:
    extension = Path(video.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Upload an MP4, MOV, AVI or MKV video.")
    if not 40 <= field_length <= 130 or not 25 <= field_width <= 90:
        raise HTTPException(status_code=400, detail="Invalid pitch dimensions.")
    if not 10 <= seconds <= 120 or stride not in {1, 2, 3, 4, 5}:
        raise HTTPException(status_code=400, detail="Invalid analysis duration or frame stride.")
    if model not in {"yolov8m.pt", "yolov8n.pt"} or not 0.1 <= confidence <= 0.9:
        raise HTTPException(status_code=400, detail="Invalid detector settings.")
    try:
        selected_corners = json.loads(corners)
        if (
            not isinstance(selected_corners, list)
            or len(selected_corners) != 4
            or any(not isinstance(point, list) or len(point) != 2 for point in selected_corners)
        ):
            raise ValueError
        selected_corners = [[float(point[0]), float(point[1])] for point in selected_corners]
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Select exactly four valid pitch corners.") from exc

    job_id = uuid.uuid4().hex
    upload_dir = UPLOAD_ROOT / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / ("match" + extension)
    uploaded_bytes = 0
    try:
        with target.open("wb") as destination:
            while True:
                chunk = await video.read(8 * 1024 * 1024)
                if not chunk:
                    break
                uploaded_bytes += len(chunk)
                if uploaded_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the 2 GB upload limit.")
                destination.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        await video.close()

    if uploaded_bytes < 1024:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded video is empty or invalid.")

    config = {
        "corners": selected_corners,
        "field_length": float(field_length),
        "field_width": float(field_width),
        "seconds": int(seconds),
        "stride": int(stride),
        "model": model,
        "confidence": float(confidence),
    }
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "message": "Video uploaded. Waiting for the local analysis worker.",
            "filename": video.filename or target.name,
            "file_size_bytes": uploaded_bytes,
            "config": config,
            "created_at": utc_now(),
            "updated_at": utc_now(),
        }
    _executor.submit(run_analysis, job_id, str(target), config)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    with _jobs_lock:
        record = _jobs.get(job_id)
        if not record:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(record)


@app.get("/api/jobs/{job_id}/files/{filename}")
def get_job_file(job_id: str, filename: str) -> FileResponse:
    if not re.fullmatch(r"[a-f0-9]{32}", job_id) or Path(filename).name != filename:
        raise HTTPException(status_code=404, detail="File not found.")
    with _jobs_lock:
        record = _jobs.get(job_id)
        if not record or record.get("status") != "completed":
            raise HTTPException(status_code=404, detail="File is not ready.")
        allowed_files = set((record.get("artifacts") or {}).values())
    if filename not in allowed_files:
        raise HTTPException(status_code=404, detail="File not found.")
    path = RESULTS_ROOT / job_id / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(path, filename=filename)
