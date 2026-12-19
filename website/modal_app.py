from __future__ import annotations

import json
import os
import re
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
UPLOAD_ROOT = "/uploads"
RESULTS_ROOT = "/results"
MAX_UPLOAD_BYTES = 2_000_000_000
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

app = modal.App("smart-pitch-web")
upload_volume = modal.Volume.from_name("smart-pitch-uploads", create_if_missing=True)
results_volume = modal.Volume.from_name("smart-pitch-results", create_if_missing=True)
jobs = modal.Dict.from_name("smart-pitch-job-state", create_if_missing=True)

api_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi==0.115.12", "python-multipart==0.0.20")
    .add_local_file(str(ROOT / "website" / "index.html"), "/root/index.html")
)

engine_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "numpy==1.26.4",
        "pandas==2.2.3",
        "opencv-python-headless==4.11.0.86",
        "ultralytics-opencv-headless==8.4.246",
        "torch==2.5.1",
        "torchvision==0.20.1",
        "scikit-learn>=1.3",
        "matplotlib>=3.7",
        "Pillow>=9.0",
        "scipy>=1.10",
        "tqdm>=4.66",
        "imageio-ffmpeg>=0.5.1",
        "python-bidi>=0.4.2",
        "PyYAML>=6.0",
        "scikit-image>=0.21",
        "Shapely>=2.0",
        "pyclipper>=1.3.0",
        "deep-sort-realtime==1.3.2",
        "easyocr==1.7.2",
    )
    .add_local_file(str(ROOT / "colab_engine.py"), "/root/colab_engine.py")
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def update_job(job_id: str, **changes: Any) -> None:
    try:
        record = dict(jobs.get(job_id) or {})
        record.update(changes)
        record["updated_at"] = utc_now()
        jobs[job_id] = record
    except Exception as exc:
        print(f"Could not update job state for {job_id}: {exc}")


@app.function(
    image=engine_image,
    gpu="A10G",
    cpu=8,
    memory=32768,
    timeout=60 * 60,
    max_containers=1,
    scaledown_window=120,
    volumes={UPLOAD_ROOT: upload_volume, RESULTS_ROOT: results_volume},
)
def analysis_worker(job_id: str, input_path: str, config: dict[str, Any]) -> None:
    started = utc_now()
    output_dir = f"{RESULTS_ROOT}/{job_id}"

    def progress(processed: int, total: int) -> None:
        percent = 0 if total <= 0 else int(round(processed * 100 / total))
        update_job(
            job_id,
            status="running",
            stage="detect_track",
            progress=min(88, 8 + int(percent * 0.80)),
            current_frame=int(processed),
            total_frames=int(total),
            elapsed_seconds=round(worker_time.monotonic() - analysis_clock, 1),
            message=f"Detecting and tracking players: {processed}/{total} frames.",
        )

    try:
        upload_volume.reload()
        results_volume.reload()
        os.makedirs(output_dir, exist_ok=True)
        update_job(
            job_id,
            status="running",
            stage="initializing",
            progress=1,
            message="Loading the original Smart Pitch analysis engine.",
            started_at=started,
        )
        import colab_engine
        import time as worker_time
        analysis_clock = worker_time.monotonic()
        update_job(
            job_id,
            stage="detect_track",
            progress=5,
            message="Running YOLOv8m, DeepSORT, team assignment and jersey OCR on GPU.",
        )
        result = colab_engine.run_colab_pipeline(
            video=input_path,
            corners=config["corners"],
            size=(float(config["field_length"]), float(config["field_width"])),
            output_dir=output_dir,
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
            message="Preparing match metrics, video and downloadable reports.",
        )

        summary = json.loads(result["summary"].head(25).to_json(orient="records"))
        cz = result.get("controlzone")
        territory = None
        if cz:
            territory = {
                "team_a_pct": round(float(cz["territory"][0]) * 100, 1),
                "team_b_pct": round(float(cz["territory"][1]) * 100, 1),
            }

        artifact_names = {
            "annotated_video": "annotated.mp4",
            "report_pdf": "report.pdf",
            "player_metrics_csv": "player_metrics.csv",
            "tracking_log_csv": "tracking_log.csv",
            "database": "smartpitch.db",
            "team_a_heatmap": "team_a_heatmap.png",
            "team_b_heatmap": "team_b_heatmap.png",
            "controlzone_map": "controlzone.png",
            "territory_timeline": "territory_timeline.png",
            "results_zip": "Smart_Pitch_Colab_Results.zip",
        }
        available = {}
        for key, filename in artifact_names.items():
            path = os.path.join(output_dir, filename)
            if os.path.isfile(path):
                available[key] = filename

        results_volume.commit()
        update_job(
            job_id,
            status="completed",
            stage="completed",
            progress=100,
            message="Analysis completed successfully.",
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
        error_text = f"{type(exc).__name__}: {exc}"
        print(traceback.format_exc())
        update_job(
            job_id,
            status="failed",
            stage="failed",
            progress=0,
            message="Analysis failed. Review the error details and try again.",
            error=error_text,
            error_trace=traceback.format_exc()[-5000:],
            completed_at=utc_now(),
        )
        raise


from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

web_app = FastAPI(title="Smart Pitch", version="1.0.0")


def authorize(request: Request) -> None:
    expected = os.environ.get("SMARTPITCH_ACCESS_TOKEN", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="Workspace access key is not configured.")
    if request.headers.get("x-smartpitch-key", "") != expected:
        raise HTTPException(status_code=401, detail="Invalid access key.")


@web_app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    html = Path("/root/index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@web_app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "smart-pitch",
        "gpu_jobs": "enabled",
        "access_key_configured": bool(os.environ.get("SMARTPITCH_ACCESS_TOKEN", "").strip()),
    }


@web_app.post("/api/analyze")
async def create_analysis(
    request: Request,
    video: UploadFile = File(...),
    corners: str = Form(...),
    field_length: float = Form(105.0),
    field_width: float = Form(68.0),
    seconds: int = Form(60),
    stride: int = Form(2),
    model: str = Form("yolov8m.pt"),
    confidence: float = Form(0.25),
) -> JSONResponse:
    authorize(request)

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
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="The four pitch corners are not valid JSON.") from exc
    if (
        not isinstance(selected_corners, list)
        or len(selected_corners) != 4
        or any(not isinstance(point, list) or len(point) != 2 for point in selected_corners)
    ):
        raise HTTPException(status_code=400, detail="Select exactly four pitch corners.")
    try:
        selected_corners = [[float(point[0]), float(point[1])] for point in selected_corners]
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid pitch corner coordinates.") from exc

    job_id = uuid.uuid4().hex
    upload_dir = Path(UPLOAD_ROOT) / job_id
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
                    destination.close()
                    target.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="Video exceeds the 2 GB upload limit.")
                destination.write(chunk)
    finally:
        await video.close()

    if uploaded_bytes < 1024:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded video is empty or invalid.")

    upload_volume.commit()
    config = {
        "corners": selected_corners,
        "field_length": float(field_length),
        "field_width": float(field_width),
        "seconds": int(seconds),
        "stride": int(stride),
        "model": model,
        "confidence": float(confidence),
    }
    jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "message": "Video uploaded. Waiting for the GPU worker.",
        "filename": video.filename or target.name,
        "file_size_bytes": uploaded_bytes,
        "config": config,
        "created_at": utc_now(),
        "updated_at": utc_now(),
    }

    try:
        analysis_worker.spawn(job_id, str(target), config)
    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            stage="failed",
            message="Could not start the GPU worker. Check the Modal deployment and billing setup.",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise HTTPException(status_code=503, detail="GPU worker is unavailable.") from exc

    return JSONResponse({"job_id": job_id, "status": "queued"})


@web_app.get("/api/jobs/{job_id}")
def get_job(job_id: str, request: Request) -> dict[str, Any]:
    authorize(request)
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    record = jobs.get(job_id)
    if not record:
        raise HTTPException(status_code=404, detail="Job not found.")
    return record


@web_app.get("/api/jobs/{job_id}/files/{filename}")
def get_job_file(job_id: str, filename: str, request: Request) -> FileResponse:
    authorize(request)
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise HTTPException(status_code=404, detail="File not found.")
    record = jobs.get(job_id)
    if not record or record.get("status") != "completed":
        raise HTTPException(status_code=404, detail="File is not ready.")
    allowed_files = set((record.get("artifacts") or {}).values())
    if filename not in allowed_files or Path(filename).name != filename:
        raise HTTPException(status_code=404, detail="File not found.")
    results_volume.reload()
    path = Path(RESULTS_ROOT) / job_id / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(path, filename=filename)


@app.function(
    image=api_image,
    timeout=60 * 10,
    scaledown_window=300,
    max_containers=5,
    volumes={UPLOAD_ROOT: upload_volume, RESULTS_ROOT: results_volume},
    secrets=[modal.Secret.from_name("smart-pitch-auth")],
)
@modal.asgi_app()
def web() -> FastAPI:
    return web_app
