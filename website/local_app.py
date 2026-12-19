from __future__ import annotations

import csv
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


def rebuild_saved_visuals(output_dir: Path, field_length: float = 105.0, field_width: float = 68.0) -> None:
    """Recreate missing pitch images and the ZIP from the saved SQLite tracking data; never rerun detection."""
    database_path = output_dir / "smartpitch.db"
    if not database_path.is_file():
        return

    try:
        import sqlite3
        import zipfile
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import colab_engine as engine

        with sqlite3.connect(database_path) as connection:
            tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "tracking" not in tables:
                return
            tracks = pd.read_sql_query("SELECT * FROM tracking", connection)
            player_metrics = (
                pd.read_sql_query("SELECT * FROM player_metrics", connection)
                if "player_metrics" in tables else pd.DataFrame()
            )

        required_columns = {"frame", "pid", "mx", "my", "team"}
        if tracks.empty or not required_columns.issubset(tracks.columns):
            return

        team_by_player = (
            tracks.groupby("pid")["team"]
            .agg(lambda values: int(values.mode().iloc[0]))
            .to_dict()
        )
        # save_db stores time_s=frame/fps. Use it to preserve the match's original timing.
        fps = 25.0
        if "time_s" in tracks.columns:
            timed = tracks[(tracks["frame"] > 0) & (tracks["time_s"] > 0)]
            if not timed.empty:
                estimate = (timed["frame"] / timed["time_s"]).replace(
                    [np.inf, -np.inf], np.nan
                ).dropna()
                if not estimate.empty and float(estimate.median()) > 0:
                    fps = float(estimate.median())

        for team_id, filename in ((0, "team_a_heatmap.png"), (1, "team_b_heatmap.png")):
            path = output_dir / filename
            if path.is_file():
                continue
            player_ids = [pid for pid, team in team_by_player.items() if team == team_id]
            positions = tracks[tracks["pid"].isin(player_ids)][["mx", "my"]].to_numpy()
            if len(positions):
                figure = engine.heat_fig(
                    positions, float(field_length), float(field_width),
                    f"Team heatmap - {engine.TEAM_NAME[team_id]}"
                )
                figure.savefig(path, dpi=150, facecolor=figure.get_facecolor(), bbox_inches="tight")
                plt.close(figure)

        # ControlZone can be reconstructed from the saved player coordinates; no video inference is needed.
        control_path = output_dir / "controlzone.png"
        timeline_path = output_dir / "territory_timeline.png"
        if not control_path.is_file() or not timeline_path.is_file():
            control_data = {"tracks": tracks, "team": team_by_player, "fps": fps}
            zone = engine.controlzone(control_data, float(field_length), float(field_width))
            if zone:
                if not control_path.is_file():
                    figure = engine.control_fig(zone, float(field_length), float(field_width))
                    figure.savefig(
                        control_path, dpi=150, facecolor=figure.get_facecolor(), bbox_inches="tight"
                    )
                    plt.close(figure)
                if not timeline_path.is_file():
                    axis = zone["timeline"].set_index("time_s")["team_A_share"].plot(
                        title="Team A territory over time", figsize=(9, 3)
                    )
                    axis.figure.savefig(timeline_path, dpi=150, bbox_inches="tight")
                    plt.close(axis.figure)

        # Restore the six individual player maps used in the original result bundle.
        if not player_metrics.empty and "pid" in player_metrics.columns:
            ordered = player_metrics.sort_values(
                "distance_m", ascending=False
            ).head(6)
            for rank, row in enumerate(ordered.itertuples(index=False), start=1):
                path = output_dir / f"player_heatmap_{rank}.png"
                if path.is_file():
                    continue
                positions = tracks[tracks["pid"] == row.pid][["mx", "my"]].to_numpy()
                if not len(positions):
                    continue
                figure = engine.heat_fig(
                    positions, float(field_length), float(field_width),
                    f"Player {row.player} - {row.team}"
                )
                figure.savefig(path, dpi=150, facecolor=figure.get_facecolor(), bbox_inches="tight")
                plt.close(figure)

        zip_path = output_dir / "Smart_Pitch_Colab_Results.zip"
        if not zip_path.is_file():
            included = [
                "annotated.mp4", "report.pdf", "player_metrics.csv", "tracking_log.csv",
                "smartpitch.db", "team_a_heatmap.png", "team_b_heatmap.png",
                "controlzone.png", "territory_timeline.png",
            ]
            included.extend(
                f"player_heatmap_{rank}.png" for rank in range(1, 7)
            )
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for filename in included:
                    file_path = output_dir / filename
                    if file_path.is_file():
                        archive.write(file_path, arcname=filename)
    except Exception as exc:
        # Missing optional images must never make the already-saved core results unavailable.
        print(f"Could not rebuild optional Smart Pitch visuals: {type(exc).__name__}: {exc}", flush=True)


def recover_saved_job(job_id: str, existing: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Rebuild a completed job response from its durable output files after a stale/crashed worker."""
    output_dir = RESULTS_ROOT / job_id
    if not output_dir.is_dir():
        return None

    config = (existing or {}).get("config") or {}
    rebuild_saved_visuals(
        output_dir,
        float(config.get("field_length", 105.0)),
        float(config.get("field_width", 68.0)),
    )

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
    available = {
        key: filename
        for key, filename in artifact_names.items()
        if (output_dir / filename).is_file()
    }

    # These four files indicate that the tracking, report and video-render stages
    # reached their final saved outputs. A ZIP is exposed when it is present.
    required = {"annotated_video", "report_pdf", "player_metrics_csv", "tracking_log_csv"}
    if not required.issubset(available):
        return None

    player_table: list[dict[str, Any]] = []
    try:
        with (output_dir / available["player_metrics_csv"]).open(
            "r", newline="", encoding="utf-8-sig"
        ) as stream:
            for row in csv.DictReader(stream):
                player_table.append(row)
                if len(player_table) >= 25:
                    break
    except (OSError, csv.Error):
        player_table = []

    frame_players: dict[str, set[str]] = {}
    tids: set[str] = set()
    pids: set[str] = set()
    try:
        with (output_dir / available["tracking_log_csv"]).open(
            "r", newline="", encoding="utf-8-sig"
        ) as stream:
            for row in csv.DictReader(stream):
                frame = row.get("frame")
                tid = row.get("tid")
                pid = row.get("pid")
                if frame is not None and pid is not None:
                    frame_players.setdefault(str(frame), set()).add(str(pid))
                    pids.add(str(pid))
                if tid is not None:
                    tids.add(str(tid))
    except (OSError, csv.Error):
        frame_players = {}

    counts = [len(players) for players in frame_players.values()]
    metrics: dict[str, Any] = {
        "players": len(pids),
        "raw_ids": len(tids),
        "avg_players_per_frame": round(sum(counts) / len(counts), 1) if counts else 0,
        "peak_players_per_frame": max(counts) if counts else 0,
        "analyzed_frames": len(frame_players),
        "analysis_seconds": round(float((existing or {}).get("elapsed_seconds") or 0), 1),
        "field_length": float(((existing or {}).get("config") or {}).get("field_length", 105.0)),
        "field_width": float(((existing or {}).get("config") or {}).get("field_width", 68.0)),
    }

    if "database" in available:
        try:
            import sqlite3
            with sqlite3.connect(output_dir / available["database"]) as connection:
                row = connection.execute(
                    "SELECT AVG(team_A_share) FROM control_timeline"
                ).fetchone()
            if row and row[0] is not None:
                team_a = round(float(row[0]) * 100, 1)
                metrics["territory"] = {
                    "team_a_pct": team_a,
                    "team_b_pct": round(100 - team_a, 1),
                }
        except Exception:
            pass

    record = dict(existing or {})
    record.update({
        "job_id": job_id,
        "status": "completed",
        "stage": "completed",
        "progress": 100,
        "message": "Saved analysis results were recovered from this laptop.",
        "completed_at": record.get("completed_at") or utc_now(),
        "metrics": metrics,
        "player_table": player_table,
        "artifacts": available,
    })
    record.setdefault("filename", "Recovered match results")
    record.setdefault("config", {})
    record.setdefault("created_at", utc_now())
    record.setdefault("updated_at", utc_now())
    return record


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise HTTPException(status_code=404, detail="Job not found.")
    with _jobs_lock:
        record = dict(_jobs.get(job_id) or {})

    # The worker can finish writing all output files even if the in-memory job
    # status was never updated (or the server was restarted). Recover from disk.
    if record.get("status") != "completed":
        recovered = recover_saved_job(job_id, record or None)
        if recovered is not None:
            with _jobs_lock:
                _jobs[job_id] = recovered
            record = recovered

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

# Disk-backed recovery: enables the UI to reopen completed results after a stale worker.
