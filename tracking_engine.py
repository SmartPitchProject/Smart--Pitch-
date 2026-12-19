import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from deep_sort_realtime.deepsort_tracker import DeepSort


def _tile_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    step = max(1, int(tile_size * (1.0 - overlap)))
    starts = list(range(0, max(1, length - tile_size + 1), step))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return sorted(set(starts))


def _nms_detections(detections, threshold=0.48):
    kept = []
    for class_id in (0, 32):
        group = [d for d in detections if d["class_id"] == class_id]
        if not group:
            continue
        boxes = [
            [d["x1"], d["y1"], d["x2"] - d["x1"], d["y2"] - d["y1"]]
            for d in group
        ]
        scores = [float(d["confidence"]) for d in group]
        indices = cv2.dnn.NMSBoxes(boxes, scores, 0.001, threshold)
        if indices is None or len(indices) == 0:
            continue
        for index in np.asarray(indices).reshape(-1):
            kept.append(group[int(index)])
    return kept


def detect_pitch_tiles(model, frame, calibration_points, confidence,
                       tile_size=1280, overlap=0.20):
    """Detect people and the ball in overlapping crops around the calibrated pitch."""
    height, width = frame.shape[:2]
    polygon = np.asarray(calibration_points, dtype=np.float32).reshape(-1, 2)
    x, y, rw, rh = cv2.boundingRect(polygon.astype(np.int32))
    pad_x = max(12, int(rw * 0.025))
    pad_y = max(12, int(rh * 0.025))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(width, x + rw + pad_x)
    y1 = min(height, y + rh + pad_y)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        roi = frame
        x0, y0 = 0, 0

    roi_h, roi_w = roi.shape[:2]
    candidates = []
    for oy in _tile_starts(roi_h, tile_size, overlap):
        for ox in _tile_starts(roi_w, tile_size, overlap):
            tile = roi[oy:min(oy + tile_size, roi_h),
                       ox:min(ox + tile_size, roi_w)]
            if tile.size == 0:
                continue
            result = model.predict(
                tile,
                imgsz=tile_size,
                conf=confidence,
                classes=[0, 32],
                verbose=False,
                device=None,
            )[0]
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                if class_id not in (0, 32):
                    continue
                bx1, by1, bx2, by2 = [float(v) for v in box.xyxy[0].tolist()]
                gx1 = max(0.0, min(float(width), bx1 + ox + x0))
                gy1 = max(0.0, min(float(height), by1 + oy + y0))
                gx2 = max(0.0, min(float(width), bx2 + ox + x0))
                gy2 = max(0.0, min(float(height), by2 + oy + y0))
                if gx2 <= gx1 or gy2 <= gy1:
                    continue
                center = (int((gx1 + gx2) / 2), int((gy1 + gy2) / 2))
                # Discard most detections outside the calibrated pitch and its immediate margin.
                inside = cv2.pointPolygonTest(
                    polygon.astype(np.float32), center, True
                )
                if class_id == 0 and inside < -max(35, int(rw * 0.025)):
                    continue
                candidates.append({
                    "class_id": class_id,
                    "x1": gx1, "y1": gy1, "x2": gx2, "y2": gy2,
                    "confidence": float(box.conf[0].item()),
                })

    candidates = _nms_detections(candidates)
    people = []
    balls = []
    for det in candidates:
        if det["class_id"] == 0:
            people.append((
                [
                    det["x1"], det["y1"],
                    det["x2"] - det["x1"], det["y2"] - det["y1"],
                ],
                det["confidence"],
                "person",
            ))
        elif det["class_id"] == 32:
            balls.append(det)

    best_ball = None
    if balls:
        best_ball = max(balls, key=lambda item: item["confidence"])
        best_ball = {
            "frame_x": (best_ball["x1"] + best_ball["x2"]) / 2.0,
            "frame_y": (best_ball["y1"] + best_ball["y2"]) / 2.0,
            "confidence": best_ball["confidence"],
        }
    return people, best_ball


def _appearance_features(frame, x1, y1, x2, y2):
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0, 0.0, 0.0
    upper = crop[:max(1, int(crop.shape[0] * 0.58)), :]
    hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
    # Exclude much of the green pitch background before estimating jersey colour.
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    non_grass = ~((h >= 30) & (h <= 95) & (s >= 45))
    pixels = hsv[non_grass]
    if len(pixels) < 20:
        pixels = hsv.reshape(-1, 3)
    values = np.median(pixels, axis=0)
    return float(values[0]), float(values[1]), float(values[2])


def detect_and_track_video(video_path, model, calibration_points, confidence,
                           max_seconds, frame_stride, progress=None):
    info_cap = cv2.VideoCapture(video_path)
    if not info_cap.isOpened():
        raise RuntimeError("تعذر فتح الفيديو للتحليل.")
    fps = info_cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(info_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / float(fps) if total_frames > 0 else 0.0
    limit_frame = min(total_frames, int(min(duration, max_seconds) * fps))
    width = int(info_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(info_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Appearance embeddings + a longer age window help preserve identities during brief occlusions.
    tracker = DeepSort(
        max_age=max(30, int(fps * 1.2)),
        n_init=2,
        max_iou_distance=0.75,
        nn_budget=100,
        embedder="mobilenet",
        half=False,
        bgr=True,
        embedder_gpu=False,
    )

    records = []
    ball_records = {}
    frame_idx = 0
    last_ball = None
    try:
        while frame_idx < limit_frame:
            ok, frame = info_cap.read()
            if not ok:
                break

            people_detections = []
            detected_ball = None
            if frame_idx % max(1, frame_stride) == 0:
                people_detections, detected_ball = detect_pitch_tiles(
                    model, frame, calibration_points, confidence,
                    tile_size=1280, overlap=0.20,
                )
                if detected_ball is not None:
                    last_ball = detected_ball
                    ball_records[frame_idx] = detected_ball

            tracks = tracker.update_tracks(people_detections, frame=frame)
            active_ids = set()
            for track in tracks:
                if not track.is_confirmed():
                    continue
                age = int(getattr(track, "time_since_update", 0))
                if age > max(1, frame_stride):
                    continue
                box = track.to_ltrb()
                if box is None:
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1 = max(0, min(width - 1, x1))
                y1 = max(0, min(height - 1, y1))
                x2 = max(0, min(width, x2))
                y2 = max(0, min(height, y2))
                if x2 <= x1 or y2 <= y1:
                    continue
                track_id = int(track.track_id)
                if track_id in active_ids:
                    continue
                active_ids.add(track_id)
                h, s, v = _appearance_features(frame, x1, y1, x2, y2)
                records.append({
                    "frame": frame_idx,
                    "time_sec": frame_idx / float(fps),
                    "track_id": track_id,
                    "x_center_px": (x1 + x2) / 2.0,
                    "y_foot_px": float(y2),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "h": h, "s": s, "v": v,
                })

            # Carry a recent ball observation briefly between detector frames for a stable overlay.
            if last_ball is not None and frame_idx - max(
                [f for f in ball_records if f <= frame_idx], default=frame_idx
            ) <= max(2, frame_stride * 2):
                ball_records.setdefault(frame_idx, last_ball)

            frame_idx += 1
            if progress is not None and limit_frame > 0:
                progress.progress(
                    min(0.55, 0.55 * frame_idx / limit_frame),
                    text=f"كشف وتتبع اللاعبين: {frame_idx}/{limit_frame} إطار",
                )
    finally:
        info_cap.release()

    if not records:
        raise RuntimeError(
            "لم يتم رصد لاعبين داخل منطقة الملعب. تأكد من تحديد الزوايا حول الملعب، "
            "أو قلل Detection confidence، أو استخدم فيديو أوضح."
        )
    return pd.DataFrame(records), ball_records, {
        "fps": float(fps),
        "width": width,
        "height": height,
        "frames": frame_idx,
        "duration": frame_idx / float(fps),
    }


def _team_color(team):
    palette = {
        "Team A": (40, 145, 255),
        "Team B": (255, 150, 55),
        "Unassigned": (70, 220, 220),
    }
    return palette.get(str(team), (70, 220, 220))


def _draw_minimap(frame, active_rows, ball_point, field_length, field_width):
    h, w = frame.shape[:2]
    map_w = min(320, max(210, int(w * 0.25)))
    map_h = int(map_w * field_width / field_length)
    map_h = min(map_h, max(120, int(h * 0.28)))
    x0 = w - map_w - 22
    y0 = 22
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0 - 8, y0 - 8), (x0 + map_w + 8, y0 + map_h + 8),
                  (8, 17, 28), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    # Pitch and alternating mowing stripes.
    cv2.rectangle(frame, (x0, y0), (x0 + map_w, y0 + map_h), (48, 112, 62), -1)
    for i in range(1, 6):
        sx = x0 + int(i * map_w / 6)
        cv2.line(frame, (sx, y0), (sx, y0 + map_h), (53, 120, 67), 1)
    line = (232, 241, 235)
    cv2.rectangle(frame, (x0, y0), (x0 + map_w, y0 + map_h), line, 2)
    cv2.line(frame, (x0 + map_w // 2, y0), (x0 + map_w // 2, y0 + map_h), line, 1)
    center = (x0 + map_w // 2, y0 + map_h // 2)
    cv2.circle(frame, center, max(8, int(map_h * 0.14)), line, 1)
    box_h = int(map_h * 0.18)
    box_w = int(map_w * 0.16)
    cv2.rectangle(frame, (x0, y0 + (map_h - box_h) // 2),
                  (x0 + box_w, y0 + (map_h + box_h) // 2), line, 1)
    cv2.rectangle(frame, (x0 + map_w - box_w, y0 + (map_h - box_h) // 2),
                  (x0 + map_w, y0 + (map_h + box_h) // 2), line, 1)

    for row in active_rows:
        if not bool(row.get("on_pitch", False)):
            continue
        px = x0 + int(np.clip(float(row["pitch_x_m"]) / field_length, 0, 1) * map_w)
        py = y0 + int(np.clip(float(row["pitch_y_m"]) / field_width, 0, 1) * map_h)
        cv2.circle(frame, (px, py), 4, _team_color(row["team"]), -1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 5, (245, 245, 245), 1, cv2.LINE_AA)

    if ball_point is not None:
        px, py = ball_point
        if 0 <= px <= field_length and 0 <= py <= field_width:
            bx = x0 + int(px / field_length * map_w)
            by = y0 + int(py / field_width * map_h)
            cv2.circle(frame, (bx, by), 5, (0, 240, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (bx, by), 8, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "LIVE PITCH MAP", (x0, y0 + map_h + 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 245), 1, cv2.LINE_AA)


def _transcode_h264(source_path, output_path):
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg, "-y", "-i", source_path,
        "-an", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", output_path,
    ]
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if completed.returncode != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        details = (completed.stderr or "Unknown FFmpeg error")[-1200:]
        raise RuntimeError("تعذر تجهيز فيديو MP4 المتوافق مع المتصفح: " + details)


def render_annotated_video(video_path, output_path, tracking_df, ball_records,
                           matrix, field_length, field_width, video_info,
                           progress=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("تعذر فتح الفيديو لإنتاج فيديو التتبع.")
    fps = video_info["fps"]
    width = video_info["width"]
    height = video_info["height"]
    total = int(video_info["frames"])

    temp_video = str(Path(output_path).with_name("tracking_intermediate.mp4"))
    writer = cv2.VideoWriter(
        temp_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(1.0, fps),
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("تعذر إنشاء ملف فيديو التتبع.")

    by_frame = {
        int(frame_no): group.to_dict("records")
        for frame_no, group in tracking_df.groupby("frame", sort=False)
    }
    ball_by_frame = ball_records or {}
    latest_ball = None
    latest_ball_frame = -10**9
    frame_idx = 0
    try:
        while frame_idx < total:
            ok, frame = cap.read()
            if not ok:
                break
            rows = by_frame.get(frame_idx, [])
            active_rows = []
            for row in rows:
                x1 = int(row["x1"])
                y1 = int(row["y1"])
                x2 = int(row["x2"])
                y2 = int(row["y2"])
                team = str(row.get("team", "Unassigned"))
                color = _team_color(team)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
                label = f"#{int(row['track_id'])}  {team}"
                label_y = max(22, y1 - 8)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
                cv2.rectangle(frame, (x1, label_y - th - 7),
                              (min(width - 1, x1 + tw + 8), label_y + 3), color, -1)
                cv2.putText(frame, label, (x1 + 4, label_y - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2,
                            cv2.LINE_AA)
                active_rows.append(row)

            if frame_idx in ball_by_frame:
                latest_ball = ball_by_frame[frame_idx]
                latest_ball_frame = frame_idx
            ball_pitch = None
            if latest_ball is not None and frame_idx - latest_ball_frame <= max(3, int(fps * 0.35)):
                bx = int(round(latest_ball["frame_x"]))
                by = int(round(latest_ball["frame_y"]))
                cv2.circle(frame, (bx, by), 9, (0, 235, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 3, (0, 235, 255), -1, cv2.LINE_AA)
                mapped = cv2.perspectiveTransform(
                    np.asarray([[[float(bx), float(by)]]], dtype=np.float32), matrix
                ).reshape(2)
                ball_pitch = (float(mapped[0]), float(mapped[1]))

            # Live number of players whose tracks are present in this exact frame.
            count = len({int(row["track_id"]) for row in active_rows})
            panel = frame.copy()
            cv2.rectangle(panel, (18, 18), (330, 83), (9, 18, 31), -1)
            cv2.addWeighted(panel, 0.80, frame, 0.20, 0, frame)
            cv2.putText(frame, "PLAYERS TRACKED NOW", (32, 43),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 205, 220), 1,
                        cv2.LINE_AA)
            cv2.putText(frame, str(count), (32, 73),
                        cv2.FONT_HERSHEY_DUPLEX, 0.95, (75, 245, 185), 2,
                        cv2.LINE_AA)
            cv2.putText(frame, "SMART PITCH  |  LIVE TRACKING", (350, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (55, 230, 190), 2,
                        cv2.LINE_AA)

            _draw_minimap(frame, active_rows, ball_pitch, field_length, field_width)
            writer.write(frame)
            frame_idx += 1
            if progress is not None and total > 0:
                progress.progress(
                    min(0.98, 0.55 + 0.43 * frame_idx / total),
                    text=f"تجهيز فيديو التتبع والخريطة المصغرة: {frame_idx}/{total}",
                )
    finally:
        cap.release()
        writer.release()

    _transcode_h264(temp_video, output_path)
    try:
        os.remove(temp_video)
    except OSError:
        pass
    if progress is not None:
        progress.progress(1.0, text="فيديو التتبع جاهز.")
    return output_path
