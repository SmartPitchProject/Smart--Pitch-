import streamlit as st
import pandas as pd
import numpy as np
import traceback

# Show the underlying native OpenCV import error in the Streamlit page.
try:
    import cv2
except Exception as exc:
    st.error(f"OpenCV import failed: {type(exc).__name__}: {exc}")
    st.code(traceback.format_exc())
    st.stop()

import tempfile, os, zipfile, hashlib, json
from pathlib import Path
from sklearn.cluster import KMeans
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import colab_engine
from streamlit_image_coordinates import streamlit_image_coordinates
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

st.set_page_config(page_title="Smart Pitch | AI Football Analytics", page_icon="⚽", layout="wide")

st.markdown("""
<style>
.main {background:#0b1220;color:#e8eef8}
[data-testid="stSidebar"] {background:#111c2e}
.block-container {padding-top:2rem;max-width:1450px}
.hero {padding:28px;border:1px solid #24334d;border-radius:18px;background:linear-gradient(120deg,#13243a,#102d2b)}
.hero h1 {font-size:2.5rem;margin:0;color:#f4f8ff}
.hero p {color:#a9bbcf;font-size:1.05rem}
.small {color:#91a6bd}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>SMART PITCH</h1><p>AI Football Analytics · Calibrated player tracking and tactical insights</p></div>', unsafe_allow_html=True)
st.write("")

# Clear results created by the previous MVP tracker after switching to the Colab engine.
if st.session_state.get("pipeline_version") != "colab-engine-v1":
    st.session_state["pipeline_version"] = "colab-engine-v1"
    st.session_state["results"] = None

@st.cache_resource(show_spinner=False)
def load_yolo_model(model_name):
    return YOLO(model_name)

def get_video_info(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total_frames <= 0 or width <= 0 or height <= 0:
        return None
    return {
        "fps": float(fps),
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "duration": total_frames / float(fps),
    }

def get_video_frame(video_path, seconds):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, float(seconds) * 1000.0)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    return frame if ok else None

def make_homography(points, field_length, field_width, frame_width, frame_height):
    if len(points) != 4:
        return None, "حدد الزوايا الأربع أولاً."
    src = np.asarray(points, dtype=np.float32)
    contour = np.round(src).astype(np.int32).reshape((-1, 1, 2))
    area = abs(float(cv2.contourArea(contour)))
    if not cv2.isContourConvex(contour):
        return None, "ترتيب النقاط غير صحيح أو الشكل متقاطع. اختارها: أعلى شمال، أعلى يمين، أسفل يمين، أسفل شمال."
    if area < frame_width * frame_height * 0.015:
        return None, "المساحة المحددة صغيرة جداً. اختار حدود أرض الملعب بوضوح."
    dst = np.asarray([
        [0.0, 0.0],
        [field_length, 0.0],
        [field_length, field_width],
        [0.0, field_width],
    ], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    if not np.isfinite(matrix).all() or abs(float(np.linalg.det(matrix))) < 1e-12:
        return None, "تعذر إنشاء معايرة مستقرة. أعد تحديد الزوايا الأربع."
    return matrix, None

def map_image_points_to_pitch(df, matrix, field_length, field_width):
    points = df[["x_center_px", "y_foot_px"]].to_numpy(dtype=np.float32).reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(points, matrix).reshape(-1, 2)
    result = df.copy()
    result["pitch_x_m"] = mapped[:, 0]
    result["pitch_y_m"] = mapped[:, 1]
    result["on_pitch"] = (
        result["pitch_x_m"].between(0, field_length)
        & result["pitch_y_m"].between(0, field_width)
    )
    return result

def player_metrics(df, sprint_threshold):
    rows = []
    for player_id, group in df.sort_values("time_sec").groupby("track_id"):
        all_rows = group.drop_duplicates("time_sec")
        g = all_rows[all_rows["on_pitch"]].sort_values("time_sec")
        distance_m = 0.0
        avg_kmh = 0.0
        top_kmh = 0.0
        sprint_seconds = 0.0
        sprint_count = 0
        if len(g) > 1:
            times = g["time_sec"].to_numpy(dtype=float)
            xy = g[["pitch_x_m", "pitch_y_m"]].to_numpy(dtype=float)
            dt = np.diff(times)
            step_dist = np.sqrt(np.sum(np.diff(xy, axis=0) ** 2, axis=1))
            valid = (dt > 0) & (dt <= 1.0)
            speeds = np.zeros_like(dt)
            speeds[valid] = (step_dist[valid] / dt[valid]) * 3.6
            distance_m = float(step_dist[valid].sum())
            active_time = float(dt[valid].sum())
            avg_kmh = (distance_m / active_time * 3.6) if active_time > 0 else 0.0
            top_kmh = float(speeds[valid].max()) if valid.any() else 0.0
            sprint_mask = valid & (speeds >= sprint_threshold)
            sprint_seconds = float(dt[sprint_mask].sum())
            starts = sprint_mask & np.r_[True, ~sprint_mask[:-1]]
            sprint_count = int(starts.sum())
        rows.append({
            "Player ID": int(player_id),
            "Team": str(all_rows["team"].iloc[0]),
            "Frames tracked": int(len(all_rows)),
            "First seen (s)": round(float(all_rows["time_sec"].min()), 2),
            "Last seen (s)": round(float(all_rows["time_sec"].max()), 2),
            "Distance (m)": round(distance_m, 1),
            "Avg speed (km/h)": round(avg_kmh, 1),
            "Top speed (km/h)": round(top_kmh, 1),
            "Sprints": sprint_count,
            "Sprint time (s)": round(sprint_seconds, 1),
        })
    return pd.DataFrame(rows).sort_values("Distance (m)", ascending=False)

def draw_pitch_lines(ax, field_length, field_width):
    line_color = "#f4f7f4"
    lw = 1.35
    ax.set_facecolor("#17613e")
    ax.add_patch(Rectangle((0, 0), field_length, field_width, fill=False, edgecolor=line_color, linewidth=lw, zorder=5))
    ax.plot([field_length / 2, field_length / 2], [0, field_width], color=line_color, lw=lw, zorder=5)
    ax.add_patch(Circle((field_length / 2, field_width / 2), min(9.15, field_width * 0.14), fill=False, edgecolor=line_color, linewidth=lw, zorder=5))
    ax.add_patch(Circle((field_length / 2, field_width / 2), 0.22, color=line_color, zorder=5))
    penalty_depth = min(16.5, field_length * 0.18)
    penalty_width = min(40.32, field_width * 0.76)
    goal_depth = min(5.5, field_length * 0.07)
    goal_width = min(18.32, field_width * 0.36)
    y_pen = (field_width - penalty_width) / 2
    y_goal = (field_width - goal_width) / 2
    ax.add_patch(Rectangle((0, y_pen), penalty_depth, penalty_width, fill=False, edgecolor=line_color, linewidth=lw, zorder=5))
    ax.add_patch(Rectangle((field_length - penalty_depth, y_pen), penalty_depth, penalty_width, fill=False, edgecolor=line_color, linewidth=lw, zorder=5))
    ax.add_patch(Rectangle((0, y_goal), goal_depth, goal_width, fill=False, edgecolor=line_color, linewidth=lw, zorder=5))
    ax.add_patch(Rectangle((field_length - goal_depth, y_goal), goal_depth, goal_width, fill=False, edgecolor=line_color, linewidth=lw, zorder=5))
    ax.add_patch(Circle((11.0, field_width / 2), 0.22, color=line_color, zorder=5))
    ax.add_patch(Circle((field_length - 11.0, field_width / 2), 0.22, color=line_color, zorder=5))
    ax.set_xlim(-0.5, field_length + 0.5)
    ax.set_ylim(-0.5, field_width + 0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

def create_pitch_heatmap(df, field_length, field_width, output_path):
    teams = sorted(df["team"].dropna().unique().tolist())
    if not teams:
        teams = ["All players"]
    team_data = {}
    global_max = 1.0
    for team in teams:
        subset = df[df["on_pitch"]].copy()
        if team != "All players":
            subset = subset[subset["team"] == team]
        if len(subset):
            hist, _, _ = np.histogram2d(
                subset["pitch_x_m"].to_numpy(),
                subset["pitch_y_m"].to_numpy(),
                bins=(105, 68),
                range=[[0, field_length], [0, field_width]],
            )
            smooth = cv2.GaussianBlur(hist.T.astype(np.float32), (0, 0), sigmaX=1.8)
        else:
            smooth = np.zeros((68, 105), dtype=np.float32)
        team_data[team] = smooth
        if smooth.size:
            global_max = max(global_max, float(smooth.max()))
    fig, axes = plt.subplots(1, len(teams), figsize=(8 * len(teams), 5.5), squeeze=False)
    fig.patch.set_facecolor("#102033")
    for ax, team in zip(axes[0], teams):
        ax.set_facecolor("#17613e")
        im = ax.imshow(
            team_data[team],
            extent=[0, field_length, 0, field_width],
            origin="lower",
            cmap="inferno",
            interpolation="bilinear",
            alpha=0.82,
            vmin=0,
            vmax=global_max,
            zorder=2,
        )
        draw_pitch_lines(ax, field_length, field_width)
        ax.set_title(f"{team} · movement heatmap", color="white", fontsize=13, pad=12)
        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
        cbar.ax.yaxis.set_tick_params(color="white", labelcolor="white")
        cbar.set_label("Player presence", color="white")
    fig.suptitle(f"Calibrated pitch heatmap · {field_length:g} × {field_width:g} m", color="white", fontsize=15, y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

def run_analysis(video_path, model_name, confidence, max_seconds, frame_stride,
                 matrix, field_length, field_width, sprint_threshold, tmpdir,
                 calibration_points, progress_bar=None):
    # This delegates to the original Colab implementation, not the previous MVP tracker.
    return colab_engine.run_colab_pipeline(
        video=video_path,
        corners=calibration_points,
        size=(float(field_length), float(field_width)),
        output_dir=tmpdir,
        seconds=max_seconds,
        stride=frame_stride,
        model=model_name,
        confidence=confidence,
        jersey_ocr=True,
        ocr_min_height=55,
        tile=1280,
    )


with st.sidebar:
    st.header("Analysis settings")
    model_name = st.selectbox(
        "Detection model", ["yolov8n.pt", "yolov8m.pt"], index=1,
        help="YOLOv8m أقرب لإعداد Colab لكنه أبطأ ويحتاج موارد أكبر. YOLOv8n أخف.",
    )
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.25, 0.05)
    max_seconds = st.slider("Maximum analysis duration (seconds)", 10, 120, 60, 5)
    frame_stride = st.select_slider("Frame stride", options=[1, 2, 3, 4, 5], value=2)
    sprint_threshold = st.slider("Sprint threshold (km/h)", 15.0, 30.0, 20.0, 0.5)
    st.caption("أول تشغيل قد يحتاج تنزيل أوزان YOLO المختارة.")

st.subheader("1. Upload match footage")
uploaded = st.file_uploader("Choose a football match video", type=["mp4", "mov", "avi", "mkv"])
if not uploaded:
    st.info("ارفع فيديو المباراة للبدء. يفضل تجربة مقطع قصير أولاً.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Detection", "YOLOv8")
    c2.metric("Tracking", "Deep SORT")
    c3.metric("Pitch mapping", "Homography")
    st.markdown("### Analysis workspace")
    st.write("بعد رفع الفيديو، حدد زوايا الملعب الأربع ثم ابدأ التحليل.")
    st.stop()

video_bytes = uploaded.getvalue()
upload_digest = hashlib.sha256(video_bytes).hexdigest()
if st.session_state.get("upload_digest") != upload_digest:
    tmpdir = tempfile.mkdtemp(prefix="smartpitch_")
    suffix = Path(uploaded.name).suffix or ".mp4"
    video_path = os.path.join(tmpdir, "input_video" + suffix)
    with open(video_path, "wb") as file:
        file.write(video_bytes)
    st.session_state["upload_digest"] = upload_digest
    st.session_state["video_path"] = video_path
    st.session_state["tmpdir"] = tmpdir
    st.session_state["calibration_points"] = []
    st.session_state["calibration_widget_version"] = 0
    st.session_state["last_calibration_click"] = None
    st.session_state["results"] = None

video_path = st.session_state["video_path"]
tmpdir = st.session_state["tmpdir"]
info = get_video_info(video_path)
if not info:
    st.error("الفيديو غير قابل للقراءة. جرّب ملف MP4 آخر.")
    st.stop()

st.video(uploaded)
st.caption(f"Video: {info['width']} × {info['height']} · {info['fps']:.2f} FPS · {info['duration']:.1f} seconds")

st.subheader("2. Calibrate the real pitch")
st.write("اختار الأربع زوايا على حدود أرض الملعب نفسها، بالترتيب الموضح. استخدم خط التماس وخط المرمى، وليس حدود الصورة.")
dim1, dim2 = st.columns(2)
with dim1:
    field_length = st.number_input("طول الملعب بالمتر", min_value=40.0, max_value=130.0, value=105.0, step=1.0)
with dim2:
    field_width = st.number_input("عرض الملعب بالمتر", min_value=25.0, max_value=90.0, value=68.0, step=1.0)

sample_max = max(0.5, min(float(info["duration"]), 15.0))
sample_default = min(1.0, sample_max)
sample_sec = st.slider(
    "اختار لقطة واضحة يظهر فيها الملعب بالكامل (ثانية الفيديو)",
    min_value=0.0, max_value=float(sample_max), value=float(sample_default), step=0.5,
)
calibration_frame = get_video_frame(video_path, sample_sec)
if calibration_frame is None:
    st.error("تعذر استخراج صورة من الفيديو للمعايرة.")
    st.stop()

frame_h, frame_w = calibration_frame.shape[:2]
preview_scale = min(1.0, 1050.0 / float(frame_w))
preview_w = max(1, int(round(frame_w * preview_scale)))
preview_h = max(1, int(round(frame_h * preview_scale)))
preview = cv2.resize(calibration_frame, (preview_w, preview_h), interpolation=cv2.INTER_AREA) if preview_scale < 1 else calibration_frame.copy()

button_undo, button_reset, point_status = st.columns([1, 1, 2])
with button_undo:
    if st.button("↩ Undo last point", use_container_width=True, disabled=(len(st.session_state["calibration_points"]) == 0)):
        st.session_state["calibration_points"].pop()
        st.session_state["results"] = None
        st.rerun()
with button_reset:
    if st.button("Reset points", use_container_width=True):
        st.session_state["calibration_points"] = []
        st.session_state["calibration_widget_version"] += 1
        st.session_state["last_calibration_click"] = None
        st.session_state["results"] = None
        st.rerun()
with point_status:
    st.metric("Selected corners", f"{len(st.session_state['calibration_points'])}/4")

corner_labels = ["1 · أعلى الشمال (Top-Left)", "2 · أعلى اليمين (Top-Right)", "3 · أسفل اليمين (Bottom-Right)", "4 · أسفل الشمال (Bottom-Left)"]
preview_marked = preview.copy()
for index, (original_x, original_y) in enumerate(st.session_state["calibration_points"]):
    px = int(round(original_x * preview_w / frame_w))
    py = int(round(original_y * preview_h / frame_h))
    cv2.circle(preview_marked, (px, py), 9, (0, 230, 255), -1)
    cv2.circle(preview_marked, (px, py), 13, (10, 20, 30), 2)
    cv2.putText(preview_marked, str(index + 1), (px + 10, py - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 230, 255), 2)
preview_rgb = cv2.cvtColor(preview_marked, cv2.COLOR_BGR2RGB)

st.markdown("**اضغط على الصورة لإضافة النقاط بالترتيب:**")
click_value = streamlit_image_coordinates(
    preview_rgb,
    width=preview_w,
    key=f"pitch_clicker_{upload_digest[:10]}_{st.session_state['calibration_widget_version']}",
    cursor="crosshair",
)
if isinstance(click_value, dict) and click_value.get("unix_time") != st.session_state.get("last_calibration_click"):
    st.session_state["last_calibration_click"] = click_value.get("unix_time")
    if len(st.session_state["calibration_points"]) < 4:
        component_width = float(click_value.get("width") or preview_w)
        component_height = float(click_value.get("height") or preview_h)
        x_original = float(click_value["x"]) * frame_w / component_width
        y_original = float(click_value["y"]) * frame_h / component_height
        st.session_state["calibration_points"].append((x_original, y_original))
        st.session_state["results"] = None
        st.rerun()

for index, label in enumerate(corner_labels):
    if index < len(st.session_state["calibration_points"]):
        px, py = st.session_state["calibration_points"][index]
        st.caption(f"✓ {label} — ({px:.0f}, {py:.0f}) px")
    elif index == len(st.session_state["calibration_points"]):
        st.caption(f"⬅ النقطة التالية: {label}")

homography, calibration_error = make_homography(
    st.session_state["calibration_points"],
    float(field_length), float(field_width), frame_w, frame_h,
)
calibration_ready = homography is not None
if calibration_error and len(st.session_state["calibration_points"]) == 4:
    st.error(calibration_error)
elif calibration_ready:
    st.success(f"تمت المعايرة بنجاح: {field_length:g} × {field_width:g} متر. أصبحت إحداثيات حركة اللاعبين قابلة للتحويل إلى أمتار.")

st.caption("مهم: اختار نقاط تقاطع خطوط الملعب مع بعضها. دقة المسافات والسرعات تعتمد على وضوح الخطوط وثبات زاوية الكاميرا، وقياس اللاعب يستخدم موضع القدم التقريبي أسفل صندوق التتبع.")

st.subheader("3. Run AI analysis")
run_clicked = st.button(
    "▶ Run AI analysis",
    type="primary",
    use_container_width=True,
    disabled=not calibration_ready,
)
if run_clicked:
    try:
        with st.spinner("جاري تشغيل محرك Colab الأصلي: الكشف، التتبع، OCR، دمج الهويات، والتقارير..."):
            results = run_analysis(
                video_path, model_name, confidence, max_seconds, frame_stride,
                homography, float(field_length), float(field_width),
                float(sprint_threshold), tmpdir,
                st.session_state["calibration_points"],
            )
        st.session_state["results"] = results
    except Exception as error:
        st.error(f"Analysis stopped: {error}")

if st.session_state.get("results") is not None:
    result = st.session_state["results"]
    if result["field_length"] != float(field_length) or result["field_width"] != float(field_width):
        st.warning("أبعاد الملعب تغيرت بعد آخر تحليل. أعد تشغيل التحليل لتحديث النتائج.")
    else:
        st.divider()
        st.subheader("4. Colab-equivalent match analysis")

        q = result["quality"]
        a, b, c, d, e = st.columns(5)
        a.metric("Players tracked", result["players"])
        b.metric("Raw tracker IDs", result["raw_ids"])
        c.metric("Avg players / frame", f'{result["avg_per_frame"]:.1f}')
        d.metric("Max players / frame", result["peak_players_now"])
        e.metric("Median track life", f'{q["median_life"]:.1f} s')

        st.caption(
            "المحرك المستخدم هنا من Notebook الأصلي: Tiled YOLOv8، وDeepSORT مع appearance embeddings، "
            "وقراءة أرقام القمصان، ودمج tracklets، وحسابات Colab."
        )

        st.markdown("#### Original Colab-style tracking video")
        tracking_video_bytes = Path(result["video"]).read_bytes()
        st.video(tracking_video_bytes, format="video/mp4")
        st.download_button(
            "⬇ Download annotated tracking video",
            data=tracking_video_bytes,
            file_name="annotated.mp4",
            mime="video/mp4",
            use_container_width=True,
        )

        st.markdown("#### Player metrics — original Colab columns")
        st.dataframe(result["summary"].head(25), use_container_width=True, hide_index=True)

        team_left, team_right = st.columns(2)
        with team_left:
            st.markdown("#### Team A heatmap")
            if os.path.isfile(result["team_a_heatmap"]):
                st.image(result["team_a_heatmap"], use_container_width=True)
            else:
                st.info("No Team A heatmap was generated.")
        with team_right:
            st.markdown("#### Team B heatmap")
            if os.path.isfile(result["team_b_heatmap"]):
                st.image(result["team_b_heatmap"], use_container_width=True)
            else:
                st.info("No Team B heatmap was generated.")

        if result["controlzone"] is not None:
            st.markdown("#### ControlZone")
            cz = result["controlzone"]
            z1, z2, z3, z4 = st.columns(4)
            z1.metric("Team A territory", f'{cz["territory"][0] * 100:.1f}%')
            z2.metric("Team B territory", f'{cz["territory"][1] * 100:.1f}%')
            z3.metric("Team A shape (W × D)", f'{cz["shape"][0][0]:.0f} × {cz["shape"][0][1]:.0f} m')
            z4.metric("Team B shape (W × D)", f'{cz["shape"][1][0]:.0f} × {cz["shape"][1][1]:.0f} m')
            if os.path.isfile(result["controlzone_image"]):
                st.image(result["controlzone_image"], use_container_width=True)
            if os.path.isfile(result["timeline"]):
                st.markdown("#### Team A territory over time")
                st.image(result["timeline"], use_container_width=True)
            st.write(
                f'Defensive line height: Team A {cz["line"][0]:.1f} m | '
                f'Team B {cz["line"][1]:.1f} m from own goal'
            )
        else:
            st.info(
                "ControlZone was not available: Colab requires at least 3 tracked players "
                "from each team in the same analysed frames."
            )

        if result["player_heatmaps"]:
            st.markdown("#### Individual player heatmaps")
            heat_cols = st.columns(2)
            for idx, heat_path in enumerate(result["player_heatmaps"]):
                if os.path.isfile(heat_path):
                    with heat_cols[idx % 2]:
                        st.image(heat_path, use_container_width=True)

        st.markdown("#### Downloads")
        dl1, dl2, dl3 = st.columns(3)
        for col, key, label, filename, mime in [
            (dl1, "pdf", "Download PDF report", "report.pdf", "application/pdf"),
            (dl2, "csv", "Download player metrics CSV", "player_metrics.csv", "text/csv"),
            (dl3, "db", "Download SQLite database", "smartpitch.db", "application/x-sqlite3"),
        ]:
            with col:
                if os.path.isfile(result[key]):
                    st.download_button(
                        label, data=Path(result[key]).read_bytes(),
                        file_name=filename, mime=mime, use_container_width=True,
                    )
        st.download_button(
            "⬇ Download all Colab results (ZIP)",
            data=Path(result["zip"]).read_bytes(),
            file_name="Smart_Pitch_Colab_Results.zip",
            mime="application/zip",
            use_container_width=True,
        )
