import streamlit as st
import pandas as pd
import numpy as np
import cv2
import tempfile, os, time, zipfile
from pathlib import Path
from collections import defaultdict
from sklearn.cluster import KMeans
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import matplotlib.pyplot as plt

st.set_page_config(page_title="Smart Pitch | AI Football Analytics", page_icon="⚽", layout="wide")

st.markdown("""
<style>
.main {background:#0b1220;color:#e8eef8}
[data-testid="stSidebar"] {background:#111c2e}
.block-container {padding-top:2rem;max-width:1400px}
.hero {padding:28px;border:1px solid #24334d;border-radius:18px;background:linear-gradient(120deg,#13243a,#102d2b)}
.hero h1 {font-size:2.5rem;margin:0;color:#f4f8ff}
.hero p {color:#a9bbcf;font-size:1.05rem}
.metric-card {background:#142238;border:1px solid #2a3d59;padding:16px;border-radius:14px}
.small {color:#91a6bd}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>SMART PITCH</h1><p>AI Football Analytics · Video-based player tracking and tactical insights</p></div>', unsafe_allow_html=True)
st.write("")

with st.sidebar:
    st.header("Analysis settings")
    model_name = st.selectbox("Detection model", ["yolov8n.pt", "yolov8m.pt"], index=0,
                              help="Nano is recommended for the first cloud deployment. Medium is closer to the original prototype but heavier.")
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.25, 0.05)
    max_seconds = st.slider("Maximum analysis duration (seconds)", 10, 120, 60, 5)
    frame_stride = st.select_slider("Frame stride", options=[1,2,3,4,5], value=2)
    st.caption("The first run downloads the selected pretrained YOLO weights.")

st.subheader("1. Upload match footage")
uploaded = st.file_uploader("Choose a football match video", type=["mp4","mov","avi","mkv"])
if not uploaded:
    st.info("Upload a video to begin. For the first test, use a short clip (10–30 seconds).")
    c1,c2,c3 = st.columns(3)
    c1.metric("Detection", "YOLOv8")
    c2.metric("Tracking", "Deep SORT")
    c3.metric("Team grouping", "K-Means")
    st.markdown("### Analysis workspace")
    st.write("After processing, this workspace displays the annotated video, player summaries, movement heatmaps and downloadable exports.")
    st.stop()

st.video(uploaded)
if st.button("▶ Run AI analysis", type="primary", use_container_width=True):
    tmpdir = tempfile.mkdtemp(prefix="smartpitch_")
    input_path = os.path.join(tmpdir, uploaded.name)
    with open(input_path, "wb") as f: f.write(uploaded.getbuffer())
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps else 0
    if not cap.isOpened() or total_frames <= 0:
        st.error("The uploaded video could not be decoded. Please try another MP4 file.")
        st.stop()
    limit_frame = min(total_frames, int(min(duration, max_seconds) * fps))
    st.caption(f"Video: {width} × {height} · {fps:.2f} FPS · processing up to {limit_frame/fps:.1f} seconds")
    progress = st.progress(0, text="Loading detection model…")
    try:
        model = YOLO(model_name)
        tracker = DeepSort(max_age=30, n_init=2, max_iou_distance=0.7)
    except Exception as e:
        st.error(f"Could not initialise AI models: {e}")
        st.stop()

    output_path = os.path.join(tmpdir, "smart_pitch_annotated.mp4")
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps/max(1,frame_stride), (width,height))
    records=[]
    frame_idx=0
    processed=0
    colors={}
    try:
        while frame_idx < limit_frame:
            ok, frame = cap.read()
            if not ok: break
            if frame_idx % frame_stride == 0:
                result = model.predict(frame, conf=confidence, classes=[0,32], verbose=False)[0]
                detections=[]
                crops=[]
                if result.boxes is not None:
                    for box in result.boxes:
                        cls=int(box.cls[0].item())
                        x1,y1,x2,y2=[float(v) for v in box.xyxy[0].tolist()]
                        score=float(box.conf[0].item())
                        if cls==0:
                            detections.append(([x1,y1,x2-x1,y2-y1],score,"person"))
                            crops.append((x1,y1,x2,y2))
                tracks=tracker.update_tracks(detections, frame=frame)
                for tr in tracks:
                    if not tr.is_confirmed() or tr.to_ltrb() is None: continue
                    tid=int(tr.track_id)
                    x1,y1,x2,y2=map(int,tr.to_ltrb())
                    x1=max(0,x1); y1=max(0,y1); x2=min(width,x2); y2=min(height,y2)
                    if x2<=x1 or y2<=y1: continue
                    crop=frame[y1:y2,x1:x2]
                    if crop.size:
                        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
                        # Upper-body colour sample, used only for exploratory team grouping
                        patch=hsv[:max(1,int(hsv.shape[0]*0.55)),:]
                        feat=np.mean(patch.reshape(-1,3),axis=0).tolist()
                    else: feat=[0,0,0]
                    cx=(x1+x2)/2; foot_y=float(y2)
                    records.append({"frame":frame_idx,"time_sec":frame_idx/fps,"track_id":tid,
                                    "x_center_px":cx,"y_foot_px":foot_y,"x1":x1,"y1":y1,"x2":x2,"y2":y2,
                                    "h":feat[0],"s":feat[1],"v":feat[2]})
                    color=colors.setdefault(tid,tuple(int(v) for v in np.random.default_rng(tid).integers(70,240,3)))
                    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                    cv2.putText(frame,f"Player {tid}",(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
                cv2.putText(frame,"SMART PITCH | AI TRACKING",(20,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(40,220,180),2)
                writer.write(frame)
                processed+=1
                progress.progress(min(1,frame_idx/max(1,limit_frame)),text=f"Analysing frame {frame_idx}/{limit_frame}")
            frame_idx+=1
        cap.release(); writer.release()
    except Exception as e:
        cap.release(); writer.release()
        st.error(f"Analysis stopped: {e}")
        st.stop()

    if not records:
        st.warning("No player tracks were produced. Try a clearer/wider football clip or lower the confidence threshold.")
        st.stop()
    df=pd.DataFrame(records)
    # Assign exploratory team groups using appearance colour features where possible
    feature_cols=["h","s","v"]
    if len(df.track_id.unique()) >= 2:
        player_features=df.groupby("track_id")[feature_cols].mean()
        if len(player_features)>=2:
            labels=KMeans(n_clusters=2,random_state=42,n_init=10).fit_predict(player_features)
            team_map={int(pid):f"Team {chr(65+lab)}" for pid,lab in zip(player_features.index,labels)}
            df["team"]=df.track_id.map(team_map)
        else: df["team"]="Unassigned"
    else: df["team"]="Unassigned"

    # Screen-space displacement only: no metres/speed claimed without pitch calibration
    summaries=[]
    for pid,g in df.sort_values("time_sec").groupby("track_id"):
        g=g.drop_duplicates("time_sec")
        dx=np.diff(g.x_center_px.to_numpy()); dy=np.diff(g.y_foot_px.to_numpy())
        dist=float(np.sum(np.sqrt(dx*dx+dy*dy))) if len(g)>1 else 0
        summaries.append({"Player ID":int(pid),"Team":g.team.iloc[0],"Frames tracked":len(g),
                          "First seen (s)":round(float(g.time_sec.min()),2),
                          "Last seen (s)":round(float(g.time_sec.max()),2),
                          "Screen movement (pixels)":round(dist,1)})
    summary=pd.DataFrame(summaries).sort_values("Frames tracked",ascending=False)
    csv_path=os.path.join(tmpdir,"tracking_log.csv"); metrics_path=os.path.join(tmpdir,"player_metrics.csv")
    df.to_csv(csv_path,index=False); summary.to_csv(metrics_path,index=False)
    # Heatmap from observed image-space player foot positions
    fig,ax=plt.subplots(figsize=(10,5))
    ax.hist2d(df.x_center_px,df.y_foot_px,bins=(40,25),range=[[0,width],[0,height]],cmap="inferno")
    ax.set_xlim(0,width); ax.set_ylim(height,0); ax.set_title("Player position density (image space)")
    ax.set_xlabel("Image X (pixels)"); ax.set_ylabel("Image Y (pixels)")
    heat_path=os.path.join(tmpdir,"position_heatmap.png"); fig.tight_layout(); fig.savefig(heat_path,dpi=140); plt.close(fig)
    # bundle
    bundle=os.path.join(tmpdir,"Smart_Pitch_Results.zip")
    with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
        for p in [output_path,csv_path,metrics_path,heat_path]: z.write(p,arcname=os.path.basename(p))
    st.session_state["results"]={"summary":summary,"tracking":df,"video":output_path,"heatmap":heat_path,"zip":bundle,
                                 "players":int(df.track_id.nunique()),"frames":processed,"duration":limit_frame/fps}

if "results" in st.session_state:
    r=st.session_state["results"]
    st.divider(); st.subheader("2. Match analysis results")
    a,b,c=st.columns(3)
    a.metric("Tracked player IDs",r["players"])
    b.metric("Processed frames",r["frames"])
    c.metric("Analysed duration",f'{r["duration"]:.1f} sec')
    st.caption("Player IDs are temporary tracking identities, not verified real-world player names. Team grouping is estimated from kit-colour features.")
    left,right=st.columns([1.2,1])
    with left:
        st.markdown("#### Annotated match video")
        st.video(r["video"])
    with right:
        st.markdown("#### Position density")
        st.image(r["heatmap"],use_container_width=True)
    st.markdown("#### Player statistics")
    st.dataframe(r["summary"],use_container_width=True,hide_index=True)
    st.download_button("⬇ Download all results (ZIP)",open(r["zip"],"rb"),file_name="Smart_Pitch_Results.zip",mime="application/zip",use_container_width=True)
    st.warning("Movement is reported in image pixels, not metres. Accurate distance, speed, sprint and pitch-zone metrics require validated four-point pitch calibration and the original project-specific processing logic. This starter web version does not claim those measurements.")
