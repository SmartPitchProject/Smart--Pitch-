# =====================================================================
#  SMART PITCH - AI Football Analytics   (single Google Colab cell)
#  1) run this cell   2) upload the match video   3) click the 4 pitch corners
# =====================================================================

# ------------------------------ SETTINGS -----------------------------
VIDEO_PATH   = None        # None = ask for an upload. Or a path, e.g. "/content/drive/MyDrive/match.mp4"
SECONDS      = 60          # analyse the first N seconds (None = whole video)
STRIDE       = 2           # analyse every Nth frame (1 = most precise, 3 = fastest)
MODEL        = "yolov8m.pt"  # yolov8s.pt is faster, yolov8l.pt is more accurate
TILE         = 1280        # detection tile size in px (smaller tiles = bigger players for YOLO)
CONF         = 0.25        # detection confidence
MARGIN_M     = 1.0         # keep detections this many metres outside the clicked area
JERSEY_OCR   = True        # try to read shirt numbers (works only if players are big enough)
OCR_MIN_H    = 55          # minimum player height in px to attempt number reading
# ---------------------------------------------------------------------

import os, sys, math, time, json, base64, sqlite3, subprocess, random
from collections import Counter


def ensure_deps():
    need = []
    for mod, pkg in [("ultralytics", "ultralytics"), ("deep_sort_realtime", "deep-sort-realtime"),
                     ("imageio_ffmpeg", "imageio-ffmpeg")] + ([("easyocr", "easyocr")] if JERSEY_OCR else []):
        try:
            __import__(mod)
        except ImportError:
            need.append(pkg)
    if need:
        print("Installing:", ", ".join(need), "...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)


import numpy as np
import pandas as pd
import cv2
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

OUT_DIR = "/content/smartpitch_output" if os.path.isdir("/content") else "smartpitch_output"
TEAM_COL = {0: (255, 140, 40), 1: (60, 60, 230), -1: (0, 215, 255)}   # BGR: team A blue, team B red, other yellow
TEAM_NAME = {0: "Team A (blue)", 1: "Team B (red)", -1: "Other"}


# ============================ 1. INPUT ================================
def get_video():
    if VIDEO_PATH and os.path.exists(VIDEO_PATH):
        return VIDEO_PATH
    from google.colab import files
    print("Please upload the match video you want to analyse:")
    up = files.upload()
    return next(iter(up))


_JS = """
async function spPick(b64, w, h) {
  const div = document.createElement('div');
  const msg = document.createElement('div'); msg.style.cssText = 'font:16px sans-serif;margin:6px 0';
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h; cv.style.cssText = 'cursor:crosshair;max-width:100%';
  const btn = document.createElement('button'); btn.textContent = 'Reset points'; btn.style.margin = '6px 0';
  div.appendChild(msg); div.appendChild(cv); div.appendChild(btn); document.body.appendChild(div);
  const ctx = cv.getContext('2d'); const img = new Image(); img.src = 'data:image/jpeg;base64,' + b64;
  await new Promise(r => img.onload = r);
  const names = ['TOP-LEFT', 'TOP-RIGHT', 'BOTTOM-RIGHT', 'BOTTOM-LEFT']; let pts = [];
  function draw() {
    ctx.drawImage(img, 0, 0); ctx.lineWidth = 3; ctx.strokeStyle = 'yellow';
    if (pts.length > 1) { ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
      for (const p of pts.slice(1)) ctx.lineTo(p[0], p[1]); if (pts.length == 4) ctx.closePath(); ctx.stroke(); }
    pts.forEach((p, i) => { ctx.fillStyle = 'red'; ctx.beginPath(); ctx.arc(p[0], p[1], 6, 0, 6.2832); ctx.fill();
      ctx.fillStyle = 'white'; ctx.font = '18px sans-serif'; ctx.fillText(String(i + 1), p[0] + 9, p[1] - 9); });
    msg.textContent = pts.length < 4 ? 'Click corner ' + (pts.length + 1) + ' of 4: ' + names[pts.length] : 'Done!';
  }
  draw();
  return await new Promise(resolve => {
    cv.onclick = e => { if (pts.length >= 4) return; const r = cv.getBoundingClientRect();
      pts.push([(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height]); draw();
      if (pts.length == 4) setTimeout(() => { div.remove(); resolve(JSON.stringify(pts)); }, 400); };
    btn.onclick = () => { pts = []; draw(); };
  });
}
"""


def pick_corners(frame):
    """Click the 4 corners of a rectangle of known size: top-left, top-right, bottom-right, bottom-left."""
    h, w = frame.shape[:2]
    dw = min(1100, w); k = w / dw
    small = cv2.resize(frame, (dw, int(h / k)))
    print("\nCALIBRATION: click 4 corners of the pitch in this order: TOP-LEFT, TOP-RIGHT, BOTTOM-RIGHT, BOTTOM-LEFT.")
    print("If the whole pitch is not visible, click a rectangle of known size (e.g. a penalty area) and enter its size next.")
    try:
        from IPython.display import display, Javascript
        from google.colab.output import eval_js
        b64 = base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])[1]).decode()
        display(Javascript(_JS))
        try:
            res = eval_js(f"spPick('{b64}', {small.shape[1]}, {small.shape[0]})", timeout_sec=1800)
        except TypeError:
            res = eval_js(f"spPick('{b64}', {small.shape[1]}, {small.shape[0]})")
        return [(x * k, y * k) for x, y in json.loads(res)]
    except Exception as e:
        print("(Click widget not available:", e, ")")
        txt = input("Type the 4 corners in the ORIGINAL video pixels as: x,y x,y x,y x,y  > ")
        pts = [tuple(float(v) for v in p.split(",")) for p in txt.split()]
        assert len(pts) == 4, "Need exactly 4 points"
        return pts


def ask_size():
    t = input("Real size of the clicked rectangle in metres, LENGTH x WIDTH [default 105x68] > ").strip().lower()
    if not t:
        return 105.0, 68.0
    a, b = t.replace(",", "x").split("x")
    return float(a), float(b)


# ============================ 2. GEOMETRY =============================
class PitchMap:
    def __init__(self, corners, L, W):
        self.src = np.float32(corners).reshape(4, 2)
        self.L, self.W = float(L), float(W)
        dst = np.float32([[0, 0], [L, 0], [L, W], [0, W]])
        self.H = cv2.getPerspectiveTransform(self.src, dst)

    def to_pitch(self, pts):
        pts = np.float32(pts).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2) if len(pts) else np.zeros((0, 2))

    def inside(self, xy, m=0.0):
        return (xy[:, 0] >= -m) & (xy[:, 0] <= self.L + m) & (xy[:, 1] >= -m) & (xy[:, 1] <= self.W + m)


# ============================ 3. DETECTION ============================
class TiledDetector:
    """YOLOv8 run on overlapping tiles of the pitch area, so small / far players become bigger."""

    def __init__(self, corners, frame_shape):
        from ultralytics import YOLO
        import torch
        self.model = YOLO(MODEL)
        self.dev = 0 if torch.cuda.is_available() else "cpu"
        self.half = self.dev != "cpu"
        h, w = frame_shape[:2]
        c = np.array(corners)
        x0, x1, y0, y1 = c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max()
        mx, my = 0.05 * (x1 - x0), 0.15 * (y1 - y0)
        self.roi = (int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(w, x1 + mx)), int(min(h, y1 + my * 0.4)))
        cw, ch = self.roi[2] - self.roi[0], self.roi[3] - self.roi[1]
        tw, th = min(TILE, cw), min(TILE, ch)
        nx = 1 if cw <= tw else math.ceil((cw - tw) / (tw * 0.85)) + 1
        ny = 1 if ch <= th else math.ceil((ch - th) / (th * 0.85)) + 1
        self.tw, self.th = tw, th
        self.tiles = [(int(x), int(y)) for y in np.linspace(0, ch - th, ny) for x in np.linspace(0, cw - tw, nx)]
        print(f"Detector: {MODEL} on {len(self.tiles)} tile(s) of {tw}x{th}px over the pitch area, device={'GPU' if self.half else 'CPU'}")

    def _predict(self, imgs):
        return self.model.predict(imgs, imgsz=TILE, conf=CONF, classes=[0, 32], device=self.dev,
                                  half=self.half, verbose=False)

    def detect(self, frame):
        x0, y0, x1, y1 = self.roi
        crop = frame[y0:y1, x0:x1]
        imgs = [crop[ya:ya + self.th, xa:xa + self.tw] for xa, ya in self.tiles]
        try:
            res = self._predict(imgs)
        except Exception as e:
            print("GPU failed, using CPU:", e)
            self.dev, self.half = "cpu", False
            res = self._predict(imgs)
        boxes, scores, cls = [], [], []
        for r, (xa, ya) in zip(res, self.tiles):
            if r.boxes is None or not len(r.boxes):
                continue
            for bb, cc, kk in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                boxes.append([bb[0] + xa + x0, bb[1] + ya + y0, bb[2] + xa + x0, bb[3] + ya + y0])
                scores.append(float(cc)); cls.append(int(kk))
        persons, ball = [], None
        pi = [i for i, k in enumerate(cls) if k == 0 and (boxes[i][3] - boxes[i][1]) >= 12]
        if pi:
            xywh = [[boxes[i][0], boxes[i][1], boxes[i][2] - boxes[i][0], boxes[i][3] - boxes[i][1]] for i in pi]
            keep = cv2.dnn.NMSBoxes(xywh, [scores[i] for i in pi], CONF, 0.5)
            for j in np.array(keep).flatten():
                i = pi[int(j)]
                persons.append((*boxes[i], scores[i]))
        for i, k in enumerate(cls):
            if k == 32 and (ball is None or scores[i] > ball[2]):
                ball = ((boxes[i][0] + boxes[i][2]) / 2, (boxes[i][1] + boxes[i][3]) / 2, scores[i])
        return persons, ball


# ======================= 4. TRACKING + APPEARANCE =====================
def _torso(frame, box, a=0.15, b=0.55):
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = y2 - y1, x2 - x1
    return frame[max(0, y1 + int(a * h)):max(1, y1 + int(b * h)), max(0, x1 + int(.2 * w)):max(1, x2 - int(.2 * w))]


def _mask(hsv):
    grass = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] > 40)
    return ((~grass) & (hsv[..., 2] > 25)).astype(np.uint8) * 255


def appearance_embedding(frame, box):
    crop = _torso(frame, box)
    fb = np.ones(32, np.float32) / np.sqrt(32)
    if crop.size == 0:
        return fb
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    m = _mask(hsv)
    hist = cv2.calcHist([hsv], [0, 1], m if m.sum() else None, [8, 4], [0, 180, 0, 256]).flatten()
    n = np.linalg.norm(hist)
    return (hist / n).astype(np.float32) if n > 0 else fb


def jersey_color(frame, box):
    crop = _torso(frame, box, 0.2, 0.5)
    if crop.size == 0:
        return None
    m = _mask(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)) > 0
    if m.sum() < 8:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)[m.reshape(-1)].astype(float)
    lab[:, 0] *= 0.7            # lighting matters less than the actual colour
    return lab.mean(axis=0)


def _ensure_deep_sort_installed_without_opencv():
    """Install DeepSORT package code only, using the already-installed headless cv2."""
    try:
        import deep_sort_realtime  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        if exc.name != "deep_sort_realtime":
            raise

    print("Installing DeepSORT without its duplicate opencv-python dependency...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "deep-sort-realtime==1.3.2"],
        check=True,
    )
    import importlib
    importlib.invalidate_caches()


class PlayerTracker:
    def __init__(self):
        _ensure_deep_sort_installed_without_opencv()
        from deep_sort_realtime.deepsort_tracker import DeepSort
        self.ds = DeepSort(max_age=40, n_init=2, max_cosine_distance=0.4, nms_max_overlap=1.0, embedder=None,
                           max_iou_distance=0.9, gating_only_position=True)

    def update(self, frame, persons):
        bbs = [([x1, y1, x2 - x1, y2 - y1], c, "person") for x1, y1, x2, y2, c in persons]
        tr = self.ds.update_tracks(bbs, embeds=[appearance_embedding(frame, p[:4]) for p in persons], frame=frame)
        out = []
        for t in tr:
            if t.is_confirmed() and t.time_since_update == 0:
                l, tp, r, b = t.to_ltrb()
                out.append((int(t.track_id), float(l), float(tp), float(r), float(b)))
        return out


def _ensure_easyocr_installed_without_opencv():
    """Install EasyOCR code only; OpenCV is supplied by the single opencv-python wheel."""
    try:
        import easyocr  # noqa: F401
        return
    except ModuleNotFoundError as exc:
        if exc.name != "easyocr":
            raise

    print("Installing EasyOCR without its duplicate OpenCV wheel...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "easyocr==1.7.2"],
        check=True,
    )
    import importlib
    importlib.invalidate_caches()


class JerseyReader:
    """Reads shirt numbers with EasyOCR. Only attempted on big enough players."""

    def __init__(self):
        import easyocr, torch
        self.r = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)

    def read(self, frame, box):
        x1, y1, x2, y2 = box
        if y2 - y1 < OCR_MIN_H:
            return None
        crop = _torso(frame, box, 0.15, 0.65)
        if crop.size == 0:
            return None
        s = 160 / crop.shape[0]
        g = cv2.cvtColor(cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
        g = cv2.createCLAHE(2.0, (4, 4)).apply(g)
        best = None
        for _, txt, cf in self.r.readtext(g, allowlist="0123456789", detail=1, paragraph=False):
            if 1 <= len(txt) <= 2 and 1 <= int(txt) <= 99 and cf >= 0.5 and (best is None or cf > best[1]):
                best = (int(txt), float(cf))
        return best


# ====================== 5. PASS 1: DETECT + TRACK =====================
def process_video(path, pm, det, ocr):
    from tqdm.auto import tqdm
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    last = min(total, int(SECONDS * fps)) if (SECONDS and total) else (int(SECONDS * fps) if SECONDS else total)
    tracker = PlayerTracker()
    rows, balls, feats, votes = [], [], {}, {}
    t0, i, n_proc = time.time(), -1, 0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    bar = tqdm(total=max(1, (last or 1) // STRIDE), desc="Detecting & tracking")
    while True:
        if last and i + 1 >= last:
            break
        if not cap.grab():
            break
        i += 1
        if i % STRIDE:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        persons, ball = det.detect(frame)
        if persons:
            feet = np.array([[(p[0] + p[2]) / 2, p[3]] for p in persons])
            keep = pm.inside(pm.to_pitch(feet), MARGIN_M)
            persons = [p for p, k in zip(persons, keep) if k]
        ocr_calls = 0
        for tid, x1, y1, x2, y2 in tracker.update(frame, persons):
            m = pm.to_pitch([[(x1 + x2) / 2, y2]])[0]
            rows.append((i, tid, x1, y1, x2, y2, m[0], m[1]))
            c = jersey_color(frame, (x1, y1, x2, y2))
            if c is not None:
                feats.setdefault(tid, []).append(c)
            if ocr and ocr_calls < 6 and n_proc % 6 == 0 and (y2 - y1) >= OCR_MIN_H:
                v = votes.setdefault(tid, Counter())
                if not v or v.most_common(1)[0][1] < 6:
                    r = ocr.read(frame, (x1, y1, x2, y2)); ocr_calls += 1
                    if r:
                        v[r[0]] += r[1]
        if ball is not None:
            m = pm.to_pitch([[ball[0], ball[1]]])[0]
            balls.append((i, ball[0], ball[1], ball[2], m[0], m[1]))
        n_proc += 1
        bar.update(1)
    bar.close(); cap.release()
    tr = pd.DataFrame(rows, columns=["frame", "tid", "x1", "y1", "x2", "y2", "mx", "my"])
    bl = pd.DataFrame(balls, columns=["frame", "x", "y", "conf", "mx", "my"])
    return dict(fps=fps, tracks=tr, ball=bl, feats=feats, votes=votes, seconds=time.time() - t0, size=size)


# ================= 6. TEAMS, ID STITCHING, SHIRT NUMBERS ==============
def assign_teams(feats, min_samples=5):
    tids = [t for t, v in feats.items() if len(v) >= min_samples]
    out = {t: -1 for t in feats}
    if len(tids) < 2:
        return out
    X = np.array([np.median(np.array(feats[t]), axis=0) for t in tids])
    km = KMeans(2, n_init=10, random_state=0).fit(X)
    d = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
    thr = np.median(d) + 3.0 * max(np.median(np.abs(d - np.median(d))) * 1.4826, 1.0)
    for t, lab, di in zip(tids, km.labels_, d):
        out[t] = int(lab) if di <= thr else -1
    return out


def stitch(tracks, team, fps, max_gap_s=4.0, vmax=7.5):
    """Join tracklets that are the same player: same team, started right after another ended, close in space."""
    info = {}
    for tid, d in tracks.sort_values("frame").groupby("tid"):
        info[tid] = (d.frame.iloc[0], d.frame.iloc[-1], d[["mx", "my"]].iloc[:3].mean().values, d[["mx", "my"]].iloc[-3:].mean().values)
    order = sorted(info, key=lambda t: info[t][0])
    nxt, prv = {}, {}
    for b in order:
        sb, pb = info[b][0], info[b][2]
        best = None
        for a in order:
            if a == b or a in nxt or info[a][1] >= sb or team.get(a, -1) != team.get(b, -1):
                continue
            gap = (sb - info[a][1]) / fps
            if gap > max_gap_s:
                continue
            dist = float(np.hypot(*(info[a][3] - pb)))
            if dist <= 2.0 + vmax * gap and (best is None or dist < best[0]):
                best = (dist, a)
        if best:
            nxt[best[1]] = b; prv[b] = best[1]
    new = {}
    for t in order:
        if t in prv:
            continue
        cur = t
        while True:
            new[cur] = t
            if cur not in nxt:
                break
            cur = nxt[cur]
    return new


def resolve_identities(data):
    tr, fps = data["tracks"], data["fps"]
    team_raw = assign_teams(data["feats"])
    new = stitch(tr, team_raw, fps)
    tr["pid"] = tr.tid.map(new)
    # team per merged player = majority over its rows
    team = tr.assign(t=tr.tid.map(lambda t: team_raw.get(t, -1))).groupby("pid").t.agg(lambda s: s.mode().iloc[0]).to_dict()
    span = tr.groupby("pid").frame.agg(["min", "max"]).to_dict("index")

    def numbers():
        agg = {}
        for tid, c in data["votes"].items():
            agg.setdefault(tr.loc[tr.tid == tid, "pid"].iloc[0] if (tr.tid == tid).any() else None, Counter()).update(c)
        agg.pop(None, None)
        num = {}
        for pid, c in agg.items():
            if c:  # empty Counter = nothing was read (this caused the IndexError)
                n, sc = c.most_common(1)[0]
                sure = sc >= 1.5 and sc / sum(c.values()) >= 0.6
                num[pid] = (n, sc, sure)  # weak readings are kept too
        return num

    num = numbers()
    # same shirt number + same team + never on screen together => same player
    groups = {}
    for pid, (n, _, sure) in num.items():
        if sure:  # merge players only on confident readings
            groups.setdefault((team.get(pid, -1), n), []).append(pid)
    remap = {}
    for ids in groups.values():
        ids.sort(key=lambda p: span[p]["min"]); end = span[ids[0]]["max"]
        for p in ids[1:]:
            if span[p]["min"] > end:
                remap[p] = ids[0]; end = span[p]["max"]
    if remap:
        tr["pid"] = tr.pid.map(lambda p: remap.get(p, p))
        team = tr.assign(t=tr.tid.map(lambda t: team_raw.get(t, -1))).groupby("pid").t.agg(lambda s: s.mode().iloc[0]).to_dict()
        num = numbers()
    best = {}
    for pid, (n, sc, sure) in num.items():
        k = (team.get(pid, -1), n)
        if k not in best or (sure, sc) > best[k][1]:
            best[k] = (pid, (sure, sc))
    jersey = {pid: n for (_, n), (pid, _) in best.items()}
    # no readable number at all -> random number (unused in that team), marked with "?"
    for pid in tr.pid.unique():
        if pid not in jersey:
            tm = team.get(pid, -1)
            used = {str(v).rstrip("?") for p, v in jersey.items() if team.get(p, -1) == tm}
            free = [n for n in range(1, 100) if str(n) not in used]
            jersey[pid] = f"{random.choice(free or range(1, 100))}?"
    data["team"], data["jersey"] = team, jersey
    data["tracks"] = tr
    return data


def label_of(data, pid):
    return f"#{data['jersey'][pid]}" if pid in data["jersey"] else f"ID {pid}"


# ======================== 7. METRICS + CONTROLZONE ====================
def _runs(mask, dt, min_s):
    n, tot, cur = 0, 0.0, 0
    for v in list(mask) + [False]:
        if v:
            cur += 1
        else:
            if cur * dt >= min_s:
                n += 1; tot += cur * dt
            cur = 0
    return n, tot


def player_table(data, min_seconds=3.0, smooth_s=0.6, max_kmh=36.0, sprint_kmh=20.0):
    fps = data["fps"]; eff = fps / STRIDE
    win = max(3, int(round(smooth_s * eff)))
    rows = []
    for pid, g in data["tracks"].groupby("pid"):
        g = g.sort_values("frame")
        dur = (g.frame.max() - g.frame.min()) / fps
        if dur < min_seconds or len(g) < 4:
            continue
        t = g.frame.values / fps
        xy = g[["mx", "my"]].rolling(win, center=True, min_periods=1).mean().values
        dt = np.diff(t); d = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
        kmh = d / np.maximum(dt, 1e-6) * 3.6
        ok = (dt <= 1.0) & (kmh <= max_kmh)
        v = pd.Series(np.where(ok, kmh, np.nan))
        step = float(np.median(dt))
        v1 = v.rolling(max(1, int(round(1.0 / step))), min_periods=1).mean()
        ns, ts = _runs((v1 >= sprint_kmh).values, step, 1.0)
        rows.append({"player": label_of(data, pid), "team": TEAM_NAME[data["team"].get(pid, -1)], "pid": int(pid),
                     "seconds_tracked": round(float(ok.sum() * step), 1), "coverage_pct": round(100 * ok.sum() * step / max(dur, 1e-6)),
                     "distance_m": round(float(d[ok].sum()), 1), "avg_kmh": round(float(np.nanmean(v)), 1) if ok.any() else 0.0,
                     "top_kmh": round(float(v1.max()), 1) if ok.any() else 0.0, "sprints": ns, "sprint_seconds": round(ts, 1)})
    return pd.DataFrame(rows).sort_values("distance_m", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def heatmap(xy, L, W, res=5):
    nx, ny = int(L * res), int(W * res)
    if len(xy) == 0:
        return np.zeros((ny, nx))
    h, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=[nx, ny], range=[[0, L], [0, W]])
    h = gaussian_filter(h.T, max(1.0, 0.035 * L) * res)
    return h / h.max() if h.max() > 0 else h


def controlzone(data, L, W, max_samples=250, min_per_team=3):
    t = data["tracks"].copy(); t["team"] = t.pid.map(lambda p: data["team"].get(p, -1))
    groups = t[t.team.isin([0, 1])].groupby("frame")
    frames = [f for f, g in groups if (g.team == 0).sum() >= min_per_team and (g.team == 1).sum() >= min_per_team]
    if not frames:
        return None
    frames = frames[::max(1, len(frames) // max_samples)]
    gx, gy = np.meshgrid(np.arange(0.5, L, 1.0), np.arange(0.5, W, 1.0))
    grid = np.c_[gx.ravel(), gy.ravel()]
    acc, tl, shape = None, [], []
    for f in frames:
        g = groups.get_group(f); lab = g.team.values
        _, idx = cKDTree(g[["mx", "my"]].values).query(grid)
        m = lab[idx].reshape(gy.shape)
        acc = (m == 0).astype(float) if acc is None else acc + (m == 0)
        tl.append({"time_s": f / data["fps"], "team_A_share": float((m == 0).mean())})
        for tm in (0, 1):
            p = g[g.team == tm]
            shape.append({"team": tm, "cx": p.mx.mean(), "n": len(p), "width": np.percentile(p.my, 90) - np.percentile(p.my, 10),
                          "depth": np.percentile(p.mx, 90) - np.percentile(p.mx, 10), "xs": sorted(p.mx.values)})
    share0 = acc / len(frames)
    sh = pd.DataFrame(shape)
    left = int(sh.groupby("team").cx.mean().idxmin())          # team that sits lower on x defends the goal at x = 0
    line = {}
    for tm in (0, 1):
        vals = []
        for _, r in sh[sh.team == tm].iterrows():
            if r["n"] >= 6:
                xs = np.array(r["xs"]); d = xs if tm == left else L - xs
                vals.append(np.sort(d)[1:5].mean())
        line[tm] = float(np.mean(vals)) if vals else float("nan")
    return dict(map=share0, territory={0: float(share0.mean()), 1: float(1 - share0.mean())}, timeline=pd.DataFrame(tl),
                shape={tm: (float(sh[sh.team == tm].width.mean()), float(sh[sh.team == tm].depth.mean())) for tm in (0, 1)},
                line=line)


# ============================ 8. PLOTS / REPORT =======================
BG = "#0e1621"
HEAT_CMAP = LinearSegmentedColormap.from_list("sp_heat", [
    (0.00, (1.0, 1.0, 0.0, 0.00)), (0.20, (0.8, 1.0, 0.2, 0.40)), (0.45, (1.0, 0.92, 0.0, 0.75)),
    (0.70, (1.0, 0.55, 0.0, 0.88)), (1.00, (0.85, 0.05, 0.05, 0.95))])


def draw_pitch(ax, L, W):
    c, lw = "white", 1.6
    for i in range(10):  # grass stripes
        ax.add_patch(Rectangle((i * L / 10, 0), L / 10, W, color="#2f7d3a" if i % 2 else "#358c42", lw=0, zorder=0))

    def box(x, y, w, h):
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=c, lw=lw, zorder=3))

    box(0, 0, L, W)
    if abs(L - 105) < 6 and abs(W - 68) < 6:
        ax.plot([L / 2, L / 2], [0, W], color=c, lw=lw, zorder=3)
        ax.add_patch(Circle((L / 2, W / 2), 9.15, fill=False, ec=c, lw=lw, zorder=3))
        ax.add_patch(Circle((L / 2, W / 2), 0.4, color=c, zorder=3))
        for x0, s in ((0, 1), (L, -1)):
            box(x0 if s > 0 else L - 16.5, W / 2 - 20.16, 16.5, 40.32)
            box(x0 if s > 0 else L - 5.5, W / 2 - 9.16, 5.5, 18.32)
            box(-2 if s > 0 else L, W / 2 - 3.66, 2, 7.32)  # goal
            ax.add_patch(Circle((x0 + s * 11, W / 2), 0.4, color=c, zorder=3))
            ax.add_patch(Arc((x0 + s * 11, W / 2), 18.3, 18.3, theta1=-53 if s > 0 else 127,
                             theta2=53 if s > 0 else 233, color=c, lw=lw, zorder=3))
    m = 0.03 * L
    ax.set_xlim(-m, L + m); ax.set_ylim(W + m, -m); ax.set_aspect("equal"); ax.axis("off")


def _pitch_fig(L, W, title):
    fig, ax = plt.subplots(figsize=(9, 9 * W / L + 1.6), facecolor=BG, layout="constrained")
    draw_pitch(ax, L, W)
    ax.set_title(title, color="white", fontsize=15, weight="bold", pad=10)
    return fig, ax


def _legend(fig, ax, im, ticks, labels):
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.45, aspect=35, pad=0.02, ticks=ticks)
    cb.ax.set_xticklabels(labels, color="white")
    cb.ax.tick_params(length=0)
    cb.ax.set_facecolor("#358c42")
    cb.outline.set_visible(False)


def heat_fig(xy, L, W, title):
    fig, ax = _pitch_fig(L, W, title)
    im = ax.imshow(heatmap(xy, L, W), extent=[0, L, W, 0], cmap=HEAT_CMAP, vmin=0, vmax=1,
                   interpolation="bilinear", zorder=1)
    _legend(fig, ax, im, [0.08, 0.92], ["Low activity", "High activity"])
    return fig


def control_fig(cz, L, W):
    fig, ax = _pitch_fig(L, W, f"ControlZone: Team A {cz['territory'][0]*100:.0f}% | Team B {cz['territory'][1]*100:.0f}%")
    im = ax.imshow(cz["map"], extent=[0, L, W, 0], cmap="coolwarm_r", alpha=0.75, vmin=0, vmax=1,
                   interpolation="bicubic", zorder=1)
    _legend(fig, ax, im, [0.1, 0.9], ["Team B (red)", "Team A (blue)"])
    return fig


def quality(data):
    tr = data["tracks"]
    per = tr.groupby("frame").pid.nunique()
    life = tr.groupby("pid").frame.agg(lambda s: (s.max() - s.min()) / data["fps"])
    return dict(avg_per_frame=float(per.mean()), max_per_frame=int(per.max()), players=int(tr.pid.nunique()),
                raw_ids=int(tr.tid.nunique()), median_life=float(life.median()))


def build_pdf(path, data, table, cz, q, L, W):
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        fig, ax = plt.subplots(figsize=(8.27, 11.69)); ax.axis("off")
        ax.text(0.02, 0.97, "Smart Pitch - Match Analysis Report", fontsize=18, weight="bold", va="top")
        ax.text(0.02, 0.93, f"Players tracked: {q['players']} (raw IDs {q['raw_ids']}) | avg {q['avg_per_frame']:.1f} players/frame", fontsize=10, va="top")
        if len(table):
            t = table.head(14)[["player", "team", "distance_m", "avg_kmh", "top_kmh", "sprints"]]
            tb = ax.table(cellText=t.values, colLabels=["Player", "Team", "Dist (m)", "Avg km/h", "Top km/h", "Sprints"], bbox=[0.02, 0.45, 0.96, 0.43], cellLoc="center")
            tb.auto_set_font_size(False); tb.set_fontsize(9)
        if cz:
            ax.text(0.02, 0.40, f"Territory: A {cz['territory'][0]*100:.1f}% | B {cz['territory'][1]*100:.1f}%\n"
                    f"Shape (width x depth): A {cz['shape'][0][0]:.0f}x{cz['shape'][0][1]:.0f} m | B {cz['shape'][1][0]:.0f}x{cz['shape'][1][1]:.0f} m\n"
                    f"Defensive line height: A {cz['line'][0]:.1f} m | B {cz['line'][1]:.1f} m", fontsize=10, va="top")
        pdf.savefig(fig); plt.close(fig)
        tr = data["tracks"]
        for tm in (0, 1):
            ids = [p for p, v in data["team"].items() if v == tm]
            xy = tr[tr.pid.isin(ids)][["mx", "my"]].values
            if len(xy):
                f = heat_fig(xy, L, W, f"Team heatmap - {TEAM_NAME[tm]}"); pdf.savefig(f); plt.close(f)
        if cz:
            f = control_fig(cz, L, W); pdf.savefig(f); plt.close(f)
        for _, r in table.head(6).iterrows():
            f = heat_fig(tr[tr.pid == r.pid][["mx", "my"]].values, L, W, f"Player {r.player} - {r.team}"); pdf.savefig(f); plt.close(f)


def save_db(path, data, table, cz):
    con = sqlite3.connect(path)
    t = data["tracks"].copy(); t["team"] = t.pid.map(lambda p: data["team"].get(p, -1)); t["time_s"] = t.frame / data["fps"]
    t.to_sql("tracking", con, if_exists="replace", index=False); table.to_sql("player_metrics", con, if_exists="replace", index=False)
    if cz:
        cz["timeline"].to_sql("control_timeline", con, if_exists="replace", index=False)
    con.close()


# ============================ 9. VIDEO RENDER =========================
def _badge(img, n, s):
    """Top-left badge: person icon + number of players currently tracked."""
    x, y, h = int(20 * s), int(20 * s), int(64 * s)
    txt = f"Tracked players: {n}"
    font, fs, th = cv2.FONT_HERSHEY_DUPLEX, 0.9 * s, max(1, int(2 * s))
    (tw, _), _ = cv2.getTextSize(txt, font, fs, th)
    w = int(h + tw + 40 * s)
    ov = img.copy()
    cv2.rectangle(ov, (x, y), (x + w, y + h), (30, 30, 30), -1)
    cv2.addWeighted(ov, 0.75, img, 0.25, 0, img)
    cx, cy = x + int(h * 0.5), y + int(h * 0.5)
    cv2.circle(img, (cx, cy - int(h * 0.14)), int(h * 0.14), (255, 255, 255), -1)                       # head
    cv2.ellipse(img, (cx, cy + int(h * 0.30)), (int(h * 0.24), int(h * 0.22)), 0, 180, 360, (255, 255, 255), -1)   # shoulders
    cv2.putText(img, txt, (x + h, y + int(h * 0.66)), font, fs, (255, 255, 255), th, cv2.LINE_AA)


def _minimap(L, W, width):
    sc = width / L
    img = np.full((int(W * sc), width, 3), (50, 125, 46), np.uint8)
    cv2.rectangle(img, (0, 0), (width - 1, img.shape[0] - 1), (255, 255, 255), 2)
    if abs(L - 105) < 6 and abs(W - 68) < 6:
        cv2.line(img, (width // 2, 0), (width // 2, img.shape[0]), (255, 255, 255), 1)
        cv2.circle(img, (width // 2, img.shape[0] // 2), int(9.15 * sc), (255, 255, 255), 1)
    return img, sc


def render_video(path, data, L, W, out_path):
    from tqdm.auto import tqdm
    w, h = data["size"]; s = w / 1920.0
    by = {f: g for f, g in data["tracks"].groupby("frame")}
    ball = {int(r.frame): r for r in data["ball"].itertuples()}
    base, sc = _minimap(L, W, int(0.26 * w))
    cap = cv2.VideoCapture(path)
    tmp = out_path + ".tmp.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), data["fps"] / STRIDE, (w, h))
    frames = sorted(set(by) | set(ball)); last = frames[-1] if frames else -1
    i = -1
    bar = tqdm(total=max(1, last // STRIDE + 1), desc="Rendering video")
    while i < last and cap.grab():
        i += 1
        if i % STRIDE:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        mm = base.copy(); n = 0
        if i in by:
            for r in by[i].itertuples():
                n += 1; tm = data["team"].get(r.pid, -1); col = TEAM_COL[tm]
                cv2.rectangle(frame, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), col, max(1, int(2 * s)))
                cv2.putText(frame, label_of(data, r.pid), (int(r.x1), max(12, int(r.y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s * 1.3, col, max(1, int(2 * s)), cv2.LINE_AA)
                cv2.circle(mm, (int(r.mx * sc), int(r.my * sc)), max(3, int(4 * s * 1.2)), col, -1)
        if i in ball:
            b = ball[i]
            cv2.circle(frame, (int(b.x), int(b.y)), int(9 * s), (255, 255, 255), 2)
            cv2.circle(mm, (int(b.mx * sc), int(b.my * sc)), max(2, int(3 * s)), (255, 255, 255), -1)
        mh, mw = mm.shape[:2]
        x0, y0 = (w - mw) // 2, h - mh - int(24 * s)                      # bottom centre
        if y0 >= 0 and x0 >= 0:
            frame[y0:y0 + mh, x0:x0 + mw] = cv2.addWeighted(frame[y0:y0 + mh, x0:x0 + mw], 0.25, mm, 0.75, 0)
        _badge(frame, n, s)
        vw.write(frame); bar.update(1)
    bar.close(); cap.release(); vw.release()
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    try:
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp, "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", out_path], check=True)
        os.remove(tmp)
    except Exception:
        os.replace(tmp, out_path)
    return out_path




# ========================== STREAMLIT ADAPTER ==========================
def run_colab_pipeline(video, corners, size, output_dir, seconds=None,
                       stride=None, model=None, confidence=None,
                       jersey_ocr=True, ocr_min_height=55, tile=1280,
                       progress_callback=None):
    """Run the original Colab analysis pipeline from a Streamlit upload."""
    global OUT_DIR, SECONDS, STRIDE, MODEL, CONF, JERSEY_OCR, OCR_MIN_H, TILE

    OUT_DIR = str(output_dir)
    SECONDS = SECONDS if seconds is None else seconds
    STRIDE = STRIDE if stride is None else int(stride)
    MODEL = MODEL if model is None else model
    CONF = CONF if confidence is None else float(confidence)
    JERSEY_OCR = bool(jersey_ocr)
    OCR_MIN_H = int(ocr_min_height)
    TILE = int(tile)

    os.makedirs(OUT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise IOError("Cannot open uploaded match video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IOError("Cannot read a calibration frame from the uploaded video.")

    pm = PitchMap(corners, float(size[0]), float(size[1]))
    det = TiledDetector(corners, frame.shape)

    ocr = None
    if JERSEY_OCR:
        try:
            _ensure_easyocr_installed_without_opencv()
            ocr = JerseyReader()
            print("Shirt-number reader ready.")
        except Exception as exc:
            print("Shirt-number reader unavailable, using tracker IDs:", exc)

    data = process_video(video, pm, det, ocr)
    if data["tracks"].empty:
        raise RuntimeError(
            "No players were tracked. Check the 4 pitch corners, confidence and video quality."
        )
    data = resolve_identities(data)
    table = player_table(data)
    cz = controlzone(data, float(size[0]), float(size[1]))
    q = quality(data)

    paths = {
        "csv": os.path.join(OUT_DIR, "player_metrics.csv"),
        "log": os.path.join(OUT_DIR, "tracking_log.csv"),
        "db": os.path.join(OUT_DIR, "smartpitch.db"),
        "pdf": os.path.join(OUT_DIR, "report.pdf"),
        "video": os.path.join(OUT_DIR, "annotated.mp4"),
        "preview": os.path.join(OUT_DIR, "preview.mp4"),
        "team_a_heatmap": os.path.join(OUT_DIR, "team_a_heatmap.png"),
        "team_b_heatmap": os.path.join(OUT_DIR, "team_b_heatmap.png"),
        "controlzone": os.path.join(OUT_DIR, "controlzone.png"),
        "timeline": os.path.join(OUT_DIR, "territory_timeline.png"),
    }

    table.to_csv(paths["csv"], index=False)
    data["tracks"].assign(
        team=data["tracks"].pid.map(lambda pid: data["team"].get(pid, -1))
    ).to_csv(paths["log"], index=False)
    save_db(paths["db"], data, table, cz)
    build_pdf(paths["pdf"], data, table, cz, q, float(size[0]), float(size[1]))
    render_video(video, data, float(size[0]), float(size[1]), paths["video"])

    # Standalone images mirror the figures shown by the original Colab notebook.
    for team_id, key in ((0, "team_a_heatmap"), (1, "team_b_heatmap")):
        pids = [pid for pid, team_id_value in data["team"].items()
                if team_id_value == team_id]
        xy = data["tracks"][data["tracks"].pid.isin(pids)][["mx", "my"]].values
        if len(xy):
            fig = heat_fig(xy, float(size[0]), float(size[1]),
                           f"Team heatmap - {TEAM_NAME[team_id]}")
            fig.savefig(paths[key], dpi=150, facecolor=fig.get_facecolor(),
                        bbox_inches="tight")
            plt.close(fig)

    if cz:
        fig = control_fig(cz, float(size[0]), float(size[1]))
        fig.savefig(paths["controlzone"], dpi=150,
                    facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        ax = cz["timeline"].set_index("time_s")["team_A_share"].plot(
            title="Team A territory over time", figsize=(9, 3)
        )
        ax.figure.savefig(paths["timeline"], dpi=150, bbox_inches="tight")
        plt.close(ax.figure)

    # Create individual heatmaps for the six highest-distance players, as in the report.
    player_heatmaps = []
    for rank, row in enumerate(table.head(6).itertuples(index=False), start=1):
        pid = int(row.pid)
        xy = data["tracks"][data["tracks"].pid == pid][["mx", "my"]].values
        fig = heat_fig(xy, float(size[0]), float(size[1]),
                       f"Player {row.player} - {row.team}")
        heat_path = os.path.join(OUT_DIR, f"player_heatmap_{rank}.png")
        fig.savefig(heat_path, dpi=150, facecolor=fig.get_facecolor(),
                    bbox_inches="tight")
        plt.close(fig)
        player_heatmaps.append(heat_path)

    zip_path = os.path.join(OUT_DIR, "Smart_Pitch_Colab_Results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for key in ("video", "pdf", "csv", "log", "db",
                    "team_a_heatmap", "team_b_heatmap", "controlzone", "timeline"):
            path = paths[key]
            if os.path.isfile(path):
                archive.write(path, arcname=os.path.basename(path))
        for path in player_heatmaps:
            if os.path.isfile(path):
                archive.write(path, arcname=os.path.basename(path))

    return {
        "data": data,
        "summary": table,
        "tracking": data["tracks"],
        "ball": data["ball"],
        "controlzone": cz,
        "quality": q,
        "video": paths["video"],
        "pdf": paths["pdf"],
        "csv": paths["csv"],
        "log": paths["log"],
        "db": paths["db"],
        "heatmap": paths["team_a_heatmap"],
        "team_a_heatmap": paths["team_a_heatmap"],
        "team_b_heatmap": paths["team_b_heatmap"],
        "controlzone_image": paths["controlzone"],
        "timeline": paths["timeline"],
        "player_heatmaps": player_heatmaps,
        "zip": zip_path,
        "players": q["players"],
        "raw_ids": q["raw_ids"],
        "avg_per_frame": q["avg_per_frame"],
        "peak_players_now": q["max_per_frame"],
        "frames": int(len(data["tracks"]["frame"].drop_duplicates())),
        "duration": float(data["seconds"]),
        "on_pitch_records": int(len(data["tracks"])),
        "field_length": float(size[0]),
        "field_width": float(size[1]),
    }
