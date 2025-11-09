#!/usr/bin/env python3
"""
Unified Raspberry Pi application:
- Reads frames from Wi-Fi CCTV (TC65) cameras via RTSP/HTTP
- Runs YOLOv8 locally for persons and vehicle detection
- Detects traffic light color by HSV ROI
- Serves dashboard via Flask + SocketIO (MJPEG + REST APIs)
- Logs events to SQLite (analytics & archive)
"""
import os
import time
import threading
import math
import sqlite3
import json
from collections import deque
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_socketio import SocketIO

# ---------- CONFIG (modify or set via ENV) ----------
# Camera IPs (in order: ped, veh, tl). You gave these IPs; optionally set via env.
CAM_IPS = os.getenv("SC_CAM_IPS", "192.168.137.224,192.168.137.194,192.168.137.180")
CAM_IPS = [ip.strip() for ip in CAM_IPS.split(",") if ip.strip()]

# Camera credentials (recommended: set via env instead of hardcoding)
CAM_USER = os.getenv("SC_CAM_USER", "Zantua017")
CAM_PASS = os.getenv("SC_CAM_PASS", "Zantua017")

# YOLO model path (default yolov8n)
YOLO_MODEL = os.getenv("SC_YOLO_MODEL", "yolov8n.pt")
YOLO_CONF = float(os.getenv("SC_YOLO_CONF", "0.25"))
YOLO_IMG_SZ = int(os.getenv("SC_YOLO_IMG", "640"))

# Visual / frame settings
FRAME_W = int(os.getenv("SC_FRAME_W", "640"))
FRAME_H = int(os.getenv("SC_FRAME_H", "360"))
FPS = int(os.getenv("SC_FPS", "8"))
PUBLISH_HZ = float(os.getenv("SC_PUBLISH_HZ", "6"))
JPEG_QUALITY = int(os.getenv("SC_JPEG_QUALITY", "60"))
LANE_Y = int(os.getenv("SC_LANE_Y", "250"))

# DB & logging
DB_PATH = os.getenv("SC_DB", "smart_crosswalk.db")
LOG_EVERY_SEC = int(os.getenv("SC_LOG_SEC", "30"))

# TL ROI (relative coords x,y,w,h)
TL_ROI_RAW = os.getenv("SC_TL_ROI", "0.35,0.10,0.30,0.60")
try:
    TL_ROI = tuple(map(float, TL_ROI_RAW.split(",")))
except Exception:
    TL_ROI = (0.35, 0.10, 0.30, 0.60)

# Vehicle pixels per metre (calibrate for your camera)
PPM = float(os.getenv("SC_VEH_PPM", "40.0"))
CLOSE_THRESH_M = float(os.getenv("SC_VEH_CLOSE_M", "6.0"))

# ---------- GLOBAL STATE ----------
latest_frames: Dict[str, Optional[np.ndarray]] = {"ped": None, "veh": None, "tl": None}
latest_jpegs: Dict[str, Optional[bytes]] = {"ped": None, "veh": None, "tl": None}
_state_lock = threading.Lock()

latest_status = {
    "ts": 0.0,
    "ped_count": 0,
    "veh_count": 0,
    "tl_color": "unknown",
    "nearest_vehicle_distance_m": 0.0,
    "avg_vehicle_speed_mps": 0.0,
    "action": "OFF",
    "scenario": "baseline",
    "board_veh": "OFF",
    "board_ped_l": "OFF",
    "board_ped_r": "OFF",
}

board_state = {
    "board_veh": "OFF",
    "board_ped_l": "OFF",
    "board_ped_r": "OFF",
    "scenario": "baseline"
}

# For analytics/logging
def init_db(path: str) -> None:
    con = sqlite3.connect(path)
    cur = con.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            ped_count INTEGER,
            veh_count INTEGER,
            tl_color TEXT,
            nearest_vehicle_distance_m REAL,
            avg_vehicle_speed_mps REAL,
            action TEXT,
            scenario TEXT
        );
        """
    )
    con.commit()
    con.close()

def log_event(path: str, ts: float, ped_count:int, veh_count:int, tl_color:str, nearest_m:float, avg_mps:float, action:str, scenario:str) -> None:
    con = sqlite3.connect(path)
    cur = con.cursor()
    cur.execute(
        "INSERT INTO events (ts, ped_count, veh_count, tl_color, nearest_vehicle_distance_m, avg_vehicle_speed_mps, action, scenario) VALUES (?,?,?,?,?,?,?,?)",
        (ts, ped_count, veh_count, tl_color, nearest_m, avg_mps, action, scenario)
    )
    con.commit()
    con.close()

# ---------- CAMERA STREAMING (RTSP/HTTP) ----------
def _candidate_urls_for_ip(ip: str) -> List[str]:
    """
    Return a list of candidate RTSP/HTTP URLs to try for a TC65-like camera.
    We'll try common path variants so the capture opens even if exact path unknown.
    """
    user = CAM_USER
    pw = CAM_PASS
    templates = [
        "rtsp://{u}:{p}@{ip}:554/stream1",
        "rtsp://{u}:{p}@{ip}:554/h264",
        "rtsp://{u}:{p}@{ip}:554/rtsp.sdp",
        "rtsp://{u}:{p}@{ip}:8554/live",
        "rtsp://{u}:{p}@{ip}:8554/stream",
        "http://{u}:{p}@{ip}/video",
        "http://{ip}/video",
        "http://{ip}:8080/video",
    ]
    return [t.format(u=user, p=pw, ip=ip) for t in templates]

class CameraStream:
    def __init__(self, ip: str, width: int, height: int, fps: int, name: str):
        self.ip = ip
        self.width = width
        self.height = height
        self.fps = fps
        self.name = name
        self.lock = threading.Lock()
        self.frame: Optional[np.ndarray] = None
        self.ret = False
        self.stopped = False
        self.cap = None
        self.read_interval = max(0.01, 1.0 / max(1, fps))
        self._open_and_start()

    def _open_and_start(self):
        # Try candidate urls
        urls = _candidate_urls_for_ip(self.ip)
        opened = False
        for url in urls:
            try:
                # prefer FFMPEG backend for RTSP
                self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                time.sleep(0.3)
                if self.cap is not None and self.cap.isOpened():
                    opened = True
                    print(f"[CAM-{self.name}] Opened: {url}")
                    break
                else:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
            except Exception:
                pass
        if not opened:
            # last chance: try raw ip with default device
            try:
                self.cap = cv2.VideoCapture(self.ip)
            except Exception:
                self.cap = None
            if not (self.cap and self.cap.isOpened()):
                print(f"[CAM-{self.name}] Failed to open any url for {self.ip}")
        # start reader thread
        threading.Thread(target=self._update, daemon=True).start()

    def _update(self):
        last_t = 0.0
        while not self.stopped:
            ok, frame = (False, None)
            try:
                if self.cap:
                    ok, frame = self.cap.read()
                else:
                    ok, frame = False, None
            except Exception:
                ok, frame = False, None
            now = time.time()
            if ok and frame is not None:
                # resize to requested resolution
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
                with self.lock:
                    self.ret = True
                    self.frame = frame
            # pace reading
            time.sleep(max(0.001, self.read_interval - max(0.0, time.time() - last_t)))
            last_t = now

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self.lock:
            return self.ret, None if self.frame is None else self.frame.copy()

    def stop(self):
        self.stopped = True
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass

# ---------- YOLO & Detection ----------
print("[APP] Loading YOLO model (CPU)...")
try:
    from ultralytics import YOLO
    model = YOLO(YOLO_MODEL)
    try:
        model.fuse()
    except Exception:
        pass
    print("[APP] YOLO loaded.")
except Exception as e:
    print("[APP] Failed to import ultralytics YOLO:", e)
    model = None

VEH_LABELS = {"bicycle", "car", "motorbike", "bus", "truck", "ambulance"}
PED_LABELS = {"person"}
EMERG_LABELS = {"ambulance", "fire engine", "firetruck", "fire_engine"}

def infer_once(fr: np.ndarray) -> List[Tuple[str, Tuple[int,int,int,int], float]]:
    if model is None:
        return []
    r = model.predict(fr, conf=YOLO_CONF, imgsz=YOLO_IMG_SZ, verbose=False, max_det=80)
    out = []
    r0 = r[0]
    names = r0.names
    for b in r0.boxes:
        cls_id = int(b.cls[0])
        label = names[cls_id].lower()
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        conf = float(b.conf[0])
        out.append((label, (x1, y1, x2, y2), conf))
    return out

# ---------- Helpers for encoding/display ----------
def encode_jpg(img: Optional[np.ndarray], q: int = JPEG_QUALITY) -> Optional[bytes]:
    if img is None:
        return None
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    return buf.tobytes() if ok else None

def detect_tl_color(frame: Optional[np.ndarray]) -> str:
    if frame is None: return "unknown"
    h, w = frame.shape[:2]
    x = int(w * TL_ROI[0]); y = int(h * TL_ROI[1])
    ww = int(w * TL_ROI[2]); hh = int(h * TL_ROI[3])
    roi = frame[y:y+hh, x:x+ww]
    if roi.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    def mask(lo, hi): return cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    red = cv2.bitwise_or(mask((0,120,120),(10,255,255)), mask((170,120,120),(180,255,255)))
    yellow = mask((15,120,120),(35,255,255))
    green = mask((40,70,70),(90,255,255))
    counts = {"red": int((red>0).sum()), "yellow": int((yellow>0).sum()), "green": int((green>0).sum())}
    best = max(counts, key=counts.get)
    return best if counts[best] > 50 else "unknown"

# ---------- Overlay drawing ----------
COLOR_RED = (0,0,255); COLOR_GRN=(0,255,0); COLOR_YEL=(0,255,255); COLOR_WHT=(255,255,255)

def draw_ped_overlay(img, det_p):
    vis = img.copy()
    cv2.putText(vis, f"Pedestrians: {len(det_p)}", (5,15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_GRN,1)
    for lab, (x1,y1,x2,y2), conf in det_p:
        cv2.rectangle(vis, (x1,y1),(x2,y2), COLOR_GRN, 2)
        cv2.putText(vis, f"{lab} {conf:.2f}", (x1+4, max(14,y1+14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_GRN, 1)
    return vis

def draw_veh_overlay(img, det_v, speeds_by_id=None, det_to_tid=None):
    vis = img.copy()
    cv2.putText(vis, f"Vehicles: {len(det_v)}", (5,15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_RED,1)
    # Draw lane line
    cv2.line(vis, (0, LANE_Y), (vis.shape[1], LANE_Y), COLOR_YEL, 2)
    for j, (lab, (x1,y1,x2,y2), conf) in enumerate(det_v):
        tid = det_to_tid.get(j) if det_to_tid else None
        speed = speeds_by_id.get(tid, 0.0) if speeds_by_id and tid is not None else 0.0
        kph = speed * 3.6
        if y2 < LANE_Y:
            dist_m = (LANE_Y - y2) / max(1e-6, PPM)
            dist_txt = f"{dist_m:.1f} m"
        else:
            dist_txt = "--"
        cv2.rectangle(vis, (x1,y1),(x2,y2), COLOR_RED,2)
        cv2.putText(vis, f"{kph:.0f}kph | {dist_txt}", (x1+4, max(14,y1+14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_RED,1)
    return vis

def draw_tl_overlay(img, tl_color):
    vis = img.copy()
    h,w = vis.shape[:2]
    x = int(w * TL_ROI[0]); y = int(h * TL_ROI[1]); ww = int(w * TL_ROI[2]); hh = int(h * TL_ROI[3])
    col = COLOR_WHT
    if tl_color == "red": col = COLOR_RED
    elif tl_color == "yellow": col = COLOR_YEL
    elif tl_color == "green": col = COLOR_GRN
    cv2.rectangle(vis, (x,y), (x+ww, y+hh), col, 2)
    cv2.putText(vis, tl_color.upper(), (x+6, y+18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    return vis

# ---------- Simple tracker (centroid) to estimate speeds ----------
@dataclass
class Track:
    id: int
    cls: str
    history: deque
    hits: int = 0

class CentroidTracker:
    def __init__(self, max_dist_px=120.0, max_age_s=1.0):
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}
        self.max_dist = max_dist_px
        self.max_age = max_age_s

    def update(self, detections, now):
        det_centroids = [(lab, ((x1+x2)//2, (y1+y2)//2)) for lab,(x1,y1,x2,y2) in detections]
        unmatched = list(range(len(det_centroids)))
        det_to_tid = {}
        for tid, tr in list(self.tracks.items()):
            best_j=None; best_d=1e9
            _, (lt, lx, ly) = tr.cls, tr.history[-1]
            for j in unmatched:
                lab,(cx,cy)=det_centroids[j]
                if lab != tr.cls: continue
                d = math.hypot(cx-lx, cy-ly)
                if d < best_d:
                    best_d, best_j = d, j
            if best_j is not None and best_d <= self.max_dist:
                lab,(cx,cy) = det_centroids[best_j]
                tr.history.append((now, cx, cy)); tr.hits += 1
                if len(tr.history)>30: tr.history.popleft()
                unmatched.remove(best_j); det_to_tid[best_j]=tid
        for j in unmatched:
            lab,(cx,cy) = det_centroids[j]
            tr = Track(id=self.next_id, cls=lab, history=deque(maxlen=30))
            tr.history.append((now, cx, cy)); tr.hits=1
            self.tracks[tr.id]=tr; det_to_tid[j]=tr.id; self.next_id+=1
        # prune
        to_del=[]
        for tid,tr in self.tracks.items():
            t0,_,_ = tr.history[-1]
            if now - t0 > self.max_age: to_del.append(tid)
        for tid in to_del: self.tracks.pop(tid,None)
        return det_to_tid

    def speeds_mps(self, ppm):
        out={}
        for tid,tr in self.tracks.items():
            if tr.hits < 3 or len(tr.history)<2: continue
            pts = list(tr.history)[-5:]
            ds=0.0; dt=0.0
            for (t1,x1,y1),(t2,x2,y2) in zip(pts, pts[1:]):
                ds += math.hypot(x2-x1, y2-y1)
                dt += (t2 - t1)
            if dt<=0: continue
            out[tid] = (ds / ppm) / dt
        return out

tracker = CentroidTracker()

# ---------- Flask + SocketIO app ----------
app = Flask(__name__, static_folder="static", static_url_path="")
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

def _encode_and_store(key, frame):
    with _state_lock:
        latest_frames[key] = frame.copy()
        latest_jpegs[key] = encode_jpg(frame, q=JPEG_QUALITY)
    try:
        socketio.emit(f"frame_{key}", {"ts": time.time()}, namespace="/realtime")
    except Exception:
        pass

def publish_status_from_loop(now_ts, ped_count, veh_count, tl_color, nearest_m, avg_mps, action=None, scenario=None, flags=None):
    if action is None or scenario is None:
        action, scenario = decide_scenario(now_ts, ped_count, veh_count, tl_color, flags or {})
    with _state_lock:
        latest_status.update({
            "ts": now_ts, "ped_count": ped_count, "veh_count": veh_count,
            "tl_color": tl_color, "nearest_vehicle_distance_m": nearest_m,
            "avg_vehicle_speed_mps": avg_mps, "action": action, "scenario": scenario
        })
        board_state["scenario"] = scenario
        latest_status["board_veh"] = board_state.get("board_veh", latest_status.get("board_veh", "OFF"))
        latest_status["board_ped_l"] = board_state.get("board_ped_l", latest_status.get("board_ped_l", "OFF"))
        latest_status["board_ped_r"] = board_state.get("board_ped_r", latest_status.get("board_ped_r", "OFF"))
    try:
        socketio.emit("status", latest_status, namespace="/realtime")
    except Exception:
        pass

# ----------------- Decision/Scenario logic (same behaviour as before) -----------------
def decide_scenario(now_ts, ped_count, veh_count, tl_color, flags):
    # emergency override
    if flags.get("ambulance", False): return ("STOP", "scenario_3_emergency")
    if flags.get("night", False) and ped_count >= 30 and veh_count <= 2 and tl_color == "green":
        return ("STOP", "scenario_1_night_ped")
    if flags.get("rush", False) and (5 <= ped_count <= 10) and veh_count >= 20 and tl_color == "red":
        return ("OFF", "scenario_2_rush_hold")
    if tl_color == "green" or tl_color == "yellow":
        return ("STOP", "baseline")
    if tl_color == "red":
        return ("GO", "baseline") if ped_count > 0 else ("OFF", "baseline")
    if ped_count > 0 and veh_count > 0:
        return ("STOP", "baseline")
    return ("OFF", "baseline")

# ----------------- MJPEG streaming endpoints -----------------
def mjpeg_stream(key):
    boundary = b"--frame"
    header = b"Content-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n"
    while True:
        with _state_lock:
            jpg = latest_jpegs.get(key)
        if jpg is None:
            socketio.sleep(0.03)
            continue
        yield boundary + b"\r\n" + header + jpg + b"\r\n"
        socketio.sleep(1.0 / max(1.0, PUBLISH_HZ))

@app.get("/stream/<cam>")
def stream_cam(cam):
    if cam not in ("ped","veh","tl"):
        return "unknown cam", 404
    return Response(mjpeg_stream(cam), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")

# ----------------- Analytics & Logs APIs (same shape as your original) -----------------
def _db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=3.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=3000;")
    return conn

def _safe_query_rows(sql, args=()):
    try:
        conn = _db_connect(); cur = conn.cursor(); cur.execute(sql, args); rows = cur.fetchall(); conn.close(); return rows
    except sqlite3.OperationalError as e:
        if "no such table" in str(e).lower(): return []
        raise

@app.get("/api/status_now")
def api_status_now():
    with _state_lock:
        return jsonify(latest_status)

@app.get("/api/analytics")
def api_analytics():
    now_ts = time.time()
    start_ts = now_ts - 10*60
    rows = _safe_query_rows(
        """
        SELECT strftime('%Y-%m-%d %H:%M', datetime(ts, 'unixepoch', 'localtime')) AS minute,
               AVG(ped_count) AS avg_ped,
               AVG(veh_count) AS avg_veh,
               SUM(CASE WHEN action = 'GO' THEN 1 ELSE 0 END) AS go,
               SUM(CASE WHEN action = 'STOP' THEN 1 ELSE 0 END) AS stop,
               SUM(CASE WHEN action = 'OFF' THEN 1 ELSE 0 END) AS off
          FROM events
         WHERE ts >= ?
         GROUP BY minute
         ORDER BY minute ASC
        """, (start_ts,)
    )
    data=[]
    for minute, avg_ped, avg_veh, go, stop, off in rows:
        data.append({
            "minute": minute,
            "avg_ped": float(avg_ped) if avg_ped is not None else 0.0,
            "avg_veh": float(avg_veh) if avg_veh is not None else 0.0,
            "go": int(go) if go is not None else 0,
            "stop": int(stop) if stop is not None else 0,
            "off": int(off) if off is not None else 0,
        })
    return jsonify(data)

@app.get("/api/logs")
def api_logs():
    try:
        limit = int(request.args.get('limit','200'))
    except Exception:
        limit = 200
    rows = _safe_query_rows("SELECT id, ts, ped_count, veh_count, tl_color, nearest_vehicle_distance_m, avg_vehicle_speed_mps, action FROM events ORDER BY id DESC LIMIT ?", (limit,))
    result=[]
    current_board = {"board_veh": latest_status.get("board_veh","OFF"), "board_ped_l": latest_status.get("board_ped_l","OFF"), "board_ped_r": latest_status.get("board_ped_r","OFF")}
    for row in rows:
        event_id, ts_val, ped_c, veh_c, tl_col, nearest_m, avg_mps, action_val = row
        result.append({
            "id": event_id,
            "ts": ts_val,
            "ped_count": ped_c,
            "veh_count": veh_c,
            "tl_color": tl_col,
            "nearest_vehicle_distance_m": nearest_m,
            "avg_vehicle_speed_mps": avg_mps,
            "action": action_val,
            "board_veh": current_board["board_veh"],
            "board_ped_l": current_board["board_ped_l"],
            "board_ped_r": current_board["board_ped_r"],
        })
    return jsonify(result)

@app.post("/api/set_scenario")
def api_set_scenario():
    try:
        data = request.get_json(force=True) or {}
    except Exception:
        data = {}
    valid_keys = {"board_veh","board_ped_l","board_ped_r","scenario"}
    updated=False
    with _state_lock:
        for k,v in data.items():
            if k in valid_keys:
                board_state[k] = str(v).upper() if k.startswith("board_") else str(v)
                updated=True
    if "scenario" in data:
        latest_status["scenario"] = data["scenario"]
    if updated:
        publish_status_from_loop(time.time(), latest_status.get("ped_count",0), latest_status.get("veh_count",0), latest_status.get("tl_color","unknown"), latest_status.get("nearest_vehicle_distance_m",0.0), latest_status.get("avg_vehicle_speed_mps",0.0), flags={})
    return jsonify({"ok": True, "board_state": board_state})

@app.post("/api/logs/delete")
def api_logs_delete():
    try:
        data = request.get_json(force=True) or {}
        ids = [int(i) for i in data.get("ids", [])]
    except Exception:
        ids = []
    if not ids:
        return jsonify({"ok": True, "deleted": 0})
    placeholders = ",".join(["?"]*len(ids))
    conn = _db_connect(); cur = conn.cursor()
    try:
        cur.execute(f"DELETE FROM events WHERE id IN ({placeholders})", ids); conn.commit(); deleted = cur.rowcount
    except Exception:
        deleted = 0
    finally:
        conn.close()
    return jsonify({"ok": True, "deleted": deleted})

@app.post("/api/logs/clear")
def api_logs_clear():
    try:
        data = request.get_json(force=True) or {}
        do_clear = bool(data.get("all"))
    except Exception:
        do_clear = False
    if not do_clear:
        return jsonify({"ok": False, "deleted": 0})
    conn = _db_connect(); cur = conn.cursor()
    try:
        cur.execute("DELETE FROM events"); conn.commit(); deleted = cur.rowcount
    except Exception:
        deleted = 0
    finally:
        conn.close()
    return jsonify({"ok": True, "deleted": deleted})

# ---------- Main inference loop (single process handling all cameras) ----------
def pipeline_main():
    init_db(DB_PATH)
    # Create camera streams: map IPs to roles (ped, veh, tl)
    roles = ["ped","veh","tl"]
    cams = {}
    for idx, role in enumerate(roles):
        ip = CAM_IPS[idx] if idx < len(CAM_IPS) else CAM_IPS[0]
        cs = CameraStream(ip, FRAME_W, FRAME_H, FPS, name=role)
        cams[role] = cs
        print(f"[MAIN] Started camera {role} -> {ip}")

    last_log_ts = 0.0
    last_pub = {"ui":0.0}
    while True:
        t0 = time.time()
        # read frames
        rp, fp = cams["ped"].read()
        rv, fv = cams["veh"].read()
        rt, ft = cams["tl"].read()
        blank = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        fp_s = fp if rp and fp is not None else blank
        fv_s = fv if rv and fv is not None else blank
        ft_s = ft if rt and ft is not None else blank

        # Run detection on ped & veh frames (rate-limited by MAX FPS set by FPS variable)
        ped_count=0; veh_count=0; nearest_m=float("inf"); avg_mps=0.0; emerg=False
        det_p = []; det_v=[]
        det_to_tid = {}
        # Ped detection
        if fp_s is not None:
            try:
                det_full = infer_once(fp_s)
                det_p = [(lab,box,cf) for lab,box,cf in det_full if lab in PED_LABELS]
                ped_count = len(det_p)
            except Exception as e:
                det_p = []; ped_count = 0
        # Vehicle detection
        if fv_s is not None:
            try:
                det_full_v = infer_once(fv_s)
                det_v = [(lab,box,cf) for lab,box,cf in det_full_v if lab in VEH_LABELS]
                veh_count = len(det_v)
                for lab,_,_ in det_v:
                    if lab in EMERG_LABELS: emerg = True
                # update tracker
                now_ts = time.time()
                det_to_tid = tracker.update([(lab,box) for lab,box,_ in det_v], now_ts)
                speed_map = tracker.speeds_mps(PPM)
                if speed_map:
                    avg_mps = float(np.mean(list(speed_map.values())))
                # nearest vehicle distance
                for lab,(x1,y1,x2,y2),_ in det_v:
                    if y2 < LANE_Y:
                        dist = (LANE_Y - y2) / max(1e-6, PPM)
                    else:
                        dist = float("inf")
                    nearest_m = min(nearest_m, dist)
            except Exception:
                det_v = []; veh_count = 0

        if nearest_m == float("inf"):
            nearest_m = 0.0

        # traffic light detection via TL frame
        tl_color = detect_tl_color(ft_s)

        # Decide scenario and action
        scenario = detect_scenario_local(ped_count, veh_count, tl_color, emerg)
        base_action = decide_base_local(ped_count, veh_count, tl_color, nearest_m, avg_mps)
        if scenario == "scenario_3_emergency":
            action = "STOP"
        elif scenario == "scenario_2_rush_hold":
            action = "OFF"
        elif scenario == "scenario_1_night_ped":
            action = "GO"
        else:
            action = base_action

        # Prepare overlays for UI
        vp = draw_ped_overlay(fp_s, det_p)
        vv = draw_veh_overlay(fv_s, det_v, speeds_by_id=tracker.speeds_mps(PPM), det_to_tid=det_to_tid)
        vt = draw_tl_overlay(ft_s, tl_color)

        # store & publish frames (UI)
        _encode_and_store("ped", vp)
        _encode_and_store("veh", vv)
        _encode_and_store("tl", vt)

        # publish status occasionally
        publish_status_from_loop(now_ts=time.time(), ped_count=ped_count, veh_count=veh_count, tl_color=tl_color, nearest_m=nearest_m, avg_mps=avg_mps, action=action, scenario=scenario, flags={"ambulance": emerg, "night": time.localtime().tm_hour>=21, "rush": time.localtime().tm_hour==7})

        # Log to DB periodically
        now = time.time()
        if now - last_log_ts >= LOG_EVERY_SEC:
            log_event(DB_PATH, now, ped_count, veh_count, tl_color, nearest_m, avg_mps, action, scenario)
            last_log_ts = now

        # sleep to match FPS
        elapsed = time.time() - t0
        target = 1.0 / max(1, FPS)
        if elapsed < target:
            time.sleep(target - elapsed)

# small helper decide functions reused
def decide_base_local(ped_count, veh_count, tl_color, nearest_m, avg_mps):
    if tl_color == "green" or tl_color == "yellow": return "STOP"
    if tl_color == "red": return "GO"
    if ped_count > 0 and (veh_count > 0 or nearest_m < CLOSE_THRESH_M): return "STOP"
    return "OFF"

def detect_scenario_local(ped_count, veh_count, tl_color, emerg):
    if emerg: return "scenario_3_emergency"
    if ped_count >= 30 and veh_count <= 5 and tl_color == "green": return "scenario_1_night_ped"
    if 5 <= ped_count <= 10 and veh_count >= 20 and tl_color == "red": return "scenario_2_rush_hold"
    return "baseline"

# ---------- Start Flask + pipeline ----------
if __name__ == "__main__":
    # Ensure DB exists
    init_db(DB_PATH)
    # Start pipeline background thread
    t = threading.Thread(target=pipeline_main, daemon=True)
    t.start()
    # Start web server
    print("[APP] Starting Flask server on 0.0.0.0:5000")
    socketio.run(app, host="0.0.0.0", port=5000)
