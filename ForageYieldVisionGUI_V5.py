"""Forage Vision V3 — CarPlay Square Navigation, Vertical Camera Stack,
Dynamic 0–60 cm Canopy Depth Colormap, Total Area & Instant/Average Metrics.

UI dependency: python -m pip install PySide6
Features:
- Dual Metric Cards: Displays Instantaneous reading on top with Session Average directly below.
- Total Area Covered Card: Live accumulation in square meters (m²) and hectares (ha).
- Dynamic 0–60 cm Canopy Depth Colormap with auto-scaling ceiling.
- Vertical Camera Stack: 4K RGB Camera on Top, Depth Camera directly Below.
- Center Square Map: 1:1 Aspect-ratio navigation window (Swappable: Overview vs. 15m Follow).
- Crash Recovery / Session Resume: Automatically detects and resumes interrupted sessions.
- Dual CSV Logging, Steering Lightbar, Summary Export, and DepthAI 4K capture.
"""

import sys
print("Using Python:", sys.executable)

import csv
import cv2
import depthai as dai
import numpy as np
import datetime
import time
import os
import glob
import json
import socket
import threading
import queue
import math

import config as cfg
import biomass_config as bcfg

from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import (QColor, QPainter, QPen, QFont, QImage, QPolygonF,
                           QLinearGradient, QKeySequence, QShortcut)
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QFrame,
    QLabel, QPushButton, QHBoxLayout, QVBoxLayout, QSplitter, QDialog,
    QComboBox, QFormLayout, QDialogButtonBox, QMessageBox, QSizePolicy)

# ==========================================
# Asynchronous File Writer
# ==========================================
save_queue = queue.Queue(maxsize=300)

def file_writer_worker():
    while True:
        item = save_queue.get()
        if item is None:
            break
        try:
            if item['type'] == 'jpg':
                with open(item['path'], 'wb') as f:
                    f.write(item['data'])
            elif item['type'] == 'png':
                cv2.imwrite(item['path'], item['data'])
            elif item['type'] == 'npy':
                np.save(item['path'], item['data'])
        except Exception as e:
            print(f"\n⚠️ Async write error: {e}")
        finally:
            save_queue.task_done()

writer_thread = threading.Thread(target=file_writer_worker, daemon=True)
writer_thread.start()


# ==========================================
# Math & Spatial Helpers
# ==========================================
def safe_stamp_for_filename(s: str) -> str:
    return (s.replace("/", "-")
            .replace("\\", "-")
            .replace(":", "-")
            .replace("|", "-")
            .replace("*", "-")
            .replace("?", "-")
            .replace('"', "-")
            .replace("<", "-")
            .replace(">", "-")
            .strip())

def encode_latlon_for_filename(val_str: str, prefix: str, decimals: int = 7) -> str:
    try:
        v = float(val_str)
    except Exception:
        v = 0.0
    s = f"{v:.{decimals}f}".replace(".", "p").replace("-", "m")
    return f"{prefix}{s}"

def latlon_to_local_meters(lat: float, lon: float, origin_lat: float, origin_lon: float):
    lat_mid = math.radians((lat + origin_lat) / 2.0)
    y_north = math.radians(lat - origin_lat) * 6378137.0
    x_east = math.radians(lon - origin_lon) * 6378137.0 * math.cos(lat_mid)
    return x_east, y_north

def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    if lat1 == 0.0 or lon1 == 0.0 or lat2 == 0.0 or lon2 == 0.0:
        return 0.0
    lat_mid = math.radians((lat1 + lat2) / 2.0)
    d_lat = math.radians(lat2 - lat1) * 6378137.0
    d_lon = math.radians(lon2 - lon1) * 6378137.0 * math.cos(lat_mid)
    return math.sqrt(d_lat * d_lat + d_lon * d_lon)

def compute_cross_track_error(cur_x, cur_y, ref_points_local):
    if len(ref_points_local) < 2:
        return 0.0, "● ON TRACK"
    
    dists = [math.hypot(cur_x - rx, cur_y - ry) for rx, ry in ref_points_local]
    idx = int(np.argmin(dists))
    
    if idx < len(ref_points_local) - 1:
        rx1, ry1 = ref_points_local[idx]
        rx2, ry2 = ref_points_local[idx + 1]
    else:
        rx1, ry1 = ref_points_local[idx - 1]
        rx2, ry2 = ref_points_local[idx]

    seg_dx = rx2 - rx1
    seg_dy = ry2 - ry1
    seg_len = math.hypot(seg_dx, seg_dy)

    if seg_len < 1e-4:
        return dists[idx], "● ON TRACK"

    cross = (cur_x - rx1) * seg_dy - (cur_y - ry1) * seg_dx
    signed_dist = cross / seg_len

    if abs(signed_dist) < 0.12:
        guidance = "● ON TRACK"
    elif signed_dist > 0:
        guidance = f"◄ STEER LEFT {abs(signed_dist)*100:.0f} cm"
    else:
        guidance = f"► STEER RIGHT {abs(signed_dist)*100:.0f} cm"

    return signed_dist, guidance

def make_roi_headers(x_steps: int, y_steps: int):
    return [f"c{c}r{r}d" for c in range(x_steps) for r in range(y_steps)]

def ensure_csv_header(csv_file: str, x_steps: int, y_steps: int):
    if not os.path.exists(csv_file) or os.path.getsize(csv_file) == 0:
        headers = [
            "rtk_ts", "frame_id", "paddock_id", "mission_mode", "rgb_file", "depth_file", "lat", "lon",
            "mean_distance_cm", "mean_height_cm", "yield_kg_ha", "yield_frame_g",
            "accumulated_yield_kg", "total_dist_traveled_m", "saved_image_flag"
        ] + make_roi_headers(x_steps, y_steps)
        with open(csv_file, "w", newline="") as f:
            csv.writer(f).writerow(headers)

def append_to_csv(rtk_ts: str, frame_id: str, paddock: str, mode: str, rgb_file: str, depth_file: str,
                  lat: str, lon: str, mean_dist_cm: float, mean_h_cm: float,
                  yield_kg_ha: float, yield_frame_g: float, session_kg: float,
                  dist_m: float, saved_flag: bool, z_list_cm, csv_file: str):
    row = [
        rtk_ts, frame_id, paddock, mode, rgb_file, depth_file, lat, lon,
        f"{mean_dist_cm:.2f}", f"{mean_h_cm:.2f}", f"{yield_kg_ha:.2f}",
        f"{yield_frame_g:.2f}", f"{session_kg:.4f}", f"{dist_m:.2f}",
        "YES" if saved_flag else "NO"
    ] + z_list_cm
    with open(csv_file, 'a', newline="") as f:
        csv.writer(f).writerow(row)

def save_summary_csv(csv_path: str, summary_data: dict):
    with open(csv_path, 'w', newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric Parameter", "Value", "Units"])
        for k, (val, unit) in summary_data.items():
            writer.writerow([k, val, unit])

def save_json_once(path: str, data: dict):
    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

def preset_from_string(s: str):
    s = (s or "").strip().upper()
    if s == "HIGH_ACCURACY":
        return dai.node.StereoDepth.PresetMode.HIGH_ACCURACY
    return dai.node.StereoDepth.PresetMode.DEFAULT


# ==========================================
# RTK TCP Connection
# ==========================================
_tcp_buffer = ""

def open_rtk_tcp():
    host = getattr(cfg, "HOST", "192.168.42.1")
    port = int(getattr(cfg, "PORT", 9003))
    timeout_s = float(getattr(cfg, "RTK_TIMEOUT_S", 0.05))

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        sock.connect((host, port))
        return sock
    except Exception as e:
        print(f"⚠️ Could not connect to RTK TCP port ({host}:{port}): {e}")
        return None

def parse_rtk_line_to_fix(text: str):
    if not text:
        return None
    parts = text.strip().split()
    if len(parts) < 4:
        return None
    date_s, time_s, lat_s, lon_s = parts[0], parts[1], parts[2], parts[3]
    try:
        float(lat_s)
        float(lon_s)
    except Exception:
        return None
    rtk_ts_csv = f"{date_s}_{time_s}"
    rtk_ts_file = safe_stamp_for_filename(rtk_ts_csv)
    return rtk_ts_csv, rtk_ts_file, lat_s, lon_s

def rtk_tcp_try_get_fix(sock):
    global _tcp_buffer
    if sock is None:
        return None
    try:
        data = sock.recv(2048)
        if data:
            _tcp_buffer += data.decode("utf-8", errors="replace")
    except socket.timeout:
        pass
    except Exception:
        return None

    if "\n" in _tcp_buffer:
        lines = _tcp_buffer.split("\n")
        _tcp_buffer = lines.pop()
        for line in reversed(lines):
            text = line.strip()
            fix = parse_rtk_line_to_fix(text)
            if fix is not None:
                return fix
    return None


# ==========================================
# ROI Grid Computation
# ==========================================
def compute_roi_pixel_rects(img_w: int, img_h: int,
                            start_x: float, end_x: float, start_y: float, end_y: float,
                            step_x: float, step_y: float):
    x_steps = int((end_x - start_x) / step_x)
    y_steps = int((end_y - start_y) / step_y)

    roi_rects_px = []
    for c in range(x_steps):
        for r in range(y_steps):
            nx1 = start_x + c * step_x
            nx2 = nx1 + step_x
            ny1 = start_y + r * step_y
            ny2 = ny1 + step_y

            x1 = int(round(nx1 * img_w))
            x2 = int(round(nx2 * img_w))
            y1 = int(round(ny1 * img_h))
            y2 = int(round(ny2 * img_h))

            roi_rects_px.append({
                "label": f"c{c}r{r}d",
                "col": c, "row": r,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "order": c * y_steps + r
            })

    bbox_px = {
        "x1": int(round(start_x * img_w)),
        "x2": int(round(end_x * img_w)),
        "y1": int(round(start_y * img_h)),
        "y2": int(round(end_y * img_h)),
    }
    return x_steps, y_steps, roi_rects_px, bbox_px

def draw_roi_overlay(rgb_bgr: np.ndarray, roi_rects_px: list, bbox_px: dict,
                     thickness: int = 1, alpha: float = 0.35, draw_labels: bool = False):
    overlay = rgb_bgr.copy()
    cv2.rectangle(overlay, (bbox_px["x1"], bbox_px["y1"]), (bbox_px["x2"], bbox_px["y2"]), (0, 255, 255), max(2, thickness + 1))
    for rr in roi_rects_px:
        cv2.rectangle(overlay, (rr["x1"], rr["y1"]), (rr["x2"], rr["y2"]), (0, 200, 40), thickness)
        if draw_labels:
            cv2.putText(overlay, rr["label"], (rr["x1"] + 2, rr["y1"] + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 40), 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, alpha, rgb_bgr, 1.0 - alpha, 0)


# ==========================================
# Standalone Map Export Renderer
# ==========================================
def render_unified_spatial_map(map_w: int, map_h: int, data_points: list,
                               pre_ghost_points_local: list,
                               dynamic_min_h: float, dynamic_max_h: float,
                               yield_coeff: float) -> np.ndarray:
    canvas = np.zeros((map_h, map_w, 3), dtype=np.uint8)
    canvas[:] = (32, 32, 36)

    cv2.rectangle(canvas, (0, 0), (map_w, 28), (45, 45, 52), -1)
    title_str = f"CANOPY SPATIAL MAP (DYNAMIC RANGE: {dynamic_min_h:.1f}cm - {dynamic_max_h:.1f}cm)"
    cv2.putText(canvas, title_str, (14, 19), cv2.FONT_HERSHEY_DUPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    pad_x = 45
    plot_x1, plot_y1 = pad_x, 34
    plot_x2, plot_y2 = map_w - pad_x, map_h - 60
    plot_w = plot_x2 - plot_x1
    plot_h = plot_y2 - plot_y1

    cv2.rectangle(canvas, (plot_x1, plot_y1), (plot_x2, plot_y2), (245, 245, 247), -1)
    cv2.rectangle(canvas, (plot_x1, plot_y1), (plot_x2, plot_y2), (180, 180, 190), 1)

    for gx in range(plot_x1 + plot_w // 5, plot_x2, plot_w // 5):
        cv2.line(canvas, (gx, plot_y1), (gx, plot_y2), (225, 225, 230), 1)
    for gy in range(plot_y1 + plot_h // 4, plot_y2, plot_h // 4):
        cv2.line(canvas, (plot_x1, gy), (plot_x2, gy), (225, 225, 230), 1)

    h_range = max(1e-4, dynamic_max_h - dynamic_min_h)
    min_yield_kg_ha = dynamic_min_h * yield_coeff
    max_yield_kg_ha = dynamic_max_h * yield_coeff

    all_x = [pt[0] for pt in data_points] + [pt[0] for pt in pre_ghost_points_local]
    all_y = [pt[1] for pt in data_points] + [pt[1] for pt in pre_ghost_points_local]

    if len(all_x) > 0:
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)

        box_margin = max(bcfg.ROI_LENGTH_M, bcfg.ROI_WIDTH_M) * 2.0
        min_x -= box_margin
        max_x += box_margin
        min_y -= box_margin
        max_y += box_margin

        span_x = max(8.0, max_x - min_x)
        span_y = max(8.0, max_y - min_y)

        def meter_to_px(xm, ym):
            px = int(plot_x1 + ((xm - min_x) / span_x) * plot_w)
            py = int(plot_y2 - ((ym - min_y) / span_y) * plot_h)
            return px, py

        if len(pre_ghost_points_local) > 1:
            ghost_pts = np.array([meter_to_px(gx, gy) for gx, gy in pre_ghost_points_local], dtype=np.int32)
            cv2.polylines(canvas, [ghost_pts], isClosed=False, color=(190, 190, 200), thickness=2, lineType=cv2.LINE_AA)

        half_l = bcfg.ROI_LENGTH_M / 2.0
        half_w = bcfg.ROI_WIDTH_M / 2.0

        for pt in data_points:
            x_m, y_m, h_cm, _, heading_rad = pt
            cos_h, sin_h = math.cos(heading_rad), math.sin(heading_rad)
            fx, fy = half_l * cos_h, half_l * sin_h
            lx, ly = -half_w * sin_h, half_w * cos_h

            corners_m = [
                (x_m + fx + lx, y_m + fy + ly),
                (x_m + fx - lx, y_m + fy - ly),
                (x_m - fx - lx, y_m - fy - ly),
                (x_m - fx + lx, y_m - fy + ly)
            ]
            corners_px = np.array([meter_to_px(cx, cy) for cx, cy in corners_m], dtype=np.int32)

            norm = np.clip((h_cm - dynamic_min_h) / h_range, 0.0, 1.0)
            color_lut = cv2.applyColorMap(np.array([[int(norm * 255)]], dtype=np.uint8), cv2.COLORMAP_TURBO)
            b, g, r = int(color_lut[0, 0, 0]), int(color_lut[0, 0, 1]), int(color_lut[0, 0, 2])

            cv2.fillPoly(canvas, [corners_px], (b, g, r))
            cv2.polylines(canvas, [corners_px], isClosed=True, color=(35, 35, 40), thickness=1)

        if len(data_points) > 0:
            cur_px, cur_py = meter_to_px(data_points[-1][0], data_points[-1][1])
            cv2.circle(canvas, (cur_px, cur_py), 8, (0, 0, 220), 2)
            cv2.circle(canvas, (cur_px, cur_py), 3, (0, 0, 220), -1)

    leg_x1 = plot_x1 + 60
    leg_x2 = plot_x2 - 60
    leg_w = leg_x2 - leg_x1
    leg_y = map_h - 32
    leg_h = 10

    grad = np.linspace(0, 255, leg_w, dtype=np.uint8).reshape(1, leg_w)
    grad_color = cv2.applyColorMap(grad, cv2.COLORMAP_TURBO)
    canvas[leg_y:leg_y + leg_h, leg_x1:leg_x2] = grad_color
    cv2.rectangle(canvas, (leg_x1, leg_y), (leg_x2, leg_y + leg_h), (180, 180, 180), 1)

    cv2.putText(canvas, "Height (cm):", (plot_x1 - 10, leg_y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (74, 222, 128), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Yield (kg/ha):", (plot_x1 - 18, leg_y + leg_h + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (56, 189, 248), 1, cv2.LINE_AA)

    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    for frac in ticks:
        tx = int(leg_x1 + frac * leg_w)
        cv2.line(canvas, (tx, leg_y - 2), (tx, leg_y + leg_h + 2), (255, 255, 255), 1)
        h_val = dynamic_min_h + frac * (dynamic_max_h - dynamic_min_h)
        cv2.putText(canvas, f"{h_val:.1f}", (tx - 10, leg_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 225), 1, cv2.LINE_AA)
        y_val = min_yield_kg_ha + frac * (max_yield_kg_ha - min_yield_kg_ha)
        cv2.putText(canvas, f"{y_val:.0f}", (tx - 12, leg_y + leg_h + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 205), 1, cv2.LINE_AA)

    return canvas


# ==========================================
# Qt GUI Layout Components & Styles
# ==========================================
STYLE = '''
QWidget { color: #edf3f5; font-family: "Segoe UI", "Inter", sans-serif; font-size: 13px; }
QMainWindow, QDialog, QWidget#root { background: #0c131c; }
QFrame#card { background: #151f2c; border: 1px solid #243243; border-radius: 12px; }
QLabel { background: transparent; border: none; }
QLabel#muted { color: #8fa2b8; font-size: 11px; }
QLabel#eyebrow { color: #8fa2b8; font-size: 11px; font-weight: 600; letter-spacing: 0.5px; }
QLabel#title { font-size: 24px; font-weight: 700; }
QLabel#metric { font-size: 28px; font-weight: 700; }
QLabel#submetric { font-size: 13px; font-weight: 600; color: #a4b6c9; }
QPushButton { background: #202e3f; border: 1px solid #34475c; border-radius: 7px;
 padding: 8px 14px; font-weight: 600; }
QPushButton:hover { background: #2a3c50; border-color: #6b91ae; }
QPushButton:pressed { background: #344c63; }
QPushButton#primary { background: #105944; border: 1px solid #68dfbc; color: #eafff8; font-weight: 700; }
QPushButton#primary:hover { background: #18775b; }
QPushButton#mode_toggle { background: #1b384a; border: 1px solid #4da9d6; color: #cbeeff; padding: 5px 10px; }
QPushButton#mode_toggle:hover { background: #244b63; }
QPushButton#stop { color: #ffb9b9; }
QLineEdit, QComboBox { background: #131c27; border: 1px solid #34475c; border-radius: 6px; padding: 7px; color: #fff; }
QComboBox QAbstractItemView { background: #151f2c; selection-background-color: #2b3e52; color: #fff; }
QSplitter::handle { background: #0c131c; }
'''

class MissionStartupDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mission Setup & Recovery · Forage Yield Vision")
        self.setFixedSize(580, 360)
        self.setStyleSheet(STYLE)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)

        header = QLabel("PADDOCK MISSION CONFIGURATION")
        header.setObjectName("eyebrow")
        layout.addWidget(header)

        form = QFormLayout()
        form.setSpacing(12)

        self.paddock_combo = QComboBox()
        self.paddock_combo.setEditable(True)
        self.populate_paddocks()
        form.addRow("Paddock ID:", self.paddock_combo)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["PRE-GRAZING (Record Path & Baseline)", "POST-GRAZING (Follow Path & Measure Stubble)"])
        form.addRow("Mission Mode:", self.mode_combo)

        self.action_combo = QComboBox()
        form.addRow("Session Action:", self.action_combo)

        self.session_ref_combo = QComboBox()
        form.addRow("Guidance Track:", self.session_ref_combo)

        layout.addLayout(form)

        self.info_label = QLabel("Select paddock and mode.")
        self.info_label.setObjectName("muted")
        layout.addWidget(self.info_label)

        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.button(QDialogButtonBox.Ok).setText("Launch Mission")
        btn_box.button(QDialogButtonBox.Ok).setObjectName("primary")
        btn_box.accepted.connect(self.validate_and_accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

        self.paddock_combo.currentTextChanged.connect(self.update_options)
        self.mode_combo.currentIndexChanged.connect(self.update_options)
        self.action_combo.currentIndexChanged.connect(self.update_info_text)
        self.update_options()

    def populate_paddocks(self):
        found = set()
        for d in glob.glob("./*"):
            if os.path.isdir(d) and not os.path.basename(d).startswith((".", "SYP_", "FYV_", "__")):
                found.add(os.path.basename(d))
        items = sorted(list(found)) if found else ["Paddock_1", "Paddock_2"]
        self.paddock_combo.addItems(items)

    def update_options(self):
        paddock = self.paddock_combo.currentText().strip() or "Paddock_1"
        is_post = (self.mode_combo.currentIndex() == 1)
        mode_prefix = "POST_GRAZING" if is_post else "PRE_GRAZING"

        self.action_combo.clear()
        self.action_combo.addItem("➕ Start Brand New Session", "NEW")

        existing_runs = sorted(glob.glob(os.path.join(".", paddock, f"{mode_prefix}_*")), reverse=True)
        for r_dir in existing_runs:
            if os.path.isdir(r_dir):
                steps_csv = glob.glob(os.path.join(r_dir, "*_selected_steps.csv"))
                if steps_csv:
                    self.action_combo.addItem(f"🔄 Resume Interrupted: {os.path.basename(r_dir)}", r_dir)

        self.session_ref_combo.setEnabled(is_post)
        self.session_ref_combo.clear()

        if is_post:
            candidates = sorted(glob.glob(os.path.join(".", paddock, "PRE_GRAZING_*", "*_selected_steps.csv")))
            if candidates:
                for c in reversed(candidates):
                    folder_name = os.path.basename(os.path.dirname(c))
                    self.session_ref_combo.addItem(folder_name, c)
            else:
                self.session_ref_combo.addItem("None (Unguided)", None)
        else:
            self.session_ref_combo.addItem("Not applicable for Pre-Grazing", None)

        self.update_info_text()

    def update_info_text(self):
        action = self.action_combo.currentData()
        if action == "NEW":
            self.info_label.setText("Starting fresh run. All files will be logged to a new timestamped folder.")
        else:
            self.info_label.setText("⚡ RESUME MODE: Re-loads accumulated yield, distance, and historical points!")

    def validate_and_accept(self):
        paddock = self.paddock_combo.currentText().strip()
        if not paddock:
            QMessageBox.warning(self, "Invalid Input", "Please enter a valid Paddock ID.")
            return
        self.accept()

    def get_results(self):
        paddock = self.paddock_combo.currentText().strip()
        is_post = (self.mode_combo.currentIndex() == 1)
        mode_str = "POST_GRAZING" if is_post else "PRE_GRAZING"
        resume_folder = self.action_combo.currentData() if self.action_combo.currentData() != "NEW" else None
        ref_csv = self.session_ref_combo.currentData() if is_post else None
        return paddock, mode_str, resume_folder, ref_csv


def label(text, style=None):
    widget = QLabel(text)
    if style:
        widget.setObjectName(style)
    return widget

def card():
    widget = QFrame()
    widget.setObjectName('card')
    return widget

class DualMetricCard(QFrame):
    """Metric Card printing Instantaneous Value on top and Session Average directly below."""
    def __init__(self, main_title, unit, accent_color):
        super().__init__()
        self.setObjectName('card')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(4)

        # Header Title
        layout.addWidget(label(main_title, 'eyebrow'))

        # Row 1: Instantaneous Reading (Large Primary Text)
        row1 = QHBoxLayout()
        row1.setSpacing(6)
        lbl_inst_tag = label("INSTANT:", 'muted')
        lbl_inst_tag.setStyleSheet("color: #7d93a8; font-size: 10px; font-weight: 700;")
        row1.addWidget(lbl_inst_tag)

        self.instant_val = label('—', 'metric')
        self.instant_val.setStyleSheet(f'color: {accent_color};')
        row1.addWidget(self.instant_val)
        row1.addStretch()
        row1.addWidget(label(unit, 'muted'), alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(row1)

        # Subtle divider
        div = QFrame()
        div.setFrameShape(QFrame.Shape.HLine)
        div.setStyleSheet("color: #243243; background: #1c2837; max-height: 1px;")
        layout.addWidget(div)

        # Row 2: Session Average Reading (Directly below)
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        lbl_avg_tag = label("AVERAGE:", 'muted')
        lbl_avg_tag.setStyleSheet("color: #7d93a8; font-size: 10px; font-weight: 700;")
        row2.addWidget(lbl_avg_tag)

        self.avg_val = label('—', 'submetric')
        row2.addWidget(self.avg_val)
        row2.addStretch()
        row2.addWidget(label(f"avg {unit}", 'muted'))
        layout.addLayout(row2)

    def set_values(self, instant_str, avg_str):
        self.instant_val.setText(instant_str)
        self.avg_val.setText(avg_str)


class SingleMetricCard(QFrame):
    """Standard Metric Card for single summary parameters like Session Biomass or Travel Distance."""
    def __init__(self, title, unit, accent_color, sub_caption=""):
        super().__init__()
        self.setObjectName('card')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(4)

        layout.addWidget(label(title, 'eyebrow'))

        row = QHBoxLayout()
        self.value = label('—', 'metric')
        self.value.setStyleSheet(f'color: {accent_color};')
        row.addWidget(self.value)
        row.addStretch()
        row.addWidget(label(unit, 'muted'), alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(row)

        div = QFrame()
        div.setFrameShape(QFrame.Shape.HLine)
        div.setStyleSheet("color: #243243; background: #1c2837; max-height: 1px;")
        layout.addWidget(div)

        self.sub_val = label(sub_caption, 'submetric')
        layout.addWidget(self.sub_val)

    def set_value(self, val_str, sub_str=""):
        self.value.setText(val_str)
        if sub_str:
            self.sub_val.setText(sub_str)


class CameraView(QWidget):
    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.setMinimumSize(320, 190)

    def set_frame(self, frame):
        if frame is None:
            return
        frame = np.ascontiguousarray(frame)
        h, w = frame.shape[:2]
        self.image = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor('#0a111a'))
        if self.image.isNull():
            p.setPen(QColor('#7e93aa'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Waiting for camera stream...')
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        factor = min(self.width() / self.image.width(), self.height() / self.image.height())
        w, h = self.image.width() * factor, self.image.height() * factor
        target = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        p.drawImage(target, self.image)


class SquareFieldMap(QWidget):
    def __init__(self):
        super().__init__()
        self.points = []
        self.pre_ghost_points = []
        self.data_key = None
        self.low, self.high, self.coeff = 0., 60., 1.
        self.length, self.footprint_width = 1., 1.
        self.view_mode = "OVERVIEW"
        self.local_window_span_m = 15.0
        self.setMinimumSize(420, 420)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_TURBO)
        self.colors = [QColor(int(r), int(g), int(b)) for b, g, r in lut[:, 0]]

    def toggle_view_mode(self):
        self.view_mode = "FOLLOW" if self.view_mode == "OVERVIEW" else "OVERVIEW"
        self.update()
        return self.view_mode

    def set_data(self, snapshot):
        m = snapshot['metrics']
        ghost_count = len(snapshot.get('pre_ghost_points', []))
        key = (len(snapshot['points']), ghost_count, m['dyn_min_h'], m['dyn_max_h'],
               snapshot['map_config'], self.view_mode)
        if key == self.data_key:
            return
        self.data_key = key
        self.points = snapshot['points']
        self.pre_ghost_points = snapshot.get('pre_ghost_points', [])
        self.low, self.high = m['dyn_min_h'], m['dyn_max_h']
        self.length, self.footprint_width, self.coeff = snapshot['map_config']
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        self.draw(p, self.width(), self.height())

    def draw(self, p, width, height):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(QRectF(0, 0, width, height), QColor('#151f2c'))

        pad_top, pad_bottom, pad_side = 12, 70, 16
        avail_w = width - (2 * pad_side)
        avail_h = height - pad_top - pad_bottom
        square_dim = max(100.0, min(avail_w, avail_h))

        plot_x = pad_side + (avail_w - square_dim) / 2.0
        plot_y = pad_top + (avail_h - square_dim) / 2.0
        plot = QRectF(plot_x, plot_y, square_dim, square_dim)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#0e1722'))
        p.drawRoundedRect(plot, 8, 8)

        p.setPen(QPen(QColor('#1f2b38'), 1))
        for i in range(1, 8):
            coord = plot.x() + plot.width() * i / 8
            p.drawLine(QPointF(coord, plot.top()), QPointF(coord, plot.bottom()))
            coord_y = plot.y() + plot.height() * i / 8
            p.drawLine(QPointF(plot.left(), coord_y), QPointF(plot.right(), coord_y))

        all_x = [pt[0] for pt in self.points] + [pt[0] for pt in self.pre_ghost_points]
        all_y = [pt[1] for pt in self.points] + [pt[1] for pt in self.pre_ghost_points]

        if all_x:
            if self.view_mode == "FOLLOW" and len(self.points) > 0:
                cur_x, cur_y = self.points[-1][0], self.points[-1][1]
                span = self.local_window_span_m
                cx, cy = cur_x, cur_y
            else:
                margin = max(self.length, self.footprint_width) * 2
                span = max(8., max(max(all_x) - min(all_x), max(all_y) - min(all_y)) + 2 * margin)
                cx, cy = (min(all_x) + max(all_x)) / 2, (min(all_y) + max(all_y)) / 2

            ratio = (plot.width() - 24) / span

            def pos(x, y):
                return QPointF(plot.center().x() + (x - cx) * ratio, plot.center().y() - (y - cy) * ratio)

            p.save()
            p.setClipRect(plot)

            if len(self.pre_ghost_points) > 1:
                p.setPen(QPen(QColor(160, 190, 215, 190), 3 if self.view_mode == "FOLLOW" else 2, Qt.PenStyle.DashLine))
                for idx in range(len(self.pre_ghost_points) - 1):
                    p.drawLine(pos(self.pre_ghost_points[idx][0], self.pre_ghost_points[idx][1]),
                               pos(self.pre_ghost_points[idx + 1][0], self.pre_ghost_points[idx + 1][1]))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(160, 190, 215, 140))
                for pt in self.pre_ghost_points[::2 if self.view_mode == "FOLLOW" else 4]:
                    p.drawEllipse(pos(pt[0], pt[1]), 3 if self.view_mode == "FOLLOW" else 2, 3 if self.view_mode == "FOLLOW" else 2)

            for x, y, h, _, angle in self.points:
                fx, fy = self.length / 2 * math.cos(angle), self.length / 2 * math.sin(angle)
                lx, ly = -self.footprint_width / 2 * math.sin(angle), self.footprint_width / 2 * math.cos(angle)
                poly = QPolygonF([pos(x + fx + lx, y + fy + ly), pos(x + fx - lx, y + fy - ly),
                                 pos(x - fx - lx, y - fy - ly), pos(x - fx + lx, y - fy + ly)])
                color = self.colors[int(np.clip((h - self.low) / max(1e-4, self.high - self.low) * 255, 0, 255))]
                p.setBrush(color)
                p.setPen(QPen(QColor('#13202c'), 1 if self.view_mode == "FOLLOW" else 0.7))
                p.drawPolygon(poly)

            if self.points:
                cur_pt = self.points[-1]
                rover_pos = pos(cur_pt[0], cur_pt[1])
                p.setPen(QPen(QColor('#ffffff'), 3 if self.view_mode == "FOLLOW" else 2))
                p.setBrush(QColor('#68dfbc'))
                rad = 9 if self.view_mode == "FOLLOW" else 6
                p.drawEllipse(rover_pos, rad, rad)

                if self.view_mode == "FOLLOW":
                    head = cur_pt[4]
                    p.setPen(QPen(QColor('#68dfbc'), 3))
                    p.drawLine(rover_pos, rover_pos + QPointF(22 * math.cos(head), -22 * math.sin(head)))

            p.restore()

            p.setPen(QColor('#8ea6be'))
            p.drawText(QRectF(plot.x() + 8, plot.y() + 6, plot.width() - 30, 20),
                       f"MODE: {self.view_mode} (Span: {span:.0f}m) · {len(self.points)} cuts")
        else:
            p.setPen(QColor('#8fa2b8'))
            p.drawText(plot, Qt.AlignmentFlag.AlignCenter, 'Waiting for RTK position fix and movement...')

        p.setPen(QColor('#b4c7d7'))
        p.drawText(QRectF(plot.right() - 28, plot.y() + 8, 20, 20), Qt.AlignmentFlag.AlignCenter, '↑ N')

        # Continuous Dual-Legend
        gx, gy, gw = 125, height - 38, width - 150
        gradient = QLinearGradient(gx, gy, gx + gw, gy)
        for i in range(0, 256, 5):
            gradient.setColorAt(i / 255, self.colors[i])
        gradient.setColorAt(1, self.colors[-1])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(gradient)
        p.drawRoundedRect(QRectF(gx, gy, gw, 8), 4, 4)
        p.setPen(QColor('#9cb0c4'))
        p.drawText(QRectF(14, gy - 18, 105, 18), 'Height / cm')
        p.drawText(QRectF(14, gy + 12, 105, 18), 'Yield / kg/ha')
        for f in (0, .25, .5, .75, 1):
            value = self.low + f * (self.high - self.low)
            p.drawText(QRectF(gx + f * gw - 28, gy - 20, 56, 18), Qt.AlignmentFlag.AlignCenter, f'{value:.1f}')
            p.drawText(QRectF(gx + f * gw - 36, gy + 12, 72, 18), Qt.AlignmentFlag.AlignCenter, f'{value * self.coeff:.0f}')


# ==========================================
# Main Dashboard Window
# ==========================================
class MissionWindow(QMainWindow):
    def __init__(self, paddock_name, mission_type, resume_mode=False):
        super().__init__()
        self.stop_requested = False
        self.paddock_id = paddock_name
        self.mission_mode = mission_type
        self.resume_mode = resume_mode

        tag = f"{self.paddock_id} [{self.mission_mode}]" + (" (RESUMED)" if resume_mode else "")
        self.setWindowTitle(f'Forage Vision · {tag}')
        self.resize(1640, 980)
        self.setMinimumSize(1180, 780)

        root = QWidget()
        root.setObjectName('root')
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(18, 14, 18, 12)
        main.setSpacing(10)

        # Header bar
        header = QHBoxLayout()
        brand = QVBoxLayout()
        brand.addWidget(label('FORAGE / VISION', 'title'))
        brand.addWidget(label(tag, 'eyebrow'))
        header.addLayout(brand)
        header.addStretch()

        self.clock = label('', 'muted')
        header.addWidget(self.clock)

        self.stop = QPushButton('Finish session (Q)')
        self.stop.setObjectName('stop')
        self.stop.clicked.connect(self.request_stop)
        header.addWidget(self.stop)

        full = QPushButton('Fullscreen (F11)')
        full.clicked.connect(self.toggle_fullscreen)
        header.addWidget(full)
        main.addLayout(header)

        # -------------------------------------------------------------
        # TOP METRICS ROW: 5 CARDS (Dual Instant/Average & Total Area)
        # -------------------------------------------------------------
        metrics = QHBoxLayout()
        metrics.setSpacing(10)

        # 1. Canopy Height (Instantaneous on top, Average below)
        self.card_height = DualMetricCard('CROP CANOPY HEIGHT', 'cm', '#68dfbc')
        metrics.addWidget(self.card_height, 1)

        # 2. Yield Rate (Instantaneous on top, Average below)
        self.card_yield_rate = DualMetricCard('FORAGE YIELD RATE', 'kg/ha', '#80c8ff')
        metrics.addWidget(self.card_yield_rate, 1)

        # 3. Session Cumulative Yield (Total kg)
        self.card_total_yield = SingleMetricCard('ACCUMULATED BIOMASS', 'kg', '#f2cf87', sub_caption="Fresh Matter Harvested")
        metrics.addWidget(self.card_total_yield, 1)

        # 4. Total Area Covered (m² and hectares)
        self.card_area = SingleMetricCard('TOTAL SAMPLED AREA', 'm²', '#e8fff9', sub_caption="0.000 ha coverage")
        metrics.addWidget(self.card_area, 1)

        # 5. Total Distance Traveled
        self.card_dist = SingleMetricCard('TRANSECT DISTANCE', 'm', '#edf3f5', sub_caption="Linear run path")
        metrics.addWidget(self.card_dist, 1)

        main.addLayout(metrics)

        # Main 3-Column Splitter (Cameras Left | Square Map Center | Sidebar Right)
        body = QSplitter(Qt.Orientation.Horizontal)

        # 1. LEFT COLUMN: VERTICAL CAMERA STACK
        cam_col = QWidget()
        cam_layout = QVBoxLayout(cam_col)
        cam_layout.setContentsMargins(0, 0, 0, 0)
        cam_layout.setSpacing(10)

        self.rgb, self.depth = CameraView(), CameraView()
        self.depth_detail_lbl = label('0–60 cm Dynamic · Turbo', 'muted')

        container_rgb = card()
        c_rgb_layout = QVBoxLayout(container_rgb)
        c_rgb_layout.setContentsMargins(10, 8, 10, 8)
        titlebar_rgb = QHBoxLayout()
        titlebar_rgb.addWidget(label('RGB CAMERA', 'eyebrow'))
        titlebar_rgb.addStretch()
        titlebar_rgb.addWidget(label('4K Sensor · Aligned ROI', 'muted'))
        c_rgb_layout.addLayout(titlebar_rgb)
        c_rgb_layout.addWidget(self.rgb, 1)
        cam_layout.addWidget(container_rgb, 1)

        container_depth = card()
        c_depth_layout = QVBoxLayout(container_depth)
        c_depth_layout.setContentsMargins(10, 8, 10, 8)
        titlebar_depth = QHBoxLayout()
        titlebar_depth.addWidget(label('DEPTH CAMERA (CANOPY FOCUS)', 'eyebrow'))
        titlebar_depth.addStretch()
        titlebar_depth.addWidget(self.depth_detail_lbl)
        c_depth_layout.addLayout(titlebar_depth)
        c_depth_layout.addWidget(self.depth, 1)
        cam_layout.addWidget(container_depth, 1)

        body.addWidget(cam_col)

        # 2. CENTER COLUMN: SQUARE NAVIGATION MAP
        map_card = card()
        map_layout = QVBoxLayout(map_card)
        map_layout.setContentsMargins(12, 10, 12, 8)

        map_topbar = QHBoxLayout()
        map_topbar.addWidget(label('FIELD NAVIGATION', 'eyebrow'))

        self.nav_lightbar = QLabel("● ON TRACK")
        self.nav_lightbar.setStyleSheet("font-size: 14px; font-weight: 700; color: #68dfbc; background: #0e1b24; padding: 4px 12px; border-radius: 6px; border: 1px solid #233b4a;")
        map_topbar.addWidget(self.nav_lightbar)
        map_topbar.addStretch()

        self.view_btn = QPushButton("View: Full Overview (M)")
        self.view_btn.setObjectName("mode_toggle")
        self.view_btn.clicked.connect(self.toggle_map_view)
        map_topbar.addWidget(self.view_btn)

        map_layout.addLayout(map_topbar)
        self.field_map = SquareFieldMap()
        map_layout.addWidget(self.field_map, 1)
        body.addWidget(map_card)

        # 3. RIGHT COLUMN: TELEMETRY SIDEBAR
        sidebar = card()
        sidebar.setMinimumWidth(280)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 14, 16, 14)
        side.addWidget(label('SYSTEM STATUS', 'eyebrow'))

        self.badges = {}
        for key, title in [('rover_status', 'Rover motion'), ('cam_status', 'Camera'),
                           ('storage_status', 'Storage'), ('rtk_status', 'RTK position')]:
            row = QHBoxLayout()
            row.addWidget(label(title, 'muted'))
            row.addStretch()
            badge = label('IDLE')
            self.badges[key] = badge
            row.addWidget(badge)
            side.addLayout(row)

        side.addSpacing(14)
        side.addWidget(label('SESSION TELEMETRY', 'eyebrow'))
        self.telemetry = {}
        rows = [('mean_dist_cm', 'Canopy distance'), ('range', 'Height range'),
                ('speed_mps', 'Rover speed'), ('yield_frame_g', 'Yield / image'),
                ('sampled_area', 'Sampled area'), ('saved_frames', 'Saved cuts'),
                ('frames_captured', 'Live frames'), ('queue_size', 'Write queue'),
                ('fps', 'Loop rate')]

        for key, title in rows:
            row = QHBoxLayout()
            row.addWidget(label(title, 'muted'))
            row.addStretch()
            value = label('—')
            self.telemetry[key] = value
            row.addWidget(value)
            side.addLayout(row)

        side.addStretch()
        self.elapsed = label('SESSION  /  00:00:00', 'eyebrow')
        side.addWidget(self.elapsed)

        body.addWidget(sidebar)

        body.setSizes([380, 760, 280])
        body.setStretchFactor(0, 0)
        body.setStretchFactor(1, 1)
        body.setStretchFactor(2, 0)
        main.addWidget(body, 1)

        # Footer
        footer = QHBoxLayout()
        self.status = label(f"Paddock: {self.paddock_id} · Mode: {self.mission_mode}", 'muted')
        footer.addWidget(self.status, 1)
        footer.addWidget(label('Hotkeys:  [M] Toggle Map Zoom   [Q] Finish Session   [F11] Fullscreen', 'muted'))
        main.addLayout(footer)

        # Shortcuts
        QShortcut(QKeySequence("F11"), self).activated.connect(self.toggle_fullscreen)
        QShortcut(QKeySequence("Q"), self).activated.connect(self.request_stop)
        QShortcut(QKeySequence("M"), self).activated.connect(self.toggle_map_view)

        self.started = time.monotonic()

    def toggle_map_view(self):
        new_mode = self.field_map.toggle_view_mode()
        btn_txt = "View: Close-Up Follow (M)" if new_mode == "FOLLOW" else "View: Full Overview (M)"
        self.view_btn.setText(btn_txt)

    def toggle_fullscreen(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def request_stop(self):
        self.stop_requested = True
        self.stop.setEnabled(False)
        self.status.setText('Finishing session · writing outputs to disk…')

    def closeEvent(self, event):
        self.request_stop()
        event.ignore()

    def refresh_frame(self, snapshot):
        self.clock.setText(datetime.datetime.now().strftime('%d %b %Y  ·  %H:%M:%S'))
        elapsed = int(time.monotonic() - self.started)
        self.elapsed.setText(f'SESSION  /  {elapsed//3600:02d}:{elapsed//60%60:02d}:{elapsed%60:02d}')
        self.apply_snapshot(snapshot)
        QApplication.processEvents()
        return self.stop_requested

    def apply_snapshot(self, s):
        m = s['metrics']

        # 1. Height Card (Instant top, Average below)
        self.card_height.set_values(
            f"{m['mean_height_cm']:.1f}",
            f"{m['avg_height_cm']:.1f} cm"
        )

        # 2. Yield Rate Card (Instant top, Average below)
        self.card_yield_rate.set_values(
            f"{m['yield_kg_ha']:,.0f}",
            f"{m['avg_yield_kg_ha']:,.0f} kg/ha"
        )

        # 3. Session Biomass
        self.card_total_yield.set_value(
            f"{m['session_yield_kg']:.3f}",
            f"{m['session_yield_kg']*1000.0:.0f} g accumulated"
        )

        # 4. Total Sampled Area Covered
        self.card_area.set_value(
            f"{m['area_covered_m2']:.1f}",
            f"{m['area_covered_ha']:.4f} ha footprint"
        )

        # 5. Transect Distance
        self.card_dist.set_value(
            f"{m['total_dist_m']:.1f}",
            f"{m['saved_frames']} sampled cuts"
        )

        self.rgb.set_frame(s.get('rgb'))
        self.depth.set_frame(s.get('depth'))
        self.field_map.set_data(s)

        if 'depth_band_label' in s:
            self.depth_detail_lbl.setText(s['depth_band_label'])

        guidance_val = m.get('guidance_text', '● ON TRACK')
        self.nav_lightbar.setText(guidance_val)
        if "ON TRACK" in guidance_val:
            self.nav_lightbar.setStyleSheet("font-size: 14px; font-weight: 700; color: #68dfbc; background: #0c211a; padding: 4px 12px; border-radius: 6px; border: 1px solid #1f6b53;")
        else:
            self.nav_lightbar.setStyleSheet("font-size: 14px; font-weight: 700; color: #ffd15c; background: #2b220d; padding: 4px 12px; border-radius: 6px; border: 1px solid #856114;")

        for key, badge in self.badges.items():
            value = m[key].replace('_', ' ')
            badge.setText(value)
            color = '#68dfbc' if value in ('MOVING', 'CAPTURING', 'LOGGING', 'FIX ACTIVE') else '#f2cf87'
            if value in ('OFFLINE', 'NO POSITION', 'TIMED OUT'):
                color = '#ffb9b9'
            badge.setStyleSheet(f'color: {color}; font-weight: 600;')

        values = dict(
            mean_dist_cm=f"{m['mean_dist_cm']:.1f} cm",
            range=f"{m['dyn_min_h']:.1f}–{m['dyn_max_h']:.1f} cm",
            speed_mps=f"{m['speed_mps']:.2f} m/s",
            yield_frame_g=f"{m['yield_frame_g']:.1f} g",
            sampled_area=f"{m['area_covered_m2']:.1f} m²",
            saved_frames=f"{m['saved_frames']:,}",
            frames_captured=f"{m['frames_captured']:,}",
            queue_size=f"{m['queue_size']} / 300",
            fps=f"{m['fps']:.1f} FPS"
        )
        for key, value in values.items():
            self.telemetry[key].setText(value)


# ==========================================
# Main Startup Initialization & Resume
# ==========================================
qt_app = QApplication.instance() or QApplication(sys.argv[:1])
qt_app.setStyle('Fusion')
qt_app.setStyleSheet(STYLE)
qt_app.setFont(QFont('Segoe UI', 10))

startup_dialog = MissionStartupDialog()
if startup_dialog.exec() != QDialog.Accepted:
    print("Mission setup cancelled by user. Exiting.")
    sys.exit(0)

paddock_id, mission_mode, resume_folder, pre_csv_file_used = startup_dialog.get_results()

pre_reference_points = []
if mission_mode == "POST_GRAZING" and pre_csv_file_used and os.path.exists(pre_csv_file_used):
    print(f"✅ Loading Pre-Grazing reference track from: {pre_csv_file_used}")
    with open(pre_csv_file_used, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                pre_reference_points.append((float(row['lat']), float(row['lon']), float(row['mean_height_cm'])))
            except (ValueError, KeyError):
                continue
    print(f"   Loaded {len(pre_reference_points)} waypoint references for path guidance.")

if resume_folder and os.path.exists(resume_folder):
    output_folder = resume_folder
    print(f"\n⚡ RESUMING INTERRUPTED SESSION: {output_folder}")
else:
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    output_folder = os.path.join(".", paddock_id, f"{mission_mode}_{timestamp}")
    os.makedirs(output_folder, exist_ok=True)

rgb_folder = os.path.join(output_folder, "rgb_full")
os.makedirs(rgb_folder, exist_ok=True)

depth_folder_base = os.path.join(output_folder, "depth_full_aligned")
png_folder = os.path.join(depth_folder_base, "png16")
npy_folder = os.path.join(depth_folder_base, "npy")
os.makedirs(depth_folder_base, exist_ok=True)
os.makedirs(png_folder, exist_ok=True)
os.makedirs(npy_folder, exist_ok=True)

x_steps, y_steps, roi_rects_px, roi_bbox_px = compute_roi_pixel_rects(
    cfg.RGB_W, cfg.RGB_H,
    cfg.START_X, cfg.END_X, cfg.START_Y, cfg.END_Y,
    cfg.STEP_X, cfg.STEP_Y
)

csv_all_frames = os.path.join(output_folder, f"{paddock_id}_{mission_mode}_all_frames.csv")
ensure_csv_header(csv_all_frames, x_steps, y_steps)

csv_selected_steps = os.path.join(output_folder, f"{paddock_id}_{mission_mode}_selected_steps.csv")
ensure_csv_header(csv_selected_steps, x_steps, y_steps)

csv_summary_path = os.path.join(output_folder, f"{paddock_id}_{mission_mode}_summary_results.csv")
final_map_export_path = os.path.join(output_folder, f"{paddock_id}_{mission_mode}_field_map.png")

metadata = {
    "paddock_id": paddock_id,
    "mission_mode": mission_mode,
    "pre_reference_csv": str(pre_csv_file_used),
    "run_folder": os.path.basename(output_folder),
    "created_local": datetime.datetime.now().isoformat(),
    "camera_height_cm": bcfg.CAMERA_MOUNT_HEIGHT_CM,
    "yield_coefficient": bcfg.YIELD_COEFFICIENT,
    "roi_dimensions_m": {"length": bcfg.ROI_LENGTH_M, "width": bcfg.ROI_WIDTH_M, "area_m2": bcfg.ROI_GROUND_AREA_M2},
    "save_only_accumulated_frames": bcfg.SAVE_ONLY_ACCUMULATED_FRAMES
}
save_json_once(os.path.join(output_folder, "run_metadata.json"), metadata)


# ==========================================
# Restore State if Resuming
# ==========================================
restored_session_yield_g = 0.0
restored_distance_m = 0.0
restored_saved_frames = 0
historical_boxes_raw = []

if resume_folder and os.path.exists(csv_selected_steps):
    print("🔄 Reading historical session cuts from CSV...")
    with open(csv_selected_steps, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                lat_v = float(row['lat'])
                lon_v = float(row['lon'])
                h_v = float(row['mean_height_cm'])
                y_v = float(row['yield_kg_ha'])
                restored_session_yield_g = float(row['accumulated_yield_kg']) * 1000.0
                restored_distance_m = float(row['total_dist_traveled_m'])
                historical_boxes_raw.append((lat_v, lon_v, h_v, y_v))
                restored_saved_frames += 1
            except (ValueError, KeyError):
                continue
    print(f"✅ Successfully recovered: {restored_saved_frames} cuts, {restored_distance_m:.1f}m traveled, {restored_session_yield_g/1000.0:.3f}kg accumulated!")


# ==========================================
# DepthAI Pipeline Setup
# ==========================================
pipeline = dai.Pipeline()

camRgb = pipeline.create(dai.node.ColorCamera)
camRgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_4_K)

safe_fps = min(getattr(cfg, "FPS", 15), 15)
camRgb.setFps(safe_fps)
camRgb.setVideoSize(cfg.RGB_W, cfg.RGB_H)
camRgb.setInterleaved(False)
camRgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.RGB)

videoEnc = pipeline.create(dai.node.VideoEncoder)
videoEnc.setDefaultProfilePreset(safe_fps, dai.VideoEncoderProperties.Profile.MJPEG)
videoEnc.setQuality(95)

xoutRgb = pipeline.create(dai.node.XLinkOut)
xoutRgb.setStreamName("rgb_mjpeg")

camRgb.video.link(videoEnc.input)
videoEnc.bitstream.link(xoutRgb.input)

monoLeft = pipeline.create(dai.node.MonoCamera)
monoRight = pipeline.create(dai.node.MonoCamera)
stereo = pipeline.create(dai.node.StereoDepth)
spatialLocationCalculator = pipeline.create(dai.node.SpatialLocationCalculator)

xoutDepth = pipeline.create(dai.node.XLinkOut)
xoutSpatialData = pipeline.create(dai.node.XLinkOut)

xoutDepth.setStreamName("depth")
xoutSpatialData.setStreamName("spatialData")

monoLeft.setResolution(dai.MonoCameraProperties.SensorResolution.THE_800_P)
monoLeft.setCamera("left")
monoRight.setResolution(dai.MonoCameraProperties.SensorResolution.THE_800_P)
monoRight.setCamera("right")

stereo.setDefaultProfilePreset(preset_from_string(getattr(cfg, "STEREO_PRESET", "DEFAULT")))
stereo.setLeftRightCheck(bool(getattr(cfg, "LEFT_RIGHT_CHECK", True)))
stereo.setSubpixel(bool(getattr(cfg, "SUBPIXEL", True)))

stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
stereo.setOutputSize(1920, 1080)

spatialLocationCalculator.inputConfig.setWaitForMessage(False)

for c in range(x_steps):
    for r in range(y_steps):
        roi_cfg = dai.SpatialLocationCalculatorConfigData()
        roi_cfg.depthThresholds.lowerThreshold = int(cfg.DEPTH_MIN_MM)
        roi_cfg.depthThresholds.upperThreshold = int(cfg.DEPTH_MAX_MM)
        x1 = cfg.START_X + c * cfg.STEP_X
        x2 = x1 + cfg.STEP_X
        y1 = cfg.START_Y + r * cfg.STEP_Y
        y2 = y1 + cfg.STEP_Y
        roi_cfg.roi = dai.Rect(dai.Point2f(x1, y1), dai.Point2f(x2, y2))
        spatialLocationCalculator.initialConfig.addROI(roi_cfg)

monoLeft.out.link(stereo.left)
monoRight.out.link(stereo.right)
stereo.depth.link(spatialLocationCalculator.inputDepth)
stereo.depth.link(xoutDepth.input)
spatialLocationCalculator.out.link(xoutSpatialData.input)


# ==========================================
# Run Acquisition Loop
# ==========================================
qt_dashboard = MissionWindow(paddock_name=paddock_id, mission_type=mission_mode, resume_mode=bool(resume_folder))
qt_dashboard.show()
qt_app.processEvents()

with dai.Device(pipeline) as device:
    if getattr(cfg, "ENABLE_IR_PROJECTOR", False):
        try:
            device.setIrLaserDotProjectorIntensity(int(getattr(cfg, "IR_PROJECTOR_INTENSITY", 1000)))
        except Exception:
            pass

    qRgb = device.getOutputQueue(name="rgb_mjpeg", maxSize=4, blocking=False)
    qDepth = device.getOutputQueue(name="depth", maxSize=4, blocking=False)
    qSpatial = device.getOutputQueue(name="spatialData", maxSize=4, blocking=False)

    rtk_sock = open_rtk_tcp()
    rtk_started = False
    last_good_fix = None
    last_good_fix_time = None
    frame_count = 0
    saved_frames_count = restored_saved_frames
    last_fps_time = time.time()
    last_camera_frame_time = time.time()

    session_total_yield_g = restored_session_yield_g
    accumulated_samples_count = restored_saved_frames
    total_distance_traveled_m = restored_distance_m
    last_accum_lat = None
    last_accum_lon = None
    last_accum_time = time.monotonic()
    current_speed_mps = 0.0
    guidance_message = "● ON TRACK"

    origin_lat = None
    origin_lon = None
    field_footprint_boxes = []
    pre_ghost_points_local = []
    accumulated_heights = [pt[2] for pt in historical_boxes_raw]
    accumulated_yields_kg_ha = [pt[3] for pt in historical_boxes_raw]

    dyn_min_h = float(np.min(accumulated_heights)) if accumulated_heights else 0.0
    dyn_max_h = max(60.0, float(np.max(accumulated_heights))) if accumulated_heights else 60.0
    last_drawn_map_canvas = None

    while True:
        fix = rtk_tcp_try_get_fix(rtk_sock)
        now_mono = time.monotonic()

        if fix is not None:
            last_good_fix = fix
            last_good_fix_time = now_mono

        if not rtk_started and bool(getattr(cfg, "RTK_REQUIRE_FIX", False)):
            if last_good_fix is None:
                time.sleep(0.01)
                continue
            else:
                rtk_started = True
        else:
            if not rtk_started:
                rtk_started = True

        if bool(getattr(cfg, "RTK_STOP_ON_LOSS", False)):
            if last_good_fix_time is None:
                break
            else:
                silence = now_mono - last_good_fix_time
                if silence > float(getattr(cfg, "RTK_MAX_SILENCE_S", 15.0)):
                    break

        if last_good_fix is None:
            rtk_ts_csv, rtk_ts_file, lat_str, lon_str = "0_0", "0_0", "0", "0"
            lat_f, lon_f = 0.0, 0.0
            rtk_status_text = "OFFLINE"
            rtk_badge_color = (100, 100, 240)
        else:
            rtk_ts_csv, rtk_ts_file, lat_str, lon_str = last_good_fix
            try:
                lat_f, lon_f = float(lat_str), float(lon_str)
            except ValueError:
                lat_f, lon_f = 0.0, 0.0

            if (now_mono - last_good_fix_time) <= 3.0:
                rtk_status_text = "FIX ACTIVE"
                rtk_badge_color = (74, 222, 128)
            else:
                rtk_status_text = "STALE FIX"
                rtk_badge_color = (96, 165, 250)

        inRgb = qRgb.tryGet()
        inDepth = qDepth.tryGet()
        inSpatial = qSpatial.tryGet()

        if inRgb is None or inDepth is None or inSpatial is None:
            if time.time() - last_camera_frame_time > 1.5:
                cam_status_text = "TIMED OUT"
                cam_badge_color = (100, 100, 240)
            time.sleep(0.001)
            continue

        last_camera_frame_time = time.time()
        cam_status_text = "CAPTURING"
        cam_badge_color = (74, 222, 128)

        rgb_data = inRgb.getData()
        depth_frame = inDepth.getFrame()

        # Compute Biomass and Height
        spatialData = inSpatial.getSpatialLocations()
        z_list_cm = []
        valid_cell_distances = []

        for sd in spatialData:
            z_cm = round(sd.spatialCoordinates.z / 10.0, 2)
            z_list_cm.append(z_cm)
            if z_cm > 0:
                valid_cell_distances.append(z_cm)

        if len(valid_cell_distances) > 0:
            mean_dist_cm = float(np.mean(valid_cell_distances))
            raw_height = bcfg.CAMERA_MOUNT_HEIGHT_CM - mean_dist_cm
            mean_height_cm = float(np.clip(raw_height, bcfg.MIN_VALID_CROP_HEIGHT_CM, bcfg.MAX_VALID_CROP_HEIGHT_CM))
        else:
            mean_dist_cm = 0.0
            mean_height_cm = 0.0

        yield_kg_ha = max(0.0, mean_height_cm * bcfg.YIELD_COEFFICIENT)
        yield_frame_g = yield_kg_ha * bcfg.ROI_GROUND_AREA_M2 * bcfg.GRAMS_PER_KG_HA_PER_M2

        is_accum_step = False

        if lat_f != 0.0 and lon_f != 0.0:
            if origin_lat is None or origin_lon is None:
                origin_lat, origin_lon = lat_f, lon_f

                # Reconstruct recovered historical boxes
                if historical_boxes_raw:
                    for h_idx in range(len(historical_boxes_raw)):
                        h_lat, h_lon, h_h, h_y = historical_boxes_raw[h_idx]
                        hx, hy = latlon_to_local_meters(h_lat, h_lon, origin_lat, origin_lon)
                        if h_idx > 0:
                            h_lat_prev, h_lon_prev = historical_boxes_raw[h_idx - 1][:2]
                            hpx, hpy = latlon_to_local_meters(h_lat_prev, h_lon_prev, origin_lat, origin_lon)
                            h_angle = math.atan2(hy - hpy, hx - hpx)
                        else:
                            h_angle = 0.0
                        field_footprint_boxes.append((hx, hy, h_h, h_y, h_angle))

                # Project Pre-Grazing Ghost Track
                if pre_reference_points:
                    pre_ghost_points_local = [
                        latlon_to_local_meters(plat, plon, origin_lat, origin_lon)
                        for plat, plon, _ in pre_reference_points
                    ]

            cur_xm, cur_ym = latlon_to_local_meters(lat_f, lon_f, origin_lat, origin_lon)

            if last_accum_lat is None or last_accum_lon is None:
                last_accum_lat, last_accum_lon = lat_f, lon_f
                is_accum_step = True
                heading_rad = 0.0
            else:
                d_step = haversine_distance_m(last_accum_lat, last_accum_lon, lat_f, lon_f)
                dt = max(1e-4, now_mono - last_accum_time)
                current_speed_mps = d_step / dt

                if bcfg.ACCUMULATION_MODE == "HYBRID_DISTANCE":
                    if d_step >= bcfg.MIN_ADVANCE_DIST_M and current_speed_mps >= bcfg.MIN_SPEED_MPS:
                        is_accum_step = True
                elif bcfg.ACCUMULATION_MODE == "TIME_INTERVAL":
                    if (now_mono - last_accum_time) >= bcfg.TIME_INTERVAL_S:
                        is_accum_step = True
                else:
                    is_accum_step = True

                if is_accum_step:
                    total_distance_traveled_m += d_step
                    x_prev, y_prev = latlon_to_local_meters(last_accum_lat, last_accum_lon, origin_lat, origin_lon)
                    heading_rad = math.atan2(cur_ym - y_prev, cur_xm - x_prev)
                    last_accum_lat, last_accum_lon = lat_f, lon_f
                    last_accum_time = now_mono

            if pre_ghost_points_local:
                _, guidance_message = compute_cross_track_error(cur_xm, cur_ym, pre_ghost_points_local)
            else:
                guidance_message = "PATH RECORDING"

            if is_accum_step and mean_height_cm > 0.0:
                field_footprint_boxes.append((cur_xm, cur_ym, mean_height_cm, yield_kg_ha, heading_rad))
                accumulated_heights.append(mean_height_cm)
                accumulated_yields_kg_ha.append(yield_kg_ha)
                session_total_yield_g += yield_frame_g
                accumulated_samples_count += 1

                dyn_min_h = float(np.min(accumulated_heights))
                dyn_max_h = max(60.0, float(np.max(accumulated_heights)))

        session_total_yield_kg = session_total_yield_g / 1000.0

        # Compute Session Averages & Sampled Area
        avg_height_cm = float(np.mean(accumulated_heights)) if accumulated_heights else mean_height_cm
        avg_yield_kg_ha = float(np.mean(accumulated_yields_kg_ha)) if accumulated_yields_kg_ha else yield_kg_ha
        total_sampled_area_m2 = accumulated_samples_count * bcfg.ROI_GROUND_AREA_M2
        total_sampled_area_ha = total_sampled_area_m2 / 10000.0

        # Curated Disk Storage
        lat_tag = encode_latlon_for_filename(lat_str, "lat")
        lon_tag = encode_latlon_for_filename(lon_str, "lon")
        frame_id = f"{rtk_ts_file}_{lat_tag}_{lon_tag}_f{frame_count:06d}"
        rgb_file = f"rgb_{frame_id}.jpg"
        depth_file = f"depth_{frame_id}.png"

        should_save_to_disk = is_accum_step if bcfg.SAVE_ONLY_ACCUMULATED_FRAMES else True

        if should_save_to_disk:
            save_queue.put({'type': 'jpg', 'path': os.path.join(rgb_folder, rgb_file), 'data': rgb_data})
            if getattr(cfg, "SAVE_DEPTH_PNG16", True):
                save_queue.put({'type': 'png', 'path': os.path.join(png_folder, depth_file), 'data': depth_frame.astype(np.uint16)})
            if getattr(cfg, "SAVE_DEPTH_NPY", False):
                save_queue.put({'type': 'npy', 'path': os.path.join(npy_folder, f"depth_{frame_id}.npy"), 'data': depth_frame})
            saved_frames_count += 1

        # Dual CSV Logging
        append_to_csv(
            rtk_ts_csv, frame_id, paddock_id, mission_mode, rgb_file, depth_file, lat_str, lon_str,
            mean_dist_cm, mean_height_cm, yield_kg_ha, yield_frame_g,
            session_total_yield_kg, total_distance_traveled_m, should_save_to_disk,
            z_list_cm, csv_all_frames
        )

        if is_accum_step:
            append_to_csv(
                rtk_ts_csv, frame_id, paddock_id, mission_mode, rgb_file, depth_file, lat_str, lon_str,
                mean_dist_cm, mean_height_cm, yield_kg_ha, yield_frame_g,
                session_total_yield_kg, total_distance_traveled_m, should_save_to_disk,
                z_list_cm, csv_selected_steps
            )

        # Status Badges
        if lat_f == 0.0 and lon_f == 0.0:
            rover_status_text = "NO POSITION"
            rover_badge_color = (100, 100, 240)
        elif current_speed_mps >= bcfg.MIN_SPEED_MPS:
            rover_status_text = "MOVING"
            rover_badge_color = (74, 222, 128)
        else:
            rover_status_text = "STOPPED"
            rover_badge_color = (250, 204, 21)

        storage_status_text = "LOGGING" if should_save_to_disk else "WAIT_DIST"
        storage_badge_color = (74, 222, 128) if should_save_to_disk else (160, 160, 160)

        now = time.time()
        fps = 1.0 / max(1e-6, now - last_fps_time)
        last_fps_time = now

        # Qt UI Presentation
        if getattr(cfg, "SHOW_RGB_WINDOW", True):
            display_rgb = cv2.imdecode(rgb_data, cv2.IMREAD_COLOR)
            if getattr(cfg, "DRAW_ROI_GRID_OVERLAY", True):
                display_rgb = draw_roi_overlay(display_rgb, roi_rects_px=roi_rects_px, bbox_px=roi_bbox_px)

            # Dynamic 0–60+ cm Depth Colormap
            mount_mm = bcfg.CAMERA_MOUNT_HEIGHT_CM * 10.0
            active_canopy_ceiling_cm = max(60.0, dyn_max_h)

            depth_ground_mm = mount_mm + 50.0
            depth_canopy_top_mm = max(300.0, mount_mm - (active_canopy_ceiling_cm * 10.0) - 30.0)

            valid_depth_mask = (depth_frame > 300) & (depth_frame < depth_ground_mm + 150)
            depth_clipped = np.clip(depth_frame.astype(np.float32), depth_canopy_top_mm, depth_ground_mm)

            depth_scaled_8u = ((depth_ground_mm - depth_clipped) / max(1.0, depth_ground_mm - depth_canopy_top_mm) * 255.0).astype(np.uint8)
            turbo_live = cv2.applyColorMap(depth_scaled_8u, cv2.COLORMAP_TURBO)
            turbo_live[~valid_depth_mask] = [0, 0, 0]

            depth_range_text = f"0–{active_canopy_ceiling_cm:.0f}cm ({int(depth_canopy_top_mm)}–{int(depth_ground_mm)}mm)"

            view_unified_map = render_unified_spatial_map(
                800, 800, field_footprint_boxes,
                pre_ghost_points_local=pre_ghost_points_local,
                dynamic_min_h=dyn_min_h, dynamic_max_h=dyn_max_h,
                yield_coeff=bcfg.YIELD_COEFFICIENT
            )
            last_drawn_map_canvas = view_unified_map.copy()

            dash_metrics = {
                "rover_status": rover_status_text, "rover_color": rover_badge_color,
                "cam_status": cam_status_text, "cam_color": cam_badge_color,
                "storage_status": storage_status_text, "storage_color": storage_badge_color,
                "rtk_status": rtk_status_text, "rtk_color": rtk_badge_color,
                "mean_dist_cm": mean_dist_cm,
                "mean_height_cm": mean_height_cm,
                "avg_height_cm": avg_height_cm,
                "yield_kg_ha": yield_kg_ha,
                "avg_yield_kg_ha": avg_yield_kg_ha,
                "dyn_min_h": dyn_min_h, "dyn_max_h": dyn_max_h,
                "guidance_text": guidance_message,
                "yield_frame_g": yield_frame_g,
                "session_yield_kg": session_total_yield_kg,
                "area_covered_m2": total_sampled_area_m2,
                "area_covered_ha": total_sampled_area_ha,
                "total_dist_m": total_distance_traveled_m,
                "speed_mps": current_speed_mps,
                "frames_captured": frame_count + 1,
                "saved_frames": saved_frames_count,
                "queue_size": save_queue.qsize(),
                "fps": fps
            }

            stop_requested = qt_dashboard.refresh_frame(dict(
                rgb=display_rgb, depth=turbo_live, metrics=dash_metrics,
                depth_band_label=depth_range_text,
                points=field_footprint_boxes,
                pre_ghost_points=pre_ghost_points_local,
                map_config=(bcfg.ROI_LENGTH_M, bcfg.ROI_WIDTH_M, bcfg.YIELD_COEFFICIENT),
                rois=roi_rects_px, source_size=(cfg.RGB_W, cfg.RGB_H),
                depth_range=(depth_canopy_top_mm, depth_ground_mm)))

            if stop_requested:
                print("\n✅ Stopped by user. Finalizing outputs...")
                break

        frame_count += 1

    try:
        if rtk_sock is not None:
            rtk_sock.close()
    except Exception:
        pass


# ==========================================
# Post-Mission Exports
# ==========================================
print("\n" + "="*55)
print(f"📊 SAVING {mission_mode} SUMMARY RESULTS FOR {paddock_id}...")
print("="*55)

avg_height = float(np.mean(accumulated_heights)) if len(accumulated_heights) > 0 else 0.0
min_height = float(np.min(accumulated_heights)) if len(accumulated_heights) > 0 else 0.0
max_height = float(np.max(accumulated_heights)) if len(accumulated_heights) > 0 else 0.0
std_height = float(np.std(accumulated_heights)) if len(accumulated_heights) > 0 else 0.0

avg_yield_kg_ha = float(np.mean(accumulated_yields_kg_ha)) if len(accumulated_yields_kg_ha) > 0 else 0.0
total_sampled_area_m2 = accumulated_samples_count * bcfg.ROI_GROUND_AREA_M2
total_sampled_area_ha = total_sampled_area_m2 / 10000.0

summary_dict = {
    "Paddock ID": (paddock_id, "text"),
    "Mission Mode": (mission_mode, "text"),
    "Pre-Grazing Reference CSV": (str(pre_csv_file_used), "file"),
    "Total Measured Biomass Yield": (f"{session_total_yield_kg:.4f}", "kg"),
    "Total Measured Biomass Yield (Grams)": (f"{session_total_yield_g:.2f}", "grams"),
    "Average Crop Height": (f"{avg_height:.2f}", "cm"),
    "Minimum Crop Height": (f"{min_height:.2f}", "cm"),
    "Maximum Crop Height": (f"{max_height:.2f}", "cm"),
    "Standard Deviation Crop Height": (f"{std_height:.2f}", "cm"),
    "Mean Yield Rate": (f"{avg_yield_kg_ha:.2f}", "kg/ha"),
    "Total Distance Traveled": (f"{total_distance_traveled_m:.2f}", "meters"),
    "Total Ground Area Sampled": (f"{total_sampled_area_m2:.2f}", "m^2"),
    "Total Ground Area Sampled (Hectares)": (f"{total_sampled_area_ha:.5f}", "ha"),
    "Total Clean Spatial Cuts": (f"{accumulated_samples_count}", "patches"),
    "Total Saved Image Pairs": (f"{saved_frames_count}", "frames"),
    "Total Raw Hardware Frames Captured": (f"{frame_count}", "frames"),
    "Camera Height Datum": (f"{bcfg.CAMERA_MOUNT_HEIGHT_CM}", "cm"),
    "Yield Equation Coefficient": (f"{bcfg.YIELD_COEFFICIENT}", "kg/ha per cm height")
}

save_summary_csv(csv_summary_path, summary_dict)
print(f"📁 Session Summary CSV exported to:\n   {csv_summary_path}")

if last_drawn_map_canvas is not None:
    cv2.imwrite(final_map_export_path, last_drawn_map_canvas)
    print(f"🗺️  Field Mission Map PNG exported to:\n   {final_map_export_path}")

print("\nFlushing remaining files to disk... (Do not close)")
save_queue.put(None)
writer_thread.join()
cv2.destroyAllWindows()
if qt_dashboard is not None:
    qt_dashboard.hide()
    qt_app.processEvents()
print("✅ Done. All data safely stored.")