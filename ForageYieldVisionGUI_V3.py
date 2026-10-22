"""Forage Vision V2 — dashboard-only Qt makeover.

Additional UI dependency: python -m pip install PySide6
Run this file in the same working environment and directory as your original,
alongside your unchanged config.py and biomass_config.py.

Acquisition, pipeline settings, yield/height equations, RTK rules, logging,
full-resolution saves, summary CSV and map-export renderer are retained.
The Qt dashboard replaces only the composed OpenCV display window.
No demo mode, extra acquisition thread, preview timer, or processing throttle.
Actual GUI overhead and FPS must be measured on the target machine.
"""
# Uses TCP RTK data
# Optimized for 4K Resolution using On-Device MJPEG Encoding and Asynchronous File I/O.
# Features: Dynamic Auto-Ranging Color Scale for Height & Yield Maps, Real-Scale ROI Footprint Boxes.

import sys
print("Using Python:", sys.executable)

import csv
import cv2
import depthai as dai
import numpy as np
import datetime
import time
import os
import json
import socket
import threading
import queue
import math

import config as cfg
import biomass_config as bcfg

# =========================
# Asynchronous File Writer
# =========================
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


# =========================
# Helpers & Distance Math
# =========================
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

def make_roi_headers(x_steps: int, y_steps: int):
    return [f"c{c}r{r}d" for c in range(x_steps) for r in range(y_steps)]

def ensure_csv_header(csv_file: str, x_steps: int, y_steps: int):
    if not os.path.exists(csv_file) or os.path.getsize(csv_file) == 0:
        headers = [
            "rtk_ts", "frame_id", "rgb_file", "depth_file", "lat", "lon",
            "mean_distance_cm", "mean_height_cm", "yield_kg_ha", "yield_frame_g",
            "accumulated_yield_kg", "total_dist_traveled_m", "saved_image_flag"
        ] + make_roi_headers(x_steps, y_steps)
        with open(csv_file, "w", newline="") as f:
            csv.writer(f).writerow(headers)

def append_to_csv(rtk_ts: str, frame_id: str, rgb_file: str, depth_file: str,
                  lat: str, lon: str, mean_dist_cm: float, mean_h_cm: float,
                  yield_kg_ha: float, yield_frame_g: float, session_kg: float,
                  dist_m: float, saved_flag: bool, z_list_cm, csv_file: str):
    row = [
        rtk_ts, frame_id, rgb_file, depth_file, lat, lon,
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


# =========================
# RTK TCP Connection
# =========================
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


# =========================
# ROI mapping & Overlay
# =========================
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


# ===================================================================
# Unified Spatial Map with DYNAMIC Auto-Ranging Color Scale
# ===================================================================
def render_unified_spatial_map(map_w: int, map_h: int, data_points: list,
                               dynamic_min_h: float, dynamic_max_h: float,
                               yield_coeff: float) -> np.ndarray:
    """
    Renders top-down 2D map where each data point is drawn as an oriented
    rectangular bounding box accurately scaled to the real ROI footprint.
    The Turbo color scale adjusts dynamically based on the observed min and max crop height.
    """
    canvas = np.zeros((map_h, map_w, 3), dtype=np.uint8)
    canvas[:] = (32, 32, 36)

    # Top Title Bar with dynamic range notice
    cv2.rectangle(canvas, (0, 0), (map_w, 28), (45, 45, 52), -1)
    title_str = f"CANOPY SPATIAL MAP (DYNAMIC RANGE: {dynamic_min_h:.1f}cm - {dynamic_max_h:.1f}cm)"
    cv2.putText(canvas, title_str, (14, 19), cv2.FONT_HERSHEY_DUPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    # Plot Boundary Coordinates
    pad_x = 45
    plot_x1, plot_y1 = pad_x, 34
    plot_x2, plot_y2 = map_w - pad_x, map_h - 60
    plot_w = plot_x2 - plot_x1
    plot_h = plot_y2 - plot_y1

    # Light Canvas
    cv2.rectangle(canvas, (plot_x1, plot_y1), (plot_x2, plot_y2), (245, 245, 247), -1)
    cv2.rectangle(canvas, (plot_x1, plot_y1), (plot_x2, plot_y2), (180, 180, 190), 1)

    # Grid Lines
    for gx in range(plot_x1 + plot_w // 5, plot_x2, plot_w // 5):
        cv2.line(canvas, (gx, plot_y1), (gx, plot_y2), (225, 225, 230), 1)
    for gy in range(plot_y1 + plot_h // 4, plot_y2, plot_h // 4):
        cv2.line(canvas, (plot_x1, gy), (plot_x2, gy), (225, 225, 230), 1)

    h_range = max(1e-4, dynamic_max_h - dynamic_min_h)
    min_yield_kg_ha = dynamic_min_h * yield_coeff
    max_yield_kg_ha = dynamic_max_h * yield_coeff

    if len(data_points) > 0:
        xs = [pt[0] for pt in data_points]
        ys = [pt[1] for pt in data_points]

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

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

        half_l = bcfg.ROI_LENGTH_M / 2.0
        half_w = bcfg.ROI_WIDTH_M / 2.0

        for pt in data_points:
            x_m, y_m, h_cm, _, heading_rad = pt

            cos_h = math.cos(heading_rad)
            sin_h = math.sin(heading_rad)

            fx, fy = half_l * cos_h, half_l * sin_h
            lx, ly = -half_w * sin_h, half_w * cos_h

            corners_m = [
                (x_m + fx + lx, y_m + fy + ly),
                (x_m + fx - lx, y_m + fy - ly),
                (x_m - fx - lx, y_m - fy - ly),
                (x_m - fx + lx, y_m - fy + ly)
            ]

            corners_px = np.array([meter_to_px(cx, cy) for cx, cy in corners_m], dtype=np.int32)

            # Map height to full Turbo palette based on DYNAMIC limits
            norm = np.clip((h_cm - dynamic_min_h) / h_range, 0.0, 1.0)
            color_lut = cv2.applyColorMap(np.array([[int(norm * 255)]], dtype=np.uint8), cv2.COLORMAP_TURBO)
            b, g, r = int(color_lut[0, 0, 0]), int(color_lut[0, 0, 1]), int(color_lut[0, 0, 2])

            cv2.fillPoly(canvas, [corners_px], (b, g, r))
            cv2.polylines(canvas, [corners_px], isClosed=True, color=(35, 35, 40), thickness=1)

        # Rover current location indicator
        cur_px, cur_py = meter_to_px(data_points[-1][0], data_points[-1][1])
        cv2.circle(canvas, (cur_px, cur_py), 8, (0, 0, 220), 2)
        cv2.circle(canvas, (cur_px, cur_py), 3, (0, 0, 220), -1)

        span_lbl = f"Area: {span_x:.1f}m E-W x {span_y:.1f}m N-S | Footprint: {bcfg.ROI_LENGTH_M}m x {bcfg.ROI_WIDTH_M}m"
        cv2.putText(canvas, span_lbl, (plot_x1 + 10, plot_y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (70, 70, 75), 1, cv2.LINE_AA)
    else:
        cv2.putText(canvas, "Waiting for initial movement & RTK position fix...",
                    (plot_x1 + 140, plot_y1 + plot_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 120, 130), 1, cv2.LINE_AA)

    # -------------------------------------------------------------
    # Dual-Scale Continuous Color Legend (Dynamic Values)
    # -------------------------------------------------------------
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

        # Dynamic height value
        h_val = dynamic_min_h + frac * (dynamic_max_h - dynamic_min_h)
        cv2.putText(canvas, f"{h_val:.1f}", (tx - 10, leg_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 225), 1, cv2.LINE_AA)

        # Dynamic yield value
        y_val = min_yield_kg_ha + frac * (max_yield_kg_ha - min_yield_kg_ha)
        cv2.putText(canvas, f"{y_val:.0f}", (tx - 12, leg_y + leg_h + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 205), 1, cv2.LINE_AA)

    return canvas


# ==========================================
# Telemetry Sidebar Renderer
# ==========================================
def render_dashboard_panel(dash_w: int, dash_h: int, m: dict) -> np.ndarray:
    panel = np.zeros((dash_h, dash_w, 3), dtype=np.uint8)
    panel[:] = (24, 24, 27)

    cv2.rectangle(panel, (0, 0), (dash_w, 28), (39, 39, 42), -1)
    cv2.putText(panel, "SYSTEM TELEMETRY", (10, 20), cv2.FONT_HERSHEY_DUPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    y = 44
    def draw_badge(label: str, status_text: str, bg_color: tuple, curr_y: int):
        cv2.putText(panel, label, (10, curr_y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 225), 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        b_x2 = dash_w - 10
        b_x1 = b_x2 - tw - 12
        cv2.rectangle(panel, (b_x1, curr_y), (b_x2, curr_y + 16), bg_color, -1)
        cv2.putText(panel, status_text, (b_x1 + 6, curr_y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1, cv2.LINE_AA)
        return curr_y + 22

    y = draw_badge("Rover Motion:", m['rover_status'], m['rover_color'], y)
    y = draw_badge("Camera State:", m['cam_status'], m['cam_color'], y)
    y = draw_badge("Disk Storage:", m['storage_status'], m['storage_color'], y)
    y = draw_badge("RTK GPS Fix :", m['rtk_status'], m['rtk_color'], y)

    y += 4
    cv2.line(panel, (10, y), (dash_w - 10, y), (63, 63, 70), 1)
    y += 14

    rows = [
        ("Canopy Distance:", f"{m['mean_dist_cm']:.1f} cm", (255, 255, 255)),
        ("Crop Height:", f"{m['mean_height_cm']:.1f} cm", (74, 222, 128)),
        ("Dynamic Range:", f"{m['dyn_min_h']:.1f} - {m['dyn_max_h']:.1f} cm", (250, 204, 21)),
        ("Yield / Image:", f"{m['yield_frame_g']:.1f} g", (56, 189, 248)),
        ("Instant Rate:", f"{m['yield_kg_ha']:.1f} kg/ha", (255, 255, 255)),
        ("Session Total:", f"{m['session_yield_kg']:.3f} kg", (250, 204, 21)),
        ("Distance Run:", f"{m['total_dist_m']:.1f} m", (200, 200, 200)),
        ("Rover Speed:", f"{m['speed_mps']:.2f} m/s", (200, 200, 200)),
        ("Saved Cuts:", f"{m['saved_frames']}", (74, 222, 128)),
        ("Raw Live Frames:", f"{m['frames_captured']}", (160, 160, 160)),
        ("Async Queue:", f"{m['queue_size']}", (200, 200, 200)),
        ("Loop Rate:", f"{m['fps']:.1f} FPS", (200, 200, 200))
    ]

    for label, val_str, *val_color in rows:
        c = val_color[0] if val_color else (228, 228, 231)
        cv2.putText(panel, label, (10, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (161, 161, 170), 1, cv2.LINE_AA)
        cv2.putText(panel, val_str, (dash_w - 130, y + 10), cv2.FONT_HERSHEY_DUPLEX, 0.42, c, 1, cv2.LINE_AA)
        y += 19

    return panel


from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import (QColor, QPainter, QPen, QFont, QImage, QPolygonF,
                           QLinearGradient, QKeySequence, QShortcut)
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QFrame,
    QLabel, QPushButton, QCheckBox, QHBoxLayout, QVBoxLayout, QGridLayout,
    QSplitter, QScrollArea)

STYLE = '''
QWidget { color: #edf3f5; font-family: "Segoe UI", "Inter", sans-serif; font-size: 13px; }
QMainWindow, QWidget#root { background: #0c131c; }
QFrame#card { background: #151f2c; border: 1px solid #243243; border-radius: 14px; }
QLabel { background: transparent; border: none; }
QLabel#muted { color: #8fa2b8; font-size: 12px; }
QLabel#eyebrow { color: #8fa2b8; font-size: 11px; font-weight: 600; }
QLabel#title { font-size: 26px; font-weight: 700; }
QLabel#metric { font-size: 34px; font-weight: 600; }
QPushButton { background: #202e3f; border: 1px solid #34475c; border-radius: 8px;
 padding: 10px 16px; font-weight: 600; }
QPushButton:hover { background: #2a3c50; border-color: #6b91ae; }
QPushButton:pressed { background: #344c63; }
QPushButton:disabled { color: #67788a; background: #18222e; border-color: #253242; }
QPushButton#primary { color: #0c211e; background: #68dfbc; border: 1px solid #68dfbc; }
QPushButton#primary:hover { background: #93ecd1; }
QPushButton#primary:disabled { color: #667d79; background: #243e39; border-color: #243e39; }
QPushButton#stop { color: #ffb9b9; }
QCheckBox { spacing: 9px; color: #b9cad9; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #546a82; border-radius: 4px; }
QCheckBox::indicator:checked { background: #68dfbc; border-color: #68dfbc; }
QSplitter::handle { background: #0c131c; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: #101923; width: 8px; }
QScrollBar::handle:vertical { background: #34475c; border-radius: 4px; min-height: 24px; }
QToolTip { color: #edf3f5; background: #243243; border: 1px solid #546a82; }
'''


def label(text, style=None):
    widget = QLabel(text)
    if style:
        widget.setObjectName(style)
    return widget


def card():
    widget = QFrame()
    widget.setObjectName('card')
    return widget


class MetricCard(QFrame):
    def __init__(self, title, unit, accent):
        super().__init__()
        self.setObjectName('card')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.addWidget(label(title, 'eyebrow'))
        row = QHBoxLayout()
        self.value = label('—', 'metric')
        self.value.setStyleSheet('color: '+accent)
        row.addWidget(self.value)
        row.addStretch()
        row.addWidget(label(unit, 'muted'), alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(row)


class CameraView(QWidget):
    """QImage/QPainter rendering; no OpenCV windows or dashboard drawing."""
    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.grid = False
        self.rois = []
        self.source_size = (1, 1)
        self.setMinimumSize(240, 150)

    def set_frame(self, frame):
        if frame is None:
            return
        frame = np.ascontiguousarray(frame)
        h, w = frame.shape[:2]
        # copy detaches the image from the worker's NumPy buffer.
        self.image = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor('#0a111a'))
        if self.image.isNull():
            p.setPen(QColor('#7e93aa'))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Waiting for camera frames')
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        factor = min(self.width()/self.image.width(), self.height()/self.image.height())
        w, h = self.image.width()*factor, self.image.height()*factor
        target = QRectF((self.width()-w)/2, (self.height()-h)/2, w, h)
        p.drawImage(target, self.image)
        if self.grid:
            sw, sh = self.source_size
            p.setPen(QPen(QColor(104,223,188,180), 1))
            for roi in self.rois:
                p.drawRect(QRectF(target.x()+roi['x1']/sw*w, target.y()+roi['y1']/sh*h,
                                 (roi['x2']-roi['x1'])/sw*w, (roi['y2']-roi['y1'])/sh*h))


class FieldMap(QWidget):
    def __init__(self):
        super().__init__()
        self.points = []
        self.data_key = None
        self.low, self.high, self.coeff = 0., 15., 1.
        self.length, self.footprint_width = 1., 1.
        self.setMinimumSize(400, 250)
        # Turbo colors are image-processing data only; Qt paints the map.
        lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256,1), cv2.COLORMAP_TURBO)
        self.colors = [QColor(int(r),int(g),int(b)) for b,g,r in lut[:,0]]

    def set_data(self, snapshot):
        m = snapshot['metrics']
        key = (len(snapshot['points']), m['dyn_min_h'], m['dyn_max_h'], snapshot['map_config'])
        if key == self.data_key:
            return
        self.data_key = key
        self.points = snapshot['points']
        self.low, self.high = m['dyn_min_h'], m['dyn_max_h']
        self.length, self.footprint_width, self.coeff = snapshot['map_config']
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        self.draw(painter, self.width(), self.height())

    def draw(self, p, width, height):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(QRectF(0,0,width,height), QColor('#151f2c'))
        plot = QRectF(18, 12, width-36, height-100)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#0e1722'))
        p.drawRoundedRect(plot, 8, 8)
        p.setPen(QPen(QColor('#202e3c'), 1))
        for i in range(1,10):
            x = plot.x()+plot.width()*i/10
            p.drawLine(QPointF(x,plot.top()),QPointF(x,plot.bottom()))
        for i in range(1,5):
            y = plot.y()+plot.height()*i/5
            p.drawLine(QPointF(plot.left(),y),QPointF(plot.right(),y))
        if self.points:
            xs,ys = [pt[0] for pt in self.points],[pt[1] for pt in self.points]
            margin = max(self.length,self.footprint_width)*2
            span_x,span_y = max(8.,max(xs)-min(xs)+2*margin),max(8.,max(ys)-min(ys)+2*margin)
            ratio = min((plot.width()-36)/span_x,(plot.height()-36)/span_y)
            cx,cy = (min(xs)+max(xs))/2,(min(ys)+max(ys))/2
            def pos(x,y):
                return QPointF(plot.center().x()+(x-cx)*ratio,plot.center().y()-(y-cy)*ratio)
            p.save()
            p.setClipRect(plot)
            for x,y,h,_,angle in self.points:
                fx,fy = self.length/2*math.cos(angle),self.length/2*math.sin(angle)
                lx,ly = -self.footprint_width/2*math.sin(angle),self.footprint_width/2*math.cos(angle)
                poly = QPolygonF([pos(x+fx+lx,y+fy+ly),pos(x+fx-lx,y+fy-ly),
                                 pos(x-fx-lx,y-fy-ly),pos(x-fx+lx,y-fy+ly)])
                color = self.colors[int(np.clip((h-self.low)/max(1e-4,self.high-self.low)*255,0,255))]
                p.setBrush(color)
                p.setPen(QPen(QColor('#13202c'),.7))
                p.drawPolygon(poly)
            p.setPen(QPen(QColor('#e8fff9'),2))
            p.setBrush(QColor('#68dfbc'))
            p.drawEllipse(pos(xs[-1],ys[-1]),5,5)
            p.restore()
            p.setPen(QColor('#9bb0c5'))
            p.drawText(QRectF(plot.x()+12,plot.y()+8,plot.width()-50,20),
                       f'{len(self.points):,} samples  ·  Footprint {self.length:g} × {self.footprint_width:g} m')
        else:
            p.setPen(QColor('#8fa2b8'))
            p.drawText(plot,Qt.AlignmentFlag.AlignCenter,'Your field map will appear here\nWaiting for a position fix and a valid sample')
        p.setPen(QColor('#b4c7d7'))
        p.drawText(QRectF(plot.right()-32,plot.y()+10,24,24),Qt.AlignmentFlag.AlignCenter,'↑ N')
        gx,gy,gw = 132,height-52,width-170
        gradient = QLinearGradient(gx,gy,gx+gw,gy)
        for i in range(0,256,5):
            gradient.setColorAt(i/255,self.colors[i])
        gradient.setColorAt(1,self.colors[-1])
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(gradient)
        p.drawRoundedRect(QRectF(gx,gy,gw,8),4,4)
        p.setPen(QColor('#9cb0c4'))
        p.drawText(QRectF(18,gy-20,110,20),'Height / cm')
        p.drawText(QRectF(18,gy+14,110,20),'Yield / kg/ha')
        for f in (0,.25,.5,.75,1):
            value = self.low+f*(self.high-self.low)
            p.drawText(QRectF(gx+f*gw-28,gy-22,56,20),Qt.AlignmentFlag.AlignCenter,f'{value:.1f}')
            p.drawText(QRectF(gx+f*gw-36,gy+14,72,20),Qt.AlignmentFlag.AlignCenter,f'{value*self.coeff:.0f}')

class MissionWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.stop_requested = False
        self.setWindowTitle('Forage Vision · Field Mission Control')
        self.resize(1540,960)
        self.setMinimumSize(1080,760)
        root=QWidget()
        root.setObjectName('root')
        self.setCentralWidget(root)
        main=QVBoxLayout(root)
        main.setContentsMargins(26,22,26,16)
        main.setSpacing(18)
        header=QHBoxLayout()
        brand=QVBoxLayout()
        brand.addWidget(label('FORAGE / VISION','title'))
        brand.addWidget(label('FIELD MISSION CONTROL   /   '+'STEREO + RTK','eyebrow'))
        header.addLayout(brand)
        header.addStretch()
        self.clock=label('','muted')
        header.addWidget(self.clock)
        self.stop=QPushButton('Finish session')
        self.stop.setObjectName('stop')
        self.stop.clicked.connect(self.request_stop)
        header.addWidget(self.stop)
        full=QPushButton('Fullscreen')
        full.clicked.connect(self.toggle_fullscreen)
        header.addWidget(full)
        main.addLayout(header)
        metrics=QHBoxLayout()
        metrics.setSpacing(14)
        self.metrics=[]
        for title,unit,accent in [('CROP HEIGHT','cm','#68dfbc'),('INSTANT YIELD','kg/ha','#80c8ff'),
                                  ('SESSION BIOMASS','kg','#f2cf87'),('DISTANCE TRAVELED','m','#edf3f5')]:
            item=MetricCard(title,unit,accent)
            self.metrics.append(item)
            metrics.addWidget(item,1)
        main.addLayout(metrics)
        body=QSplitter(Qt.Orientation.Horizontal)
        left=QSplitter(Qt.Orientation.Vertical)
        cameras=QSplitter(Qt.Orientation.Horizontal)
        self.rgb,self.depth=CameraView(),CameraView()
        for view,title,detail in [(self.rgb,'RGB CAMERA','4K source · aligned ROI'),(self.depth,'DEPTH CAMERA','Turbo · millimetres')]:
            container=card()
            layout=QVBoxLayout(container)
            layout.setContentsMargins(14,14,14,14)
            titlebar=QHBoxLayout()
            titlebar.addWidget(label(title,'eyebrow'))
            titlebar.addStretch()
            titlebar.addWidget(label(detail,'muted'))
            layout.addLayout(titlebar)
            layout.addWidget(view,1)
            cameras.addWidget(container)
        cameras.setSizes([550,550])
        left.addWidget(cameras)
        map_card=card()
        map_layout=QVBoxLayout(map_card)
        map_layout.setContentsMargins(14,14,14,4)
        map_header=QHBoxLayout()
        map_header.addWidget(label('FIELD COVERAGE','eyebrow'))
        map_header.addStretch()
        map_header.addWidget(label('CANOPY HEIGHT  /  DYNAMIC SCALE','muted'))
        map_layout.addLayout(map_header)
        self.field_map=FieldMap()
        map_layout.addWidget(self.field_map,1)
        left.addWidget(map_card)
        left.setSizes([350,350])
        body.addWidget(left)
        sidebar=card()
        sidebar.setMinimumWidth(286)
        side=QVBoxLayout(sidebar)
        side.setContentsMargins(18,18,18,18)
        side.addWidget(label('SYSTEM STATUS','eyebrow'))
        self.badges={}
        for key,title in [('rover_status','Rover motion'),('cam_status','Camera'),('storage_status','Storage'),('rtk_status','RTK position')]:
            row=QHBoxLayout()
            row.addWidget(label(title,'muted'))
            row.addStretch()
            badge=label('IDLE')
            self.badges[key]=badge
            row.addWidget(badge)
            side.addLayout(row)
        side.addSpacing(18)
        side.addWidget(label('SESSION TELEMETRY','eyebrow'))
        self.telemetry={}
        rows=[('mean_dist_cm','Canopy distance'),('range','Height range'),('yield_frame_g','Yield / image'),
              ('speed_mps','Rover speed'),('saved_frames','Saved cuts'),('frames_captured','Live frames'),
              ('queue_size','Write queue'),('fps','Loop rate'),('depth_range','Depth range')]
        for key,title in rows:
            row=QHBoxLayout()
            row.addWidget(label(title,'muted'))
            row.addStretch()
            value=label('—')
            self.telemetry[key]=value
            row.addWidget(value)
            side.addLayout(row)
        side.addStretch()
        self.elapsed=label('SESSION  /  00:00:00','eyebrow')
        side.addWidget(self.elapsed)
        self.mode_note=label('Live measurements','muted')
        self.mode_note.setWordWrap(True)
        side.addWidget(self.mode_note)
        body.addWidget(sidebar)
        body.setSizes([1130,330])
        body.setStretchFactor(0,1)
        body.setStretchFactor(1,0)
        body.setChildrenCollapsible(False)
        left.setChildrenCollapsible(False)
        cameras.setChildrenCollapsible(False)
        main.addWidget(body,1)
        footer=QHBoxLayout()
        self.status=label('Live acquisition · original V2 recording and processing','muted')
        self.status.setWordWrap(True)
        footer.addWidget(self.status,1)
        footer.addWidget(label('F11  Fullscreen    Q  Finish','muted'))
        main.addLayout(footer)
        for key,callback in [('F11',self.toggle_fullscreen),('Q',self.request_stop)]:
            shortcut=QShortcut(QKeySequence(key),self)
            shortcut.activated.connect(callback)
        self.started = time.monotonic()

    def toggle_fullscreen(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def request_stop(self):
        self.stop_requested = True
        self.stop.setEnabled(False)
        self.status.setText('Finishing session · saving original V2 outputs…')

    def closeEvent(self,event):
        self.request_stop()
        event.ignore()  # Original session cleanup owns termination.

    def refresh_frame(self, snapshot):
        self.clock.setText(datetime.datetime.now().strftime('%d %b %Y  ·  %H:%M:%S'))
        elapsed = int(time.monotonic()-self.started)
        self.elapsed.setText(f'SESSION  /  {elapsed//3600:02d}:{elapsed//60%60:02d}:{elapsed%60:02d}')
        self.apply_snapshot(snapshot)
        QApplication.processEvents()
        return self.stop_requested

    def apply_snapshot(self,s):
        m=s['metrics']
        for widget,value in zip(self.metrics,[f"{m['mean_height_cm']:.1f}",f"{m['yield_kg_ha']:,.0f}",
                                               f"{m['session_yield_kg']:.3f}",f"{m['total_dist_m']:.1f}"]):
            widget.value.setText(value)
        self.rgb.rois=s['rois']
        self.rgb.source_size=s['source_size']
        self.rgb.grid=False  # Original overlay already applied to the RGB display copy.
        self.rgb.set_frame(s.get('rgb'))
        self.depth.set_frame(s.get('depth'))
        self.field_map.set_data(s)
        for key,badge in self.badges.items():
            value=m[key].replace('_',' ')
            badge.setText(value)
            color='#68dfbc' if value in ('MOVING','CAPTURING','LOGGING','FIX ACTIVE') else '#f2cf87'
            if value in ('OFFLINE','NO POSITION','TIMED OUT'):
                color='#ffb9b9'
            badge.setStyleSheet(f'color: {color}; font-weight: 600;')
        values=dict(mean_dist_cm=f"{m['mean_dist_cm']:.1f} cm",range=f"{m['dyn_min_h']:.1f}–{m['dyn_max_h']:.1f} cm",
            yield_frame_g=f"{m['yield_frame_g']:.1f} g",speed_mps=f"{m['speed_mps']:.2f} m/s",
            saved_frames=f"{m['saved_frames']:,}",frames_captured=f"{m['frames_captured']:,}",
            queue_size=f"{m['queue_size']} / 300",fps=f"{m['fps']:.1f} FPS",
            depth_range=f"{s['depth_range'][0]:g}–{s['depth_range'][1]:g} mm")
        for key,value in values.items():
            self.telemetry[key].setText(value)


# =========================
# Output Folders & Files
# =========================
run_folder = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
output_folder = os.path.join(getattr(cfg, "OUTPUT_ROOT", "."), run_folder)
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

csv_all_frames = os.path.join(output_folder, f"{run_folder}_biomass_yield_all_frames.csv")
ensure_csv_header(csv_all_frames, x_steps, y_steps)

csv_selected_steps = os.path.join(output_folder, f"{run_folder}_biomass_yield_selected_steps.csv")
ensure_csv_header(csv_selected_steps, x_steps, y_steps)

csv_summary_path = os.path.join(output_folder, f"{run_folder}_session_summary_results.csv")
final_map_export_path = os.path.join(output_folder, f"{run_folder}_field_mission_map.png")

pad = int(getattr(cfg, "CROP_SUGROP_PADDING_PX", 0))
crop_suggestion = {
    "x1": max(0, roi_bbox_px["x1"] - pad), "y1": max(0, roi_bbox_px["y1"] - pad),
    "x2": min(cfg.RGB_W, roi_bbox_px["x2"] + pad), "y2": min(cfg.RGB_H, roi_bbox_px["y2"] + pad),
    "note": "Crop this from BOTH RGB and Depth to match the on-screen ROI boundary."
}
grid_mapping = {
    "run_folder": run_folder,
    "frame_size": {"width": int(cfg.RGB_W), "height": int(cfg.RGB_H)},
    "roi_bbox_pixels": roi_bbox_px, "roi_cells_pixels": roi_rects_px, "crop_suggestion_pixels": crop_suggestion
}
save_json_once(os.path.join(output_folder, "roi_grid_mapping_pixels.json"), grid_mapping)


# =========================
# DepthAI pipeline
# =========================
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

metadata = {
    "run_folder": run_folder, "created_local": datetime.datetime.now().isoformat(),
    "camera_height_cm": bcfg.CAMERA_MOUNT_HEIGHT_CM,
    "yield_coefficient": bcfg.YIELD_COEFFICIENT,
    "roi_dimensions_m": {"length": bcfg.ROI_LENGTH_M, "width": bcfg.ROI_WIDTH_M, "area_m2": bcfg.ROI_GROUND_AREA_M2},
    "save_only_accumulated_frames": bcfg.SAVE_ONLY_ACCUMULATED_FRAMES,
    "csv_files": {
        "all_frames": os.path.basename(csv_all_frames),
        "selected_steps": os.path.basename(csv_selected_steps),
        "session_summary": os.path.basename(csv_summary_path)
    }
}
save_json_once(os.path.join(output_folder, "run_metadata.json"), metadata)


# =========================
# Run
# =========================
# Native dashboard only; acquisition stays in the original V2 loop.
qt_app = None
qt_dashboard = None
if getattr(cfg, "SHOW_RGB_WINDOW", True):
    qt_app = QApplication.instance() or QApplication(sys.argv[:1])
    qt_app.setStyle('Fusion')
    qt_app.setStyleSheet(STYLE)
    qt_app.setFont(QFont('Segoe UI', 10))
    qt_dashboard = MissionWindow()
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
    saved_frames_count = 0
    last_fps_time = time.time()
    last_camera_frame_time = time.time()

    # Biomass Accumulator State
    session_total_yield_g = 0.0
    accumulated_samples_count = 0
    total_distance_traveled_m = 0.0
    last_accum_lat = None
    last_accum_lon = None
    last_accum_time = time.monotonic()
    current_speed_mps = 0.0

    # Geospatial Footprint Storage: (xm, ym, h_cm, yield_kg_ha, heading_rad)
    origin_lat = None
    origin_lon = None
    field_footprint_boxes = []
    accumulated_heights = []
    accumulated_yields_kg_ha = []

    # Dynamic color scale bounds (starts with sensible initial range, then expands)
    dyn_min_h = 0.0
    dyn_max_h = 15.0

    last_drawn_map_canvas = None

    while True:
        fix = rtk_tcp_try_get_fix(rtk_sock)
        now_mono = time.monotonic()

        if fix is not None:
            last_good_fix = fix
            last_good_fix_time = now_mono

        if not rtk_started and bool(getattr(cfg, "RTK_REQUIRE_FIX", False)):
            if last_good_fix is None:
                print("\r[WAIT] Waiting for first RTK fix... " + " " * 20, end="", flush=True)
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

        # ==========================================
        # Biomass & Height Calculations
        # ==========================================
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

        # ==========================================
        # Gating Check & Footprint Box Generation
        # ==========================================
        is_accum_step = False

        if lat_f != 0.0 and lon_f != 0.0:
            if origin_lat is None or origin_lon is None:
                origin_lat, origin_lon = lat_f, lon_f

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
                    x_curr, y_curr = latlon_to_local_meters(lat_f, lon_f, origin_lat, origin_lon)
                    heading_rad = math.atan2(y_curr - y_prev, x_curr - x_prev)

                    last_accum_lat, last_accum_lon = lat_f, lon_f
                    last_accum_time = now_mono

            if is_accum_step and mean_height_cm > 0.0:
                xm, ym = latlon_to_local_meters(lat_f, lon_f, origin_lat, origin_lon)
                field_footprint_boxes.append((xm, ym, mean_height_cm, yield_kg_ha, heading_rad))
                accumulated_heights.append(mean_height_cm)
                accumulated_yields_kg_ha.append(yield_kg_ha)
                session_total_yield_g += yield_frame_g
                accumulated_samples_count += 1

                # Update dynamic scale limits
                dyn_min_h = float(np.min(accumulated_heights))
                dyn_max_h = max(dyn_min_h + 5.0, float(np.max(accumulated_heights)))

        session_total_yield_kg = session_total_yield_g / 1000.0

        # ==========================================
        # Disk Storage: Save Curated Frames
        # ==========================================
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

        # ==========================================
        # Dual CSV File Logging
        # ==========================================
        append_to_csv(
            rtk_ts_csv, frame_id, rgb_file, depth_file, lat_str, lon_str,
            mean_dist_cm, mean_height_cm, yield_kg_ha, yield_frame_g,
            session_total_yield_kg, total_distance_traveled_m, should_save_to_disk,
            z_list_cm, csv_all_frames
        )

        if is_accum_step:
            append_to_csv(
                rtk_ts_csv, frame_id, rgb_file, depth_file, lat_str, lon_str,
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

        status = (f"[REC] Saved:{saved_frames_count:04d} (Raw:{frame_count:05d}) | "
                  f"H:{mean_height_cm:4.1f}cm | Range:[{dyn_min_h:.1f}-{dyn_max_h:.1f}] | "
                  f"Tot:{session_total_yield_kg:6.3f}kg | {rover_status_text} | fps={fps:4.1f}")
        print("\r" + status + " " * 6, end="", flush=True)

        # ==========================================
        # Native Qt dashboard presentation only
        # ==========================================
        if getattr(cfg, "SHOW_RGB_WINDOW", True):
            # Original RGB decoding and ROI overlay, with no capture/data changes.
            display_rgb = cv2.imdecode(rgb_data, cv2.IMREAD_COLOR)
            if getattr(cfg, "DRAW_ROI_GRID_OVERLAY", True):
                display_rgb = draw_roi_overlay(display_rgb, roi_rects_px=roi_rects_px, bbox_px=roi_bbox_px)

            # Original depth visualization, unchanged.
            d_min = float(cfg.DEPTH_MIN_MM)
            d_max = float(cfg.DEPTH_MAX_MM)
            valid_depth_mask = depth_frame > 0
            depth_clipped = np.clip(depth_frame.astype(np.float32), d_min, d_max)
            depth_scaled_8u = ((depth_clipped - d_min) / (d_max - d_min) * 255.0).astype(np.uint8)
            turbo_live = cv2.applyColorMap(depth_scaled_8u, cv2.COLORMAP_TURBO)
            turbo_live[~valid_depth_mask] = [0, 0, 0]

            # Preserve the original exported field-map pixels and dimensions.
            view_unified_map = render_unified_spatial_map(
                880, 360, field_footprint_boxes,
                dynamic_min_h=dyn_min_h, dynamic_max_h=dyn_max_h,
                yield_coeff=bcfg.YIELD_COEFFICIENT
            )
            last_drawn_map_canvas = view_unified_map.copy()

            dash_metrics = {
                "rover_status": rover_status_text, "rover_color": rover_badge_color,
                "cam_status": cam_status_text, "cam_color": cam_badge_color,
                "storage_status": storage_status_text, "storage_color": storage_badge_color,
                "rtk_status": rtk_status_text, "rtk_color": rtk_badge_color,
                "mean_dist_cm": mean_dist_cm, "mean_height_cm": mean_height_cm,
                "dyn_min_h": dyn_min_h, "dyn_max_h": dyn_max_h,
                "yield_kg_ha": yield_kg_ha, "yield_frame_g": yield_frame_g,
                "session_yield_kg": session_total_yield_kg, "total_dist_m": total_distance_traveled_m,
                "speed_mps": current_speed_mps, "frames_captured": frame_count + 1,
                "saved_frames": saved_frames_count, "queue_size": save_queue.qsize(), "fps": fps
            }
            stop_requested = qt_dashboard.refresh_frame(dict(
                rgb=display_rgb, depth=turbo_live, metrics=dash_metrics,
                points=field_footprint_boxes,
                map_config=(bcfg.ROI_LENGTH_M, bcfg.ROI_WIDTH_M, bcfg.YIELD_COEFFICIENT),
                rois=roi_rects_px, source_size=(cfg.RGB_W,cfg.RGB_H),
                depth_range=(d_min,d_max)))
            if stop_requested:
                print("\n✅ Stopped by user. Processing session results...")
                break

        frame_count += 1

    try:
        if rtk_sock is not None:
            rtk_sock.close()
    except Exception:
        pass

# ==========================================
# End of Session: Summary Calculations & Map Save
# ==========================================
print("\n" + "="*50)
print("📊 GENERATING SESSION SUMMARY RESULTS...")
print("="*50)

avg_height = float(np.mean(accumulated_heights)) if len(accumulated_heights) > 0 else 0.0
min_height = float(np.min(accumulated_heights)) if len(accumulated_heights) > 0 else 0.0
max_height = float(np.max(accumulated_heights)) if len(accumulated_heights) > 0 else 0.0
std_height = float(np.std(accumulated_heights)) if len(accumulated_heights) > 0 else 0.0

avg_yield_kg_ha = float(np.mean(accumulated_yields_kg_ha)) if len(accumulated_yields_kg_ha) > 0 else 0.0
total_sampled_area_m2 = accumulated_samples_count * bcfg.ROI_GROUND_AREA_M2
total_sampled_area_ha = total_sampled_area_m2 / 10000.0

summary_dict = {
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