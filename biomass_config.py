# biomass_config.py
# Centralized agronomic constants, physical camera mounting dimensions,
# yield regression formulas, and field accumulation parameters.

# ==========================================
# 1. Camera Mount & Sensor Geometry
# ==========================================
#CAMERA_MOUNT_HEIGHT_CM = 124.83
#MIN_VALID_CROP_HEIGHT_CM = 0.0
#MAX_VALID_CROP_HEIGHT_CM = 120.0

CAMERA_MOUNT_HEIGHT_CM = 129.00
MIN_VALID_CROP_HEIGHT_CM = 0.0
MAX_VALID_CROP_HEIGHT_CM = 120.0



# ==========================================
# 2. Field Footprint & ROI Ground Area
# ==========================================
ROI_LENGTH_M = 0.762   # 2'6" along travel axis
ROI_WIDTH_M = 0.6858   # 2'3" across swath axis
ROI_GROUND_AREA_M2 = ROI_LENGTH_M * ROI_WIDTH_M  # ~0.5226 m^2

# ==========================================
# 3. Biomass / Yield Regression Model
# ==========================================
YIELD_COEFFICIENT = 60.61
GRAMS_PER_KG_HA_PER_M2 = 0.1

# ==========================================
# 4. Storage & Gating Mode
# ==========================================
ACCUMULATION_MODE = "HYBRID_DISTANCE"
MIN_ADVANCE_DIST_M = ROI_LENGTH_M  # 0.762 meters
MIN_SPEED_MPS = 0.05               # ~0.18 km/h
TIME_INTERVAL_S = 1.0

# --- DATASET SAVING CONTROL ---
# If True: Only saves RGB JPG and Depth PNG when the rover has advanced by MIN_ADVANCE_DIST_M
#          and speed >= MIN_SPEED_MPS. Eliminates redundant overlap and pauses!
# If False: Saves every camera frame at native loop FPS (fills storage rapidly).
SAVE_ONLY_ACCUMULATED_FRAMES = True

# ==========================================
# 5. Display & GUI Customization
# ==========================================
DASHBOARD_PANEL_ALPHA = 0.65
HUD_FONT_SCALE = 0.65
HUD_LINE_THICKNESS = 2