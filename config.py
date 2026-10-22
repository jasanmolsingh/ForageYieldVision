# config.py
# All user-tunable settings live here.

# ---- RTK stream (SERIAL / USB) ----
# Windows example: "COM7"
# Linux example: "/dev/ttyUSB0" or "/dev/ttyACM0"
RTK_SERIAL_PORT = "/dev/ttyACM0"    # For Linux/Ubuntu
#RTK_SERIAL_PORT = "COM7"           # For Windows
RTK_SERIAL_BAUD = 115200
RTK_SERIAL_TIMEOUT_S = 0.05  # keep small so the camera loop stays responsive

## ---- RTK TCP settings ----
HOST = "192.168.42.1"
PORT = 9003
RTK_TIMEOUT_S = 5.0

RTK_REQUIRE_FIX = False          # start only after first fix
RTK_STOP_ON_LOSS = False         # once started, exit immediately if RTK is lost
RTK_MAX_SILENCE_S = 15.0        # if no valid RTK line for this long -> consider RTK lost

# ---- Multi-Device Hardware Routing Map ----
# Ensure all 3 devices are securely plugged into high-bandwidth USB 3.0 ports

MAIN_MXID = "14442C102181D7D000"  # Overhead OAK-D
LITE1_MXID = "194430107184157E00" # Side Canopy Camera 1 (Left)
LITE2_MXID = "194430105129147E00" # Side Canopy Camera 2 (Right)

# ---- IR projector ----
ENABLE_IR_PROJECTOR = False
IR_PROJECTOR_INTENSITY = 1000

# ---- High Resolution RGB capture settings ----
# Note: the OAK-D Pro's RGB camera supports up to 12MP (4056x3040), but that may be overkill for many applications and can cause performance issues. 1080p (1920x1080) is a common choice for a good balance of quality and speed.

# ---- Capture at 800p ----
#FPS = 5
#RGB_W = 1280
#RGB_H = 720

# ---- Capture at 1080p ----
#FPS = 5
#RGB_W = 1920
#RGB_H = 1080

# ---- Capture at 4K ----
FPS = 5
RGB_W = 3840
RGB_H = 2160


# ---- DepthAI depth threshold settings ----
DEPTH_MIN_FT = 1                              # set the near end of the depth map to this distance (in feet) # 1 default for rover camera mounting;
DEPTH_MAX_FT = 20                              # set the far end of the depth map to this distance (in feet)  # 6 default for rover camera mounting; 
DEPTH_MIN_MM = DEPTH_MIN_FT * 304.8
DEPTH_MAX_MM = DEPTH_MAX_FT * 304.8

#DEPTH_MIN_MM = 300
#DEPTH_MAX_MM = 1500


# ---- Depth colormap threshold settings ----
#DEPTH_COLOR_MIN_FT = 1                              # set the near end of the colormap to this distance (in feet)
#DEPTH_COLOR_MAX_FT = 6                              # set the far end of the colormap to this distance (in feet)      
#DEPTH_COLOR_MIN_MM = DEPTH_COLOR_MIN_FT * 304.8
#DEPTH_COLOR_MAX_MM = DEPTH_COLOR_MAX_FT * 304.8

#DEPTH_COLOR_MIN_MM = 300
#DEPTH_COLOR_MAX_MM = 1500


# Stereo presets: DEFAULT / HIGH_ACCURACY / HIGH_DENSITY (if supported) etc.
STEREO_PRESET = "DEFAULT"     # "DEFAULT" or "HIGH_ACCURACY"
LEFT_RIGHT_CHECK = True
SUBPIXEL = True

# ---- ROI grid (normalized coordinates in [0,1]) ----
# This defines the region (START_X..END_X, START_Y..END_Y) and splits into tiles (STEP_X, STEP_Y)
START_X, END_X = 0.26, 0.74
START_Y, END_Y = 0.13, 0.90
STEP_X, STEP_Y = 0.025, 0.025

# ---- Output ----
# One folder per run will be created automatically, named by timestamp.
OUTPUT_ROOT = "."  # set to a base folder like "./data" if you want all runs stored under it

SAVE_DEPTH_PNG16 = True
SAVE_DEPTH_NPY = False

# ---- UI / Debug ----
SHOW_RGB_WINDOW = True
DRAW_ROI_GRID_OVERLAY = True
DRAW_ROI_CELL_LABELS = False   # can clutter; turn on if you want text labels
OVERLAY_THICKNESS = 1
OVERLAY_ALPHA = 0.35           # 0=transparent overlay, 1=opaque overlay

# ---- Crop suggestion (saved for you) ----
CROP_SUGGESTION_PADDING_PX = 0


