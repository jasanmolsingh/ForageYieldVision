[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![DepthAI 2.29.0](https://img.shields.io/badge/DepthAI-v2.29.0-FF6B35?style=flat&logo=luxonis&logoColor=white)](https://docs.luxonis.com/)
[![PySide6](https://img.shields.io/badge/GUI-PySide6-41CD52?style=flat&logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![Hardware: OAK-D + RTK](https://img.shields.io/badge/Hardware-OAK--D%20%7C%20RTK--GNSS-0A84FF?style=flat)](https://luxonis.com/)
[![Status: Active](https://img.shields.io/badge/Status-Active-success.svg?style=flat)](https://github.com/)

# 🚜 ForageYieldVision (FYV) 🌿

### *Autonomous Real-Time Canopy Height, Grazing Path Guidance & Biomass Yield Mapping with OAK-D & RTK GNSS*

Welcome to **ForageYieldVision**! 👋

Ever wondered how much forage or biomass is standing in your pasture or research plot *right now*—or how evenly cattle grazed a paddock—without doing tedious, destructive clip-and-weigh sampling?

This repository turns an **OAK-D RGB-D stereo camera** and an **RTK-GNSS receiver** mounted to a field rover into an autonomous, real-time biomass estimation and paddock navigation system. As your rover rolls down the rows, this tool estimates canopy height, calculates instantaneous and average yield in **kg/ha** and **grams per frame**, tracks total sampled area, guides you along prior transects, and saves non-overlapping datasets for downstream machine learning.

Let’s take a look under the hood! 🚀

## 🧐 What Does This System Actually Do?

Imagine driving a rover across a pasture before and after grazing. In real time, the onboard system:

1. 👁️ **Captures Synchronized 4K RGB + 1080p Stereo Depth**: Encodes 4K MJPEG video on-device to keep CPU usage low while maintaining crisp visual records.
2. 📐 **Samples a Multi-Cell Spatial Grid**: Analyzes a calibrated Region of Interest (ROI) spanning **2'6" long × 2'3" wide** ($0.762\text{ m} \times 0.6858\text{ m}$) directly over the crop canopy.
3. 📏 **Computes Canopy Height in Centimeters**: Subtracts depth distance from your calibrated camera mount height datum ($124.83\text{ cm}$), rendering a **canopy-adaptive Turbo depth view** (`0–60+ cm` auto-scaling range) so subtle leaf and stem variations pop with high contrast.
4. ⚖️ **Predicts Forage Yield & Tracks Coverage**: Converts height into instantaneous and running-average biomass yield rates, cumulative harvested/standing mass ($\text{kg}$), and total sampled ground area ($\text{m}^2$ and $\text{ha}$).
5. 🧭 **Pre- & Post-Grazing Path Guidance + Crash Recovery**: Lets you select your **Paddock ID** and **Mission Mode** via a native startup dialog, overlays a ghost track of your pre-grazing path with a live **Cross-Track Error (XTE) steering lightbar**, and allows one-click **session resumption** if a run is ever interrupted in the field.
6. 🎯 **Prevents "Phantom Double-Counting"**: Accumulates yield and logs clean dataset images **only when the rover moves forward by at least one footprint**, completely ignoring GPS drift when stopped at row ends.

## 🖥️ What Does the Live Dashboard Look Like?

When you launch the pipeline, a **Mission Setup & Recovery** dialog lets you pick your Paddock ID, choose **Pre-Grazing** or **Post-Grazing**, select a reference track to follow, or resume an interrupted session. Once launched, you get a native **PySide6 Mission Control Dashboard**:

```text
+-----------------------------------------------------------------------------------------------+
| FORAGE / VISION · Paddock_1 [POST_GRAZING]              Clock | Finish session (Q) | F11      |
+-------------------+-------------------+-------------------+-------------------+---------------+
| CROP CANOPY HT    | FORAGE YIELD RATE | ACCUMULATED MASS  | TOTAL SAMPLED AREA| TRANSECT DIST |
| INSTANT: 24.5 cm  | INSTANT: 1,485    | 12.450 kg         | 142.6 m²          | 210.4 m       |
| AVERAGE: 22.1 cm  | AVERAGE: 1,339    | 12450 g accum.    | 0.0143 ha         | 273 cuts      |
+-------------------+-------------------+-------------------+-------------------+---------------+
| LEFT: CAMERA STACK                    | CENTER: 1:1 SQUARE FIELD NAVIGATION   | RIGHT: STATUS |
| +-----------------------------------+ | +-----------------------------------+ | SYSTEM STATUS |
| | 1. RGB CAMERA                     | | | [ ◄ STEER LEFT 18 cm ] [View (M)] | | Rover: MOVING |
| | (4K Sensor · Aligned ROI Grid)    | | |                                   | | Cam: CAPTURING|
| +-----------------------------------+ | |  CarPlay-Style Swappable Map:     | | Disk: LOGGING |
| | 2. DEPTH CAMERA (CANOPY FOCUS)    | | |  - Full Field Overview            | | RTK: FIX ACTV |
| | (0–60+ cm Dynamic Turbo Colormap) | | |  - 15m Close-Up Follow View       | |               |
| +-----------------------------------+ | |  Height/Yield Dual Gradient Scale | | TELEMETRY     |
|                                       | +-----------------------------------+ | Queue / FPS   |
+---------------------------------------+---------------------------------------+---------------+
```

- **Top Metric Cards**: Displays **Instantaneous** readings stacked right above **Session Averages** for Canopy Height and Yield Rate, alongside Accumulated Biomass, Total Sampled Area, and Transect Distance.
- **Left Column (Vertical Camera Stack)**: Live 4K RGB feed with ROI grid on top, paired with a canopy-focused Turbo depth map directly below (`0–60 cm` dynamic range, automatically expanding if taller crops appear).
- **Center Column (Square Field Navigation)**: A 1:1 square geospatial map plotting oriented, true-to-scale footprint boxes ($0.762\text{ m} \times 0.6858\text{ m}$) and pre-grazing dashed ghost tracks. Press **`M`** to swap between **Full Overview** and **15m Close-Up Follow** mode while the top lightbar gives live steering corrections.
- **Right Column (Telemetry Sidebar)**: Real-time hardware status badges, write queue monitor, loop FPS, and session timer.

## 🧮 The Math: How We Convert Depth to Biomass

Let’s demystify the calculations happening behind every single frame! 💡

### 1. Ground Plane to Canopy Height

The stereo camera looks straight down from a fixed mounting height:

$$
\text{Canopy Distance } \bar{z}\ [\text{cm}] = \frac{1}{N_\text{valid}} \sum_{i=1}^{N_\text{valid}} \frac{Z_{i,\text{depthai}}\ [\text{mm}]}{10.0}
$$

$$
\text{Canopy Height } h_\text{crop}\ [\text{cm}] = \text{Mount Height } (124.83\text{ cm}) - \bar{z}
$$

*(Negative heights caused by tire ruts or soil depressions are clamped to $0.0\text{ cm}$.)*

### 2. Area & Instantaneous Yield

Our ROI covers $2'6'' \times 2'3''$ on the ground plane:

$$
A_\text{ROI} = 0.762\text{ m} \times 0.6858\text{ m} = 0.5226\text{ m}^2
$$

$$
\text{Yield Rate } [\text{kg/ha}] = h_\text{crop} \times \text{coefficient}
$$

$$
\text{Yield per Image } [g] = \text{Yield Rate } [\text{kg/ha}] \times A_\text{ROI}\ [\text{m}^2] \times 0.1
$$

### 3. Spatial Gating ($\Delta d$) & Cross-Track Guidance

To avoid saving thousands of redundant images if the rover gets stuck or pauses:

- Step distance is calculated via local flat-earth geodesic projection:

$$
\Delta d = \sqrt{\Delta X_\text{East}^2 + \Delta Y_\text{North}^2}
$$

- Yield is added to the session total and images are saved to disk **only if**:

$$
\Delta d \ge 0.762\text{ m} \quad \text{AND} \quad \text{Rover Speed } \ge 0.05\text{ m/s}
$$

- In **Post-Grazing** mode, lateral deviation from the nearest pre-grazing transect segment is computed continuously to display live steering cues (`● ON TRACK` within $\pm 12\text{ cm}$).

## 📦 What's Inside the Box?

```text
ForageYieldVision/
├── config.py                   # DepthAI, camera resolution & RTK TCP network settings
├── biomass_config.py           # Agronomic constants, ROI dimensions & logging modes
├── ForageYieldVisionGUI_V5.py  # Main PySide6 run script (Setup dialog, Navigation, Dual CSV logger)
├── convert_depth_to_turbo.py   # Standalone batch utility to colorize raw 16-bit depth PNGs
└── requirements.txt            # Python dependencies (depthai, PySide6, opencv-python, numpy)
```

## ⚡ Quickstart: Get Running in 5 Minutes!

> ⚠️ **Important Python Version Notice**:
> Please use **Python 3.10, 3.11, or 3.12**. Pre-compiled binary wheels for `depthai` are not yet available for Python 3.14+ on Windows.

### 1. Clone the Repo

```bash
git clone https://github.com/jasanmolsingh/ForageYieldVision.git
cd ForageYieldVision
```

### 2. Set Up a Virtual Environment

**On Windows (PowerShell):**

```powershell
py -3.11 -m venv FYV_venv
.\FYV_venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install PySide6
```

**On Linux / Ubuntu / Jetson:**

```bash
python3 -m venv FYV_venv
source FYV_venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install PySide6

# Add udev rules for OAK-D USB access (if not done previously)
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

## 🛠️ Configure for Your Field Setup

Open `biomass_config.py` and double-check your rig's dimensions:

```python
# 1. Height from camera lens to firm soil ground plane (cm)
CAMERA_MOUNT_HEIGHT_CM = 124.83  # Calibrate by running on flat ground

# 2. Yield equation coefficient (kg/ha per cm height)
YIELD_COEFFICIENT = 60.61        # Refer to publication or use your own calibration

# 3. Physical ROI ground dimensions (Length along travel, Width across swath)
ROI_LENGTH_M = 0.762             # 2'6"
ROI_WIDTH_M = 0.6858             # 2'3"

# 4. Storage mode: Set to True to save ONLY clean, non-overlapping cuts
SAVE_ONLY_ACCUMULATED_FRAMES = True
```

Open `config.py` to point to your RTK GPS source:

```python
HOST = "192.168.42.1"  # IP of your RTK TCP broadcaster
PORT = 9003            # Port streaming NMEA/ASCII coordinates
```

## 🚀 Let's Run It!

Make sure your OAK-D is plugged into a **USB 3.0 port** (blue port) and your RTK stream is live.

```bash
python ForageYieldVisionGUI_V5.py
```

### Field Controls & Hotkeys:
1. **Startup Dialog**: Enter/select your **Paddock ID**, pick **PRE-GRAZING** or **POST-GRAZING**, choose a previous pre-grazing track to follow (optional), or resume an interrupted run.
2. **`M` Key (or Map Button)**: Toggle between **Full Field Overview** and **15m Close-Up Follow** mode.
3. **`F11` Key**: Toggle Fullscreen mode on your field tablet/laptop.
4. **`Q` Key (or "Finish session" button)**: Safely flush async files to disk, generate summary statistics, and export the final field map!

## 📂 Session Outputs: What Gets Saved?

Every mission automatically organizes data under `./<Paddock_ID>/<MISSION_MODE>_<YYYY-MM-DD_HHMMSS>/`:

1. 🖼️ **`rgb_full/`**: High-resolution 4K RGB images (`rgb_<frame_id>.jpg`).
2. 🗺️ **`depth_full_aligned/png16/`**: 16-bit raw millimeter depth maps (`depth_<frame_id>.png`).
3. 📊 **`<Paddock>_<MODE>_all_frames.csv`**: Unfiltered, frame-by-frame raw data log.
4. 🎯 **`<Paddock>_<MODE>_selected_steps.csv`**: Curated spatial steps (matches your saved images 1-to-1 and powers Post-Grazing path guidance & session recovery).
5. 📈 **`<Paddock>_<MODE>_summary_results.csv`**: Executive summary of your field run:

   ```csv
   Metric Parameter,Value,Units
   Paddock ID,Paddock_1,text
   Mission Mode,PRE_GRAZING,text
   Total Measured Biomass Yield,14.2850,kg
   Average Crop Height,33.40,cm
   Minimum Crop Height,11.20,cm
   Maximum Crop Height,52.80,cm
   Standard Deviation Crop Height,6.80,cm
   Mean Yield Rate,2024.37,kg/ha
   Total Distance Traveled,94.50,meters
   Total Ground Area Sampled,64.80,m^2
   Total Ground Area Sampled (Hectares),0.00648,ha
   Total Clean Spatial Cuts,124,patches
   ```

6. 🗺️ **`<Paddock>_<MODE>_field_map.png`**: High-resolution export of your spatial field map with the dual-scale height/yield legend!

## 🎨 Post-Processing Bonus: Convert Depth to Turbo Color

Want to turn all those 16-bit grayscale depth PNGs into colorized publication-ready figures?

Run the standalone converter:

```bash
python convert_depth_to_turbo.py
```

*(Just update `INPUT_DIR` and `OUTPUT_DIR` in the script to match your session folder).*

## 🤝 Contributing & Feedback

Got ideas for new biomass regression models, multi-camera fusion, or IMU motion compensation?
Feel free to open an **Issue** or submit a **Pull Request**!

Happy field robotics and precision farming! 🌾🤖

---

# 👨‍💻 Author

Jasanmol Singh  
Ph.D. Candidate | Clemson University  

Email: jasanms@clemson.edu  
Website: [https://sites.google.com/view/jasanmolsingh/about](https://sites.google.com/view/jasanmolsingh/about)  

---

# 🙏 Acknowledgements

The research work and data collection for this project was conducted in the KAMS Lab (Dept. of Agricultural Sciences, Clemson University).

KAMS Lab ([https://bulent931.wixsite.com/bulent/kams-lab](https://bulent931.wixsite.com/bulent/kams-lab))

---

# ⭐ If This Helped You…

Give the repo a star ⭐. It helps other researchers discover it!

If you use or build upon this repo in your research, please don't forget to cite it!

