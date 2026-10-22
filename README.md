[![Python 3.10 | 3.11 | 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![DepthAI 2.29.0](https://img.shields.io/badge/DepthAI-v2.29.0-FF6B35?style=flat&logo=luxonis&logoColor=white)](https://docs.luxonis.com/)
[![Hardware: OAK-D + RTK](https://img.shields.io/badge/Hardware-OAK--D%20%7C%20RTK--GNSS-0A84FF?style=flat)](https://luxonis.com/)
[![Status: Active](https://img.shields.io/badge/Status-Active-success.svg?style=flat)](https://github.com/)

# 🚜 ForageYieldVision (FYV) 🌿

### *Autonomous Real-Time Canopy Height & Biomass Yield Mapping with OAK-D & RTK GNSS*

Welcome to **ForageYieldVision**! 👋

Ever wondered how much forage or biomass is standing in your pasture or research plot *right now*, without doing tedious, destructive clip-and-weigh sampling?

This repository turns an **OAK-D RGB-D stereo camera** and an **RTK-GNSS receiver** mounted to a field rover into an autonomous, real-time biomass estimation system. As your rover rolls down the rows, this tool estimates canopy height, calculates yield in **kg/ha** and **grams per frame**, plots live field maps, and saves non-overlapping datasets for downstream machine learning.

Let’s take a look under the hood! 🚀

## 🧐 What Does This System Actually Do?

Imagine driving a rover down a field. In real time, the onboard system:

1. 👁️ **Captures Synchronized 4K RGB + 1080p Stereo Depth**: Encodes 4K MJPEG video on-device to keep CPU usage low.

2. 📐 **Samples a 570-Cell Spatial Grid**: Analyzes a calibrated Region of Interest (ROI) spanning **2'6" long × 2'3" wide** directly over the crop canopy.

3. 📏 **Computes Canopy Height in Centimeters**: Subtracts depth distance from your calibrated camera mount height datum ($124.83\text{ cm}$).

4. ⚖️ **Predicts Forage Yield Rate**: Converts height directly into biomass yield using an empirical regression equation:
   
5. 🗺️ **Draws Live Geospatial Field Maps**: Plots every footprint as an oriented rectangular box with an auto-ranging **Turbo** color scale.

6. 🎯 **Prevents "Phantom Double-Counting"**: Accumulates yield and logs clean dataset images **only when the rover moves forward by at least one footprint, completely ignoring GPS drift when stopped at row ends.


## 🖥️ What Does the Live Dashboard Look Like?

When you run the pipeline in the field, you get a unified **1280×720 Mission Control Dashboard**:

```
+------------------------------------+------------------------------------+
|                                    |                                    |
|      1. 4K RGB CAMERA VIEW         |       2. TURBO DEPTH MAP           |
|      (Live feed + 570 ROI cells)   |    (Live fixed-range 300-3000mm)   |
|            [640 x 360]             |            [640 x 360]             |
|                                    |                                    |
+------------------------------------+--------------------+---------------+
|                                                         |               |
|            3. REAL-SCALE GEOSPATIAL FIELD MAP           |   4. SYSTEM   |
|        (Auto-scaling top-down field plot canvas)        |   TELEMETRY   |
|                                                         |    SIDEBAR    |
|   Scale: [Height (cm): min --------- mid --------- max] |   [400 x 360] |
|   Scale: [Yield(kg/ha): min -------- mid --------- max] |               |
|                      [880 x 360]                        |               |
+---------------------------------------------------------+---------------+

```

* **Pane 1**: Crisp RGB feed showing exactly where your ROI grid sits on the canopy.

* **Pane 2**: High-contrast Turbo depth map (blacking out unmeasured pixels).

* **Pane 3**: Top-down field trajectory showing **true-to-scale physical boxes** ($0.762\text{ m} \times 0.6858\text{ m}$) colored dynamically by crop height.

* **Pane 4**: Telemetry badges:

  * 🟢 **Rover Motion**: `MOVING` (Green) or `STOPPED` (Yellow)

  * 🟢 **Camera Status**: `CAPTURING` or `TIMED OUT`

  * 🟢 **RTK Fix**: `FIX ACTIVE`, `STALE FIX`, or `OFFLINE`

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


*(Negative heights caused by tire ruts or soil depressions are clamped to* $0.0\text{ cm}$*.)*

### 2. Area & Instantaneous Yield

Our ROI covers $2'6'' \times 2'3''$ on the ground plane:

$$
A_\text{ROI} = 0.762\text{ m} \times 0.6858\text{ m} = 0.5226\text{ m}^2
$$

$$
\text{Yield Rate } [\text{kg/ha}] = h_\text{crop} \times coefficient
$$

$$
\text{Yield per Image } [g] = \text{Yield Rate } [\text{kg/ha}] \times A_\text{ROI}\ [\text{m}^2] \times 0.1
$$

### 3. Spatial Gating ($\Delta d$)

To avoid saving thousands of redundant images if the rover gets stuck or pauses:

* Step distance is calculated via local flat-earth geodesic projection:

 $$ \Delta d = \sqrt{\Delta X_\text{East}^2 + \Delta X_\text{North}^2} $$

* Yield is added to the session total and images are saved to disk **only if**:
  
 $$ \Delta d \ge 0.762\text{ m} \quad \text{AND} \quad \text{Rover Speed } \ge 0.05\text{ m/s} $$

## 📦 What's Inside the Box?

```
ForageYieldVision/
├── config.py                 # DepthAI, camera resolution & RTK TCP network settings
├── biomass_config.py         # Agronomic constants, ROI dimensions & logging modes
├── StereoYieldEstimationGUI_V2.py                   # Main run script (Dashboard, ROI math, Dual CSV logger)
├── convert_depth_to_turbo.py # Standalone batch utility to colorize raw 16-bit depth PNGs
└── requirements.txt          # Python dependencies

```

## ⚡ Quickstart: Get Running in 5 Minutes!

> ⚠️ **Important Python Version Notice**:
> Please use **Python 3.10, 3.11, or 3.12**. Pre-compiled binary wheels for `depthai` are not yet available for Python 3.14+ on Windows.

### 1. Clone the Repo

```
git clone https://github.com/jasanmolsingh/ForageYieldVision.git
cd ForageYieldVision

```

### 2. Set Up a Virtual Environment

**On Windows (PowerShell):**

```
py -3.11 -m venv SYP_venv
.\SYP_venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

```

**On Linux / Ubuntu / Jetson:**

```
python3 -m venv SYP_venv
source SYP_venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Add udev rules for OAK-D USB access (if not done previously)
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger

```

## 🛠️ Configure for Your Field Setup

Open `biomass_config.py` and double-check your rig's dimensions:

```
# 1. Height from camera lens to firm soil ground plane (cm)
CAMERA_MOUNT_HEIGHT_CM = 124.83 # or whatever is your mounting height (calibrate by running the script on flat ground)

# 2. Yield equation coefficient (kg/ha per cm height)
YIELD_COEFFICIENT = coefficient (refer to the author's publication, or come up with your own equation)

# 3. Physical ROI ground dimensions (Length along travel, Width across swath)
ROI_LENGTH_M = 0.762   # 2'6"
ROI_WIDTH_M = 0.6858   # 2'3"

# 4. Storage mode: Set to True to save ONLY clean, non-overlapping cuts
SAVE_ONLY_ACCUMULATED_FRAMES = True

```

Open `config.py` to point to your RTK GPS source:

```
HOST = "192.168.42.1"  # IP of your RTK TCP broadcaster
PORT = 9003            # Port streaming NMEA/ASCII coordinates

```

## 🚀 Let's Run It!

Make sure your OAK-D is plugged into a **USB 3.0 port** (blue port) and your RTK stream is live.

```
python StereoYieldEstimationGUI_V2.py

```

### What You'll See in the Terminal:

```
[REC] Saved:0042 (Raw:00520) | H: 34.2cm | Range:[12.0-48.5] | Tot: 4.821kg | MOVING | fps= 5.1

```

* **Saved**: Curated, non-overlapping frames written to disk.

* **Raw**: Total frames processed by the camera.

* **H**: Instantaneous canopy height.

* **Range**: Current auto-scaled minimum and maximum height limits.

* **Tot**: Cumulative biomass harvested/measured in this run.

Press **`q`** on the GUI window when your transect is complete!

## 📂 Session Outputs: What Gets Saved?

Every session creates a timestamped folder (`YYYY-MM-DD_HHMMSS/`) containing:

1. 🖼️ **`rgb_full/`**: High-resolution 4K RGB images (`rgb_<frame_id>.jpg`).

2. 🗺️ **`depth_full_aligned/png16/`**: 16-bit raw millimeter depth maps (`depth_<frame_id>.png`).

3. 📊 **`*_biomass_yield_all_frames.csv`**: Unfiltered, frame-by-frame raw data log.

4. 🎯 **`*_biomass_yield_selected_steps.csv`**: Curated spatial steps (matches your saved images 1-to-1).

5. 📈 **`*_session_summary_results.csv`**: Executive summary of your field run:

   ```
   Metric Parameter,Value,Units
   Total Measured Biomass Yield,14.2850,kg
   Average Crop Height,33.40,cm
   Minimum Crop Height,11.20,cm
   Maximum Crop Height,52.80,cm
   Standard Deviation Crop Height,6.80,cm
   Mean Yield Rate,2024.37,kg/ha
   Total Distance Traveled,94.50,meters
   Total Ground Area Sampled,64.80,m^2
   Total Clean Spatial Cuts,124,patches
   
   ```

6. 🗺️ **`*_field_mission_map.png`**: High-resolution export of your spatial field map with the dual-scale legend!

## 🎨 Post-Processing Bonus: Convert Depth to Turbo Color

Want to turn all those 16-bit grayscale depth PNGs into colorized publication-ready figures?

Run the standalone converter:

```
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

