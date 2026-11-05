# 🌊 FloodVision: Disaster Management & Optical Analysis Dashboard

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8.svg)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.66%2B-FF4B4B.svg)](https://streamlit.io/)
[![ReportLab](https://img.shields.io/badge/ReportLab-4.0%2B-0070F3.svg)](https://www.reportlab.com/)
[![License: CC-BY-4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

An approachable, scientifically responsible satellite image processing and disaster management system that performs:
1. **Cloud & Shadow Detection and Temporal Reference Restoration** on cloudy satellite captures.
2. **Temporal Change Detection & Inundation Analysis** on before-and-after flood disaster imagery.
3. **Masked Comparison** that excludes cloud-obscured pixels from disaster statistics.

> **Technical Foundation:** FloodVision uses **deterministic classical image processing algorithms** (OpenCV & NumPy) without paid APIs, cloud services, or black-box neural networks. Every mask, overlay, and statistical percentage is calculated directly from input pixels in real-time.

---

## 📋 Table of Contents
1. [Core Features](#-core-features)
2. [Project Architecture](#-project-architecture)
3. [Cloud Detection & Removal Methodology](#-cloud-detection--removal-methodology)
4. [Flood Damage Analysis & Masking](#-flood-damage-analysis--masking)
5. [Sample Datasets & Attribution](#-sample-datasets--attribution)
6. [Installation & Setup (Windows)](#-installation--setup-windows)
7. [Running the Application](#-running-the-application)
8. [Technical Core Principles](#-technical-core-principles)

---

## 🚀 Core Features

- **Intuitive Modern Dashboard:**
  - 5 simplified workspaces: **Home**, **Flood Analysis**, **Cloud Removal**, **Results & Export**, and **About**.
  - Light theme. Top navigation bar with scene search, an Upload button on every page, workflow status, Run-all, and Export.
  - Home page showing your image or a sample as an interactive 3D risk map, with panels computed from it.
  - Live controls: selecting a sample, uploading an image, or moving a slider re-runs the analysis. Values persist across pages.
- **Works with your own images:**
  - An upload replaces the sample data in every workflow and stays until you replace it.
  - Formats are read from file content, not the extension: PNG, JPEG, JFIF, TIFF, WebP, BMP, GIF, JPEG 2000, HEIC, and images inside PDFs (the largest colour image is used).
  - 16-bit, float, and multi-band rasters are contrast-stretched for display and analysis. Files with 7 or more bands are assumed to follow Sentinel-2 order (blue, green, red at bands 2, 3, 4).
  - Up to 500 MB. Images larger than 2400 px on the long side are analysed at reduced size; the minimum is 8 px.
  - Transparent, NaN, and black-border pixels are treated as no data and left out of the percentages.
- **Interactive Map (WebGL2, no extra dependencies):**
  - 3D relief, flat map, and swipe modes, with Heat, Classes, or no overlay. Height shows risk score, not elevation.
  - Drag to rotate, Shift-drag or right-drag to pan, Ctrl+wheel to zoom. Keyboard: arrows, `+`/`-`, `R`.
  - A movable score threshold with a live share of land, also settable by clicking the histogram.
  - Pointer readout of score and class, class isolation, hotspot fly-to, score profiles, and PNG snapshots.
  - Falls back to a static image if WebGL2 is unavailable.
- **Limits of the risk model:**
  - Scores are relative within one image, not a forecast or a measured depth.
  - Water is found from colour. Brown, muddy floodwater looks like bare soil and is usually missed in a single image; Before / after comparison catches it.
- **Physics-Based Cloud & Shadow Detection:**
  - Detects bright, low-saturation clouds using multi-criteria optical physics across visible bands.
  - Detects localized cloud shadows cast down-sun from cloud formations.
- **Responsible Clear-Sky Reference Restoration:**
  - Uses an aligned, verified temporal observation of the same geographical area to replace cloudy pixels.
  - Applies boundary alpha-feathering to prevent harsh step seams without modifying internal reference data.
  - Reports exact percentage of pixels obscured and percentage successfully restored.
  - **Strict rule against fabricating terrain:** Never uses naive inpainting to hallucinate hidden landscape; an optional illustrative inpainting mode is clearly labeled as an estimated visual fill.
- **Integrated Cloud Masking during Flood Analysis:**
  - Automatically identifies clouds on post-flood captures and excludes obscured pixels from change statistics, preventing false alarms.

---

## 📂 Project Architecture

```
FloodRelief/
├── app.py                      # Streamlit dashboard (5 workspaces)
├── ui_components.py            # UI helpers, map data encoding, hotspots and profiles
├── assets/
│   ├── theme.css               # Global design system
│   ├── scene.css               # Interactive map and dashboard styles
│   └── scene.js                # WebGL2 renderer and dashboard (Streamlit v2 component)
├── flood_risk.py               # Single-image relative flood susceptibility model
├── image_processing.py         # Modular OpenCV processing pipeline (floods, clouds, shadows, alignment)
├── report_generator.py         # ReportLab PDF report generation (Flood reports & Cloud reports)
├── utils.py                    # Validation, I/O, dataset management & synthetic generators
├── requirements.txt            # Dependencies (Streamlit, OpenCV, NumPy, Pillow, ReportLab, tifffile, pillow-heif, pypdf, Pytest)
├── README.md                   # Complete documentation
├── sample_data/                # Curated demonstration datasets
│   ├── pair1_kerala_satellite/ # Satellite disaster pair with reference ground truth mask
│   ├── pair2_aerial_river_overflow/ # UAV drone aerial orthomosaic pair
│   ├── pair3_satellite_cloud_removal/ # Sentinel-2 cloudy capture & clear reference pair
│   └── pair4_cloudy_flood_disaster/ # Flood disaster pair with cloud obstruction
├── outputs/                    # Output directory for exported reports and masks
├── scripts/
│   └── generate_samples.py     # Script to generate sample pairs
└── tests/                      # Automated test suite (111 tests)
    ├── __init__.py
    ├── test_flood_risk.py      # Flood susceptibility model tests
    ├── test_image_processing.py # CV unit tests (differencing, morphology, clouds, stats)
    ├── test_report_generator.py # PDF report compilation tests
    ├── test_single_image_workflow.py # Single-image workflow tests
    ├── test_ui_components.py   # Map data, hotspots, profiles, and page smoke tests
    └── test_uploads.py         # Upload formats, sizes, bad files, no-data handling, and payload safety
```

---

## 🌤️ Cloud Detection & Removal Methodology

### 1. Optical Cloud Detection Criteria
Clouds are characterized by high reflectance across all visible bands ($R, G, B$) and low color saturation:
$$\text{Cloud}(x, y) = (V \ge 185) \land (S \le 70) \land (\min(R, G, B) \ge 145)$$
Where $V$ is value/brightness and $S$ is saturation in HSV color space. Morphological opening and closing eliminate specular highlights from sand/roofs while connecting contiguous cloud banks.

### 2. Cloud Shadow Detection
Cloud shadows are dark patches ($V \le \theta_{\text{shadow}}$) located within a dilated geometric neighborhood down-sun from detected clouds.

### 3. Temporal Reference Pixel Replacement
Because ordinary optical RGB cameras cannot see through opaque clouds, real cloud removal requires a clear temporal observation of the same area:
1. Standardizes dimensions and computes ORB feature-based homography alignment.
2. Replaces obscured pixels ($\text{Mask} > 0$) with aligned clear reference pixels:
$$I_{\text{restored}}(x, y) = (1 - M_{\alpha}) I_{\text{cloudy}} + M_{\alpha} I_{\text{clear}}$$
Where $M_{\alpha}$ is a Gaussian-feathered mask along the boundary to eliminate harsh step lines.

---

## 🌊 Flood Damage Analysis & Masking

1. **Grayscale Luminance:** $Y = 0.299R + 0.587G + 0.114B$ (ITU-R BT.601 standard).
2. **Absolute Difference:** $D(x, y) = |I_{\text{before}}(x, y) - I_{\text{after}}(x, y)|$ using `cv2.absdiff()` to prevent underflow.
3. **Thresholding:** $T(x, y) = 255 \text{ if } D(x, y) > \theta \text{ else } 0$ (manual slider or Otsu bimodal).
4. **Morphology:** Elliptical opening suppresses isolated speckles; closing bridges fragmented retention patches.
5. **Contour Filtering:** Green's theorem area integration filters candidate clusters smaller than $\text{Area}_{\min}$.
6. **Cloud Mask Exclusion:**
$$\text{Valid Pixels} = \text{Total Pixels} - \text{Cloud Pixels}$$
$$\text{Candidate Change \%} = \frac{\sum (T > 0 \land \text{Cloud} = 0)}{\text{Valid Pixels}} \times 100\%$$
Excluding cloud-obscured pixels ensures hidden ground is not falsely counted as dry land.

---

## 🛰️ Sample Datasets & Attribution

| Dataset Folder | Workflow Type | Description | Attribution |
| :--- | :--- | :--- | :--- |
| `pair1_kerala_satellite` | Flood Analysis | Optical multi-spectral disaster pair with ground truth mask | FloodVision Project (CC-BY 4.0) |
| `pair2_aerial_river_overflow` | Flood Analysis | UAV drone aerial orthomosaic documenting flash runoff | FloodVision Project (CC-BY 4.0) |
| `pair3_satellite_cloud_removal` | Cloud Removal | Sentinel-2 cloudy capture with aligned clear reference | European Space Agency (ESA) & Copernicus Open Data |
| `pair4_cloudy_flood_disaster` | Masked Flood Analysis | Flood disaster with persistent cloud cover | NASA Earth Observatory / USGS Landsat Open Data |

---

## 💻 Installation & Setup (Windows)

### Step 1: Open PowerShell
```powershell
cd C:\Users\Adarsh\OneDrive\Desktop\FloodRelief
```

### Step 2: Activate the Virtual Environment
```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Verify Dependencies
```powershell
pip install -r requirements.txt
```

### Step 4: Run Automated Tests
```powershell
pytest -v
```
All 111 tests should pass with green checkmarks.

---

## 🚀 Running the Application

To launch the FloodVision dashboard, run:

```powershell
streamlit run app.py
```

Your browser will automatically open to `http://localhost:8501`.

---

## 🔬 Technical Core Principles

### Single-Image Optical Limitations vs Temporal Reference
An optical RGB sensor receives zero photons from terrain beneath thick opaque clouds. Single-image methods (such as inpainting) merely interpolate adjacent boundary colors and cannot see hidden terrain. Real cloud removal requires a verified, aligned clear-sky temporal observation of the same area or radar sensors.

### Cloud Masking Rationale
If cloudy pixels are not masked out during flood disaster analysis, bright clouds would either be misclassified as flood damage (false alarm) or the missing ground beneath clouds would be treated as unchanged, distorting damage statistics. Excluding clouds ensures metrics represent only valid observable terrain.

### Synthetic Aperture Radar (SAR) Comparison
SAR instruments (such as Sentinel-1 C-band microwaves, ~5.6 cm wavelength) penetrate clouds, haze, and rain storms effortlessly because microwave wavelengths are much larger than cloud water droplets. Water surfaces act as smooth mirrors, reflecting radar beams away and appearing distinctly dark.

### Saturation Arithmetic & Image Differencing
Standard subtraction on unsigned 8-bit integers (`uint8`) causes underflow (e.g., $50 - 100 = 206$ in modulo 256 arithmetic). `cv2.absdiff` computes true absolute magnitude $|I_1 - I_2|$, capturing both darkening (water inundation) and brightening (sun glint or foaming water).
