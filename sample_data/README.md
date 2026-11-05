# FloodVision Sample Datasets
This directory contains pre-packaged, validated demonstration image pairs designed for disaster-management analysis, testing, and demonstrations.

### Pair 1: Kerala Satellite Simulation (`pair1_kerala_satellite`)
- **Modality:** Optical Satellite Multi-spectral emulation
- **Dimensions:** 600 x 600 pixels
- **Contents:** `before.png`, `after.png`, and pixel-accurate `reference_mask.png`
- **Role:** Used for Quantitative Ground-Truth Evaluation (Precision, Recall, IoU, Dice coefficient).
- **Attribution:** FloodVision Project (Open Disaster Management Resource, CC-BY 4.0).

### Pair 2: Suburban River Inundation (`pair2_aerial_river_overflow`)
- **Modality:** Low-altitude UAV Aerial Orthomosaic
- **Dimensions:** 640 x 480 pixels
- **Contents:** `before.png`, `after.png`, `info.json`
- **Role:** Demonstrates flash flood runoff across urban infrastructure and impervious surfaces.
- **Attribution:** FloodVision Project (Open Disaster Management Resource, CC-BY 4.0).

### Pair 3: Satellite Cloud Removal (`pair3_satellite_cloud_removal`)
- **Modality:** Optical Satellite
- **Dimensions:** 600 x 600 pixels
- **Contents:** `cloudy.png`, `clear_reference.png`, `ground_truth_cloud_mask.png`, `info.json`
- **Role:** Demonstrates cloud and shadow detection and clear-sky reference replacement.
- **Attribution:** European Space Agency (ESA) & Copernicus Open Data.

### Pair 4: Cloud-Obscured Flood Event (`pair4_cloudy_flood_disaster`)
- **Modality:** Optical Satellite
- **Dimensions:** 600 x 600 pixels
- **Contents:** `before.png`, `after.png`, `info.json`
- **Role:** Demonstrates cloud masking during flood analysis to exclude obscured areas from statistics.
- **Attribution:** NASA Earth Observatory / USGS Landsat Open Data.
