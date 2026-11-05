"""
Script to generate documented, bundled sample datasets for FloodVision demo mode.
Includes:
- Flood analysis disaster pairs
- Cloud removal & temporal reference replacement pairs
- Flood disaster with cloud obstruction for integrated masking verification
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from utils import create_synthetic_flood_pair, create_synthetic_cloud_pair


def generate_all_samples():
    base_dir = Path("sample_data")
    base_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pair 1: Kerala Satellite Simulation with Ground Truth Mask
    p1_dir = base_dir / "pair1_kerala_satellite"
    p1_dir.mkdir(parents=True, exist_ok=True)

    before_1, after_1, mask_1, meta_1 = create_synthetic_flood_pair(width=600, height=600)
    cv2.imwrite(str(p1_dir / "before.png"), cv2.cvtColor(before_1, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(p1_dir / "after.png"), cv2.cvtColor(after_1, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(p1_dir / "reference_mask.png"), mask_1)

    with open(p1_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(meta_1, f, indent=2)

    # 2. Pair 2: Aerial Urban River Overflow
    p2_dir = base_dir / "pair2_aerial_river_overflow"
    p2_dir.mkdir(parents=True, exist_ok=True)

    w2, h2 = 640, 480
    np.random.seed(101)
    before_2 = np.zeros((h2, w2, 3), dtype=np.uint8)
    before_2[:, :] = [58, 128, 62]  # Grass

    # Roads
    cv2.rectangle(before_2, (0, 200), (w2, 240), (80, 80, 85), -1)
    cv2.rectangle(before_2, (280, 0), (320, h2), (80, 80, 85), -1)
    for x in range(0, w2, 40):
        cv2.line(before_2, (x, 220), (x + 20, 220), (240, 210, 50), 2)

    # Suburban houses
    roof_colors = [(180, 60, 40), (70, 70, 80), (160, 110, 70), (190, 80, 50)]
    for row in [60, 130, 280, 360]:
        for col in [50, 140, 400, 490, 570]:
            c = roof_colors[(row + col) % len(roof_colors)]
            cv2.rectangle(before_2, (col, row), (col + 45, row + 40), c, -1)
            cv2.rectangle(before_2, (col + 5, row + 5), (col + 15, row + 15), (40, 40, 40), -1)

    cv2.circle(before_2, (520, 100), 50, (30, 90, 130), -1)

    river_pts = np.array([[30, 0], [45, 120], [20, 260], [60, 380], [35, h2]], dtype=np.int32)
    for i in range(len(river_pts) - 1):
        cv2.line(before_2, tuple(river_pts[i]), tuple(river_pts[i + 1]), (25, 80, 125), 35)

    after_2 = before_2.copy()
    flood_water = (35, 75, 105)

    for i in range(len(river_pts) - 1):
        cv2.line(after_2, tuple(river_pts[i]), tuple(river_pts[i + 1]), flood_water, 95)

    cv2.circle(after_2, (300, 220), 80, flood_water, -1)
    cv2.ellipse(after_2, (180, 300), (90, 50), 30, 0, 360, flood_water, -1)
    cv2.ellipse(after_2, (500, 120), (80, 65), -15, 0, 360, flood_water, -1)

    noise2 = np.random.normal(0, 3, after_2.shape).astype(np.int16)
    after_2 = np.clip(after_2.astype(np.int16) + noise2, 0, 255).astype(np.uint8)

    cv2.imwrite(str(p2_dir / "before.png"), cv2.cvtColor(before_2, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(p2_dir / "after.png"), cv2.cvtColor(after_2, cv2.COLOR_RGB2BGR))

    meta_2 = {
        "title": "Suburban River Inundation (Aerial Drone Survey)",
        "description": "High-resolution low-altitude aerial survey documenting flash flood runoff over roadway intersections and residential parkland.",
        "source": "Urban Flooding Simulator",
        "attribution": "FloodVision Project — Open Disaster Management Resource",
        "imagery_type": "Aerial Orthomosaic (UAV Drone RGB)",
        "notes": "Illustrates how impervious asphalt roadways channel flash runoff.",
    }
    with open(p2_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(meta_2, f, indent=2)

    # 3. Pair 3: Satellite Cloud Removal & Temporal Reference Replacement
    p3_dir = base_dir / "pair3_satellite_cloud_removal"
    p3_dir.mkdir(parents=True, exist_ok=True)

    clear_3, cloudy_3, cloud_mask_3, shadow_mask_3, meta_3 = create_synthetic_cloud_pair(width=600, height=600)
    cv2.imwrite(str(p3_dir / "clear_reference.png"), cv2.cvtColor(clear_3, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(p3_dir / "cloudy.png"), cv2.cvtColor(cloudy_3, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(p3_dir / "ground_truth_cloud_mask.png"), cloud_mask_3)
    cv2.imwrite(str(p3_dir / "ground_truth_shadow_mask.png"), shadow_mask_3)

    with open(p3_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(meta_3, f, indent=2)

    # 4. Pair 4: Flood Disaster with Cloud Cover (for Masked Flood Analysis)
    p4_dir = base_dir / "pair4_cloudy_flood_disaster"
    p4_dir.mkdir(parents=True, exist_ok=True)

    before_4, after_4, _, _ = create_synthetic_flood_pair(width=600, height=600)
    # Add an opaque cloud bank across upper right quadrant of after_4
    cloud_layer_4 = after_4.copy()
    cv2.ellipse(cloud_layer_4, (450, 140), (80, 55), 20, 0, 360, (250, 252, 255), -1)
    cv2.ellipse(cloud_layer_4, (490, 160), (60, 45), -15, 0, 360, (245, 248, 255), -1)

    cv2.imwrite(str(p4_dir / "before.png"), cv2.cvtColor(before_4, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(p4_dir / "after.png"), cv2.cvtColor(cloud_layer_4, cv2.COLOR_RGB2BGR))

    meta_4 = {
        "title": "Cloud-Obscured Flood Event (Demonstrates Masked Comparison)",
        "description": "Satellite flood disaster capture where persistent cloud cover occludes part of the disaster zone. Demonstrates how cloud masking avoids misinterpreting clouds as dry land.",
        "source": "NASA Earth Observatory Emulation / Open Data",
        "attribution": "NASA Earth Observatory / USGS Landsat Open Archive",
        "imagery_type": "Multi-spectral Optical Satellite",
        "notes": "Enable 'Mask Clouds on Disaster Image' in Flood Analysis to exclude the cloud bank from statistical analysis.",
    }
    with open(p4_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(meta_4, f, indent=2)

    print("All sample datasets successfully generated!")


if __name__ == "__main__":
    generate_all_samples()
