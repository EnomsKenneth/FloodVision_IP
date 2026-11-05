"""
Unit Tests for FloodVision Single-Image Flood Risk Assessment Module
====================================================================
Tests water body detection, hydrological proximity decay, surface susceptibility,
composite RFSI calculations, and risk categorization.
"""

import numpy as np
import pytest

from flood_risk import (
    detect_water_bodies,
    compute_water_proximity,
    compute_surface_susceptibility,
    assess_flood_susceptibility,
    fetch_geospatial_context,
)


def test_detect_water_bodies_dark_river():
    # Create synthetic test canvas with bright land and dark blue-green river
    img = np.full((100, 100, 3), [160, 140, 110], dtype=np.uint8)  # dry land
    img[40:60, :] = [20, 45, 60]  # dark river band across canvas

    water_mask = detect_water_bodies(img)

    assert water_mask.shape == (100, 100)
    assert water_mask.dtype == np.uint8
    # River area should be detected as water
    assert np.all(water_mask[45:55, 10:90] == 255)
    # Dry land outside river should be 0
    assert np.all(water_mask[10:30, 10:90] == 0)


def test_compute_water_proximity_decay():
    # River in center row
    water_mask = np.zeros((100, 100), dtype=np.uint8)
    water_mask[50, :] = 255

    prox = compute_water_proximity(water_mask, decay_scale_px=20.0)

    assert prox.shape == (100, 100)
    # Proximity right adjacent to river should be very high (~1.0)
    assert prox[51, 50] > 0.90
    # Proximity far from river should decay towards 0
    assert prox[10, 50] < 0.20
    assert prox[0, 50] < prox[30, 50]


def test_compute_surface_susceptibility_bounds():
    img = np.random.randint(0, 256, (80, 80, 3), dtype=np.uint8)
    surface = compute_surface_susceptibility(img)

    assert surface.shape == (80, 80)
    assert np.all(surface >= 0.0)
    assert np.all(surface <= 1.0)


def test_assess_flood_susceptibility_complete():
    # Synthetic terrain with river
    img = np.full((120, 120, 3), [140, 120, 90], dtype=np.uint8)
    img[50:70, :] = [25, 40, 55]  # River channel

    # Mock geospatial context to avoid network calls during fast unit test
    geo_context = {
        "has_coordinates": True,
        "latitude": 39.4699,
        "longitude": -0.3763,
        "elevation_m": 15.0,
        "elevation_status": "15.0 m a.s.l.",
        "recent_rain_7d_mm": 24.5,
        "rain_status": "24.5 mm",
        "elevation_source": "Open-Elevation Mock",
        "weather_source": "Open-Meteo Mock",
    }

    results = assess_flood_susceptibility(
        img,
        latitude=39.4699,
        longitude=-0.3763,
        geospatial_context=geo_context,
    )

    assert "risk_overlay" in results
    assert "statistics" in results
    assert results["risk_overlay"].shape == (120, 120, 3)

    stats = results["statistics"]
    assert stats["water_pixels"] > 0
    assert stats["high_risk_pixels"] > 0
    assert stats["has_elevation_data"] is True
    assert stats["elevation_m"] == 15.0
    assert len(results["evidence_summary"]) >= 2


def test_fetch_geospatial_context_none_coords():
    # If no coordinates provided, gracefully return missing status
    ctx = fetch_geospatial_context(None, None)
    assert ctx["has_coordinates"] is False
    assert ctx["elevation_m"] is None
    assert ctx["recent_rain_7d_mm"] is None
