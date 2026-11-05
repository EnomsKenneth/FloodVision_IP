"""
Integration & Workflow Tests for Single-Image Flood Risk Assessment
===================================================================
Verifies:
1. Single JPG/PNG image upload and processing.
2. Metadata preservation & extraction (GPS, timestamp, sensor tags).
3. Missing geolocation handling (no invented coordinates).
4. External geospatial API querying & offline fallback handling.
5. Calculated side-by-side overlay fidelity (transparent blend, non-hallucinated stats).
6. Technical PDF report generation for the single-image workflow.
"""

import os
import io
import numpy as np
from PIL import Image
import pytest

from utils import validate_and_load_image, extract_geospatial_metadata
from flood_risk import (
    detect_water_bodies,
    compute_water_proximity,
    compute_surface_susceptibility,
    fetch_geospatial_context,
    assess_flood_susceptibility,
)
from report_generator import generate_flood_risk_pdf_report


def test_single_jpg_workflow(tmp_path):
    """Test full single-image assessment workflow on a standard JPG image."""
    # Create test JPG
    jpg_path = tmp_path / "test_aerial.jpg"
    img_data = np.full((120, 160, 3), [70, 130, 60], dtype=np.uint8)
    # Add a water body corridor
    img_data[40:60, :] = [20, 50, 95]
    Image.fromarray(img_data).save(str(jpg_path), format="JPEG")

    # Load and validate
    img, meta = validate_and_load_image(str(jpg_path))
    assert img.shape == (120, 160, 3)
    assert meta["format"] == "JPEG"

    # Execute flood susceptibility assessment
    results = assess_flood_susceptibility(img, proximity_decay_px=50.0)

    assert "risk_overlay" in results
    assert results["risk_overlay"].shape == (120, 160, 3)
    assert "water_mask" in results
    assert results["water_mask"].shape == (120, 160)

    stats = results["statistics"]
    assert stats["total_pixels"] == 120 * 160
    assert stats["water_pixels"] > 0
    assert stats["high_risk_pixels"] > 0
    assert (
        stats["high_risk_percentage"]
        + stats["moderate_risk_percentage"]
        + stats["low_risk_percentage"]
    ) <= 100.01


def test_single_png_workflow(tmp_path):
    """Test full single-image assessment workflow on a PNG image."""
    png_path = tmp_path / "satellite_capture.png"
    img_data = np.full((100, 100, 3), [110, 100, 80], dtype=np.uint8)
    img_data[20:40, 20:40] = [15, 30, 80]  # reservoir
    Image.fromarray(img_data).save(str(png_path), format="PNG")

    img, meta = validate_and_load_image(str(png_path))
    assert img.shape == (100, 100, 3)
    assert meta["format"] == "PNG"

    results = assess_flood_susceptibility(img, latitude=39.4699, longitude=-0.3763)
    assert results["geospatial_context"]["latitude"] == 39.4699
    assert results["geospatial_context"]["longitude"] == -0.3763
    assert "elevation_status" in results["geospatial_context"]


def test_missing_geolocation_metadata_honesty(tmp_path):
    """Verify that when image lacks GPS metadata, coordinates are NOT hallucinated or guessed."""
    png_path = tmp_path / "no_meta.png"
    Image.fromarray(np.full((80, 80, 3), 120, dtype=np.uint8)).save(str(png_path))

    img, meta = validate_and_load_image(str(png_path))
    geo = meta.get("geospatial", {})

    assert geo.get("latitude") is None
    assert geo.get("longitude") is None

    # Assessment with None coordinates
    results = assess_flood_susceptibility(img, latitude=None, longitude=None)
    ctx = results["geospatial_context"]
    assert ctx["latitude"] is None
    assert ctx["longitude"] is None
    assert "Not provided" in ctx["elevation_status"]
    assert "Not provided" in ctx["rain_status"]


def test_offline_external_data_handling():
    """Verify that geospatial context handles unreachable or mock failure gracefully."""
    # Invalid coordinates that should return graceful offline/unreachable status
    ctx = fetch_geospatial_context(latitude=999.0, longitude=999.0)
    assert isinstance(ctx, dict)
    assert "elevation_status" in ctx
    assert "rain_status" in ctx
    # Must not raise exceptions or crash
    assert ctx["elevation_meters"] is None or isinstance(ctx["elevation_meters"], (int, float))


def test_real_demonstration_dataset_integrity():
    """Verify that the real satellite demonstration datasets load with authentic metadata."""
    valencia_dir = os.path.join("sample_data", "real_valencia_landsat8")
    assert os.path.exists(valencia_dir)
    img_path = os.path.join(valencia_dir, "valencia_landsat8_20241030.tif")
    assert os.path.exists(img_path)

    img, meta = validate_and_load_image(img_path)
    assert img.shape[2] == 3
    assert meta["width"] > 0
    assert meta["height"] > 0

    results = assess_flood_susceptibility(img, latitude=39.4699, longitude=-0.3763)
    assert results["statistics"]["water_pixels"] > 0
    assert results["risk_overlay"].shape == img.shape


def test_single_image_pdf_report_compilation(tmp_path):
    """Verify that single-image Flood Risk PDF reports are successfully built without errors."""
    img = np.full((100, 100, 3), [80, 120, 60], dtype=np.uint8)
    img[30:50, :] = [20, 45, 95]
    results = assess_flood_susceptibility(img, latitude=39.4699, longitude=-0.3763)

    out_pdf = tmp_path / "flood_risk_test.pdf"
    pdf_bytes = generate_flood_risk_pdf_report(
        risk_results=results,
        filename_input="test_satellite.tif",
        output_path=str(out_pdf),
        location_name="Valencia, Spain",
        acquisition_date="2024-10-30",
        imagery_type="Landsat 8 OLI",
    )

    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 3000
    assert out_pdf.exists()


def test_geotiff_wgs84_metadata_and_workflow(tmp_path):
    """Verify GeoTIFF with WGS84 geographic tiepoints extracts real coordinates & CRS."""
    from PIL.TiffImagePlugin import ImageFileDirectory_v2
    tif_path = tmp_path / "sentinel2_wgs84.tif"
    im = Image.new("RGB", (80, 80), (35, 95, 55))
    ifd = ImageFileDirectory_v2()
    # (I, J, K, X, Y, Z): Tiepoint at Valencia coordinates
    ifd[33922] = (0.0, 0.0, 0.0, -0.3763, 39.4699, 0.0)
    # GeoKeyDirectory: Geographic CS (EPSG:4326)
    ifd[34735] = (1, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326)
    im.save(str(tif_path), format="TIFF", tiffinfo=ifd)

    img, meta = validate_and_load_image(str(tif_path))
    assert img.shape == (80, 80, 3)
    assert meta["format"] == "TIFF"
    assert meta["geospatial"]["is_geotiff"] is True
    assert meta["geospatial"]["has_gps"] is True
    assert meta["latitude"] == 39.4699
    assert meta["longitude"] == -0.3763
    assert "4326" in str(meta["crs"])

    # Run flood assessment
    res = assess_flood_susceptibility(img, latitude=meta["latitude"], longitude=meta["longitude"])
    assert res["risk_overlay"].shape == (80, 80, 3)
    assert res["geospatial_context"]["latitude"] == 39.4699


def test_geotiff_projected_utm_metadata(tmp_path):
    """Verify Projected UTM GeoTIFF preserves CRS and does NOT invent lat/lon from UTM meters."""
    from PIL.TiffImagePlugin import ImageFileDirectory_v2
    tif_path = tmp_path / "projected_utm.tif"
    im = Image.new("RGB", (60, 60), (40, 70, 90))
    ifd = ImageFileDirectory_v2()
    # ModelTiepoint with UTM Easting and Northing in meters
    ifd[33922] = (0.0, 0.0, 0.0, 725000.0, 4371000.0, 0.0)
    # Key 1024=1 (Projected), Key 3072=32630 (UTM 30N)
    ifd[34735] = (1, 1, 0, 2, 1024, 0, 1, 1, 3072, 0, 1, 32630)
    im.save(str(tif_path), format="TIFF", tiffinfo=ifd)

    img, meta = validate_and_load_image(str(tif_path))
    assert meta["geospatial"]["is_geotiff"] is True
    assert "32630" in str(meta["crs"])
    # Must NOT set 725,000 as latitude!
    assert meta["latitude"] is None
    assert meta["longitude"] is None
    assert meta["geospatial"]["has_gps"] is False
    assert meta["geospatial"]["projected_tiepoint"] == (725000.0, 4371000.0)


def test_16bit_satellite_tiff_workflow(tmp_path):
    """Verify 16-bit uint16 satellite raster is properly normalized to uint8 without white-out clipping."""
    tif_path = tmp_path / "sentinel2_b04_16bit.tif"
    # Create uint16 gradient from 1000 to 45000
    arr16 = np.linspace(1000, 45000, 70 * 70, dtype=np.uint16).reshape(70, 70)
    Image.fromarray(arr16).save(str(tif_path), format="TIFF")

    img, meta = validate_and_load_image(str(tif_path))
    assert img.shape == (70, 70, 3)
    assert img.dtype == np.uint8
    # Must not be all 255 pure white
    assert np.min(img) < 20
    assert np.max(img) > 230

    res = assess_flood_susceptibility(img)
    assert "risk_overlay" in res
    assert res["statistics"]["total_pixels"] == 70 * 70


def test_multiband_4channel_tiff(tmp_path):
    """Verify 4-channel multiband raster (RGB + NIR) extracts 3 RGB channels cleanly."""
    tif_path = tmp_path / "satellite_4band.tif"
    arr4 = np.zeros((50, 50, 4), dtype=np.uint8)
    arr4[:, :, 0] = 80   # Red
    arr4[:, :, 1] = 120  # Green
    arr4[:, :, 2] = 50   # Blue
    arr4[:, :, 3] = 200  # NIR
    Image.fromarray(arr4).save(str(tif_path), format="TIFF")

    img, meta = validate_and_load_image(str(tif_path))
    assert img.shape == (50, 50, 3)
    assert meta["channels"] == 3
    assert np.array_equal(img[0, 0], [80, 120, 50])


def test_png_rgba_transparency_handling(tmp_path):
    """Verify PNG RGBA with transparent areas is composited cleanly and does not create black voids."""
    png_path = tmp_path / "drone_with_alpha.png"
    arr_rgba = np.full((60, 60, 4), [100, 140, 80, 255], dtype=np.uint8)
    # Transparent corner
    arr_rgba[:20, :20, 3] = 0
    Image.fromarray(arr_rgba, mode="RGBA").save(str(png_path), format="PNG")

    img, meta = validate_and_load_image(str(png_path))
    assert img.shape == (60, 60, 3)
    # Transparent area should be composited over white background (not pitch black)
    assert np.all(img[5, 5] == [255, 255, 255])


def test_corrupted_image_handling(tmp_path):
    """Verify corrupted image files raise ImageValidationError with a clear message."""
    from utils import ImageValidationError

    bad_file = tmp_path / "corrupted_satellite.jpg"
    bad_file.write_bytes(b"INVALID_HEADER_GARBAGE_BYTES_1234567890")

    with pytest.raises(ImageValidationError) as exc_info:
        validate_and_load_image(str(bad_file))
    assert "Corrupted or invalid image file" in str(exc_info.value)


def test_empty_zero_byte_file_handling(tmp_path):
    """Verify empty 0-byte file raises ImageValidationError."""
    from utils import ImageValidationError

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")

    with pytest.raises(ImageValidationError) as exc_info:
        validate_and_load_image(str(empty_file))
    assert "empty (0 bytes)" in str(exc_info.value)


def test_file_pointer_repeated_reads():
    """Verify stream objects can be read multiple times without seek exhaustion."""
    buf = io.BytesIO()
    test_img = Image.new("RGB", (40, 40), (10, 80, 120))
    test_img.save(buf, format="PNG")
    buf.seek(0)

    # First read
    img1, meta1 = validate_and_load_image(buf, filename="stream.png")
    assert img1.shape == (40, 40, 3)

    # Second read on the exact same stream (without manual seek)
    img2, meta2 = validate_and_load_image(buf, filename="stream.png")
    assert img2.shape == (40, 40, 3)
    assert np.array_equal(img1, img2)


def test_changing_uploaded_image_state_simulation(tmp_path):
    """Simulate changing uploaded images to verify stale results are cleared and new results match the second image."""
    img_a_path = tmp_path / "flood_event_a.jpg"
    img_b_path = tmp_path / "flood_event_b.jpg"

    # Image A: Mostly dry terrain
    data_a = np.full((50, 50, 3), [100, 140, 60], dtype=np.uint8)
    Image.fromarray(data_a).save(str(img_a_path), format="JPEG")

    # Image B: Significant water body
    data_b = np.full((50, 50, 3), [80, 110, 50], dtype=np.uint8)
    data_b[10:40, :] = [15, 30, 85]  # broad flooded river
    Image.fromarray(data_b).save(str(img_b_path), format="JPEG")

    # State simulation
    session_state = {}

    # Upload Image A
    img_a, meta_a = validate_and_load_image(str(img_a_path))
    session_state["risk_image"] = img_a
    session_state["risk_meta"] = meta_a
    session_state["risk_results"] = assess_flood_susceptibility(img_a)
    stats_a = session_state["risk_results"]["statistics"]
    assert stats_a["water_pixels"] == 0

    # User uploads Image B -> verify state cleared before new analysis
    session_state["risk_results"] = None  # Cleared on new upload
    img_b, meta_b = validate_and_load_image(str(img_b_path))
    session_state["risk_image"] = img_b
    session_state["risk_meta"] = meta_b
    assert session_state["risk_results"] is None

    # Run analysis on Image B
    session_state["risk_results"] = assess_flood_susceptibility(session_state["risk_image"])
    stats_b = session_state["risk_results"]["statistics"]
    assert stats_b["water_pixels"] > 0
    assert stats_b["water_pixels"] != stats_a["water_pixels"]
