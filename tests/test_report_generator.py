"""
Unit Tests for FloodVision PDF Report Generator
==============================================
Tests PDF compilation, page layout flow, and image embedding without errors.
"""

import numpy as np

from image_processing import full_pipeline, detect_clouds_and_shadows, remove_clouds_with_reference
from flood_risk import assess_flood_susceptibility
from report_generator import (
    generate_pdf_report,
    generate_cloud_removal_pdf_report,
    generate_flood_risk_pdf_report,
)
from utils import create_synthetic_flood_pair


def test_generate_pdf_report_bytes():
    before, after, gt_mask, _ = create_synthetic_flood_pair(width=200, height=200)
    results = full_pipeline(
        before,
        after,
        threshold_value=40,
        reference_mask=gt_mask,
    )

    pdf_bytes = generate_pdf_report(
        pipeline_results=results,
        filename_before="test_before.png",
        filename_after="test_after.png",
        imagery_type="Synthetic Satellite",
    )

    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 20000  # Multi-page PDF with embedded figures
    assert pdf_bytes.startswith(b"%PDF-")


def test_generate_pdf_report_file_save(tmp_path):
    before, after, _, _ = create_synthetic_flood_pair(width=160, height=160)
    results = full_pipeline(before, after)

    out_file = tmp_path / "test_report.pdf"
    pdf_bytes = generate_pdf_report(
        pipeline_results=results,
        output_path=str(out_file),
    )

    assert out_file.exists()
    assert out_file.stat().st_size == len(pdf_bytes)


def test_generate_cloud_removal_pdf_report():
    cloudy = np.full((120, 120, 3), [60, 130, 60], dtype=np.uint8)
    cloudy[20:50, 20:50] = [252, 252, 255]
    clear_ref = np.full((120, 120, 3), [60, 130, 60], dtype=np.uint8)

    detect_res = detect_clouds_and_shadows(cloudy)
    removal_res = remove_clouds_with_reference(cloudy, clear_ref, detect_res["cloud_mask"])

    pdf_bytes = generate_cloud_removal_pdf_report(
        cloud_results=removal_res,
        cloudy_image=cloudy,
        declouded_image=removal_res["declouded_image"],
        cloud_mask=detect_res["cloud_mask"],
        aligned_reference=removal_res["aligned_reference"],
    )

    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 2000
    assert pdf_bytes.startswith(b"%PDF-")


def test_generate_cloud_removal_pdf_report_no_reference():
    cloudy = np.full((120, 120, 3), [60, 130, 60], dtype=np.uint8)
    cloudy[20:50, 20:50] = [252, 252, 255]
    detect_res = detect_clouds_and_shadows(cloudy)

    pdf_bytes = generate_cloud_removal_pdf_report(
        cloud_results={
            "total_pixels": 14400,
            "cloud_pixels": int(np.count_nonzero(detect_res["cloud_mask"] > 0)),
            "shadow_pixels": 0,
            "replaced_pixels": 0,
            "replacement_percentage": 0.0,
        },
        cloudy_image=cloudy,
        declouded_image=cloudy,
        cloud_mask=detect_res["cloud_mask"],
        shadow_mask=None,
        aligned_reference=None,
        filename_reference=None,
    )

    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 2000
    assert pdf_bytes.startswith(b"%PDF-")


def test_generate_flood_risk_pdf_report(tmp_path):
    img = np.full((150, 150, 3), [80, 120, 70], dtype=np.uint8)
    img[60:90, :] = [25, 45, 95]  # river
    results = assess_flood_susceptibility(img, latitude=39.4699, longitude=-0.3763)

    out_file = tmp_path / "risk_test_report.pdf"
    pdf_bytes = generate_flood_risk_pdf_report(
        risk_results=results,
        filename_input="valencia_landsat8.tif",
        output_path=str(out_file),
        location_name="Valencia, Spain",
        acquisition_date="2024-10-30",
        imagery_type="Landsat 8 OLI",
    )

    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 5000
    assert pdf_bytes.startswith(b"%PDF-")
    assert out_file.exists()
    assert out_file.stat().st_size == len(pdf_bytes)

