"""
Unit Tests for FloodVision Image Processing Pipeline
====================================================
Tests OpenCV operations, morphological filtering, contour extraction,
and quantitative metrics against mathematically known values.
"""

import numpy as np
import cv2

from image_processing import (
    prepare_images,
    compute_grayscale,
    compute_difference,
    apply_threshold,
    apply_morphology,
    filter_contours,
    generate_color_map,
    generate_overlay,
    calculate_change_statistics,
    evaluate_against_reference,
    full_pipeline,
    detect_clouds_and_shadows,
    remove_clouds_with_reference,
    inpaint_cloudy_regions,
)


def test_prepare_images_dimension_matching():
    # Before is 200x100, After is 300x150
    img_b = np.full((100, 200, 3), 100, dtype=np.uint8)
    img_a = np.full((150, 300, 3), 150, dtype=np.uint8)

    proc_b, proc_a, meta = prepare_images(img_b, img_a)

    assert proc_b.shape == (100, 200, 3)
    assert proc_a.shape == (100, 200, 3)
    assert meta["original_before_size"] == (200, 100)
    assert meta["original_after_size"] == (300, 150)
    assert meta["processed_size"] == (200, 100)
    assert meta["total_pixels"] == 20000


def test_grayscale_conversion():
    # Pure red [255, 0, 0] -> Y = 0.299 * 255 ~= 76
    red_img = np.zeros((10, 10, 3), dtype=np.uint8)
    red_img[:, :] = [255, 0, 0]
    gray = compute_grayscale(red_img)

    assert gray.shape == (10, 10)
    assert np.all(np.abs(gray.astype(int) - 76) <= 1)


def test_compute_difference():
    img1 = np.full((50, 50), 100, dtype=np.uint8)
    img2 = np.full((50, 50), 150, dtype=np.uint8)

    diff = compute_difference(img1, img2)
    assert np.all(diff == 50)

    # Identical images produce zero difference
    diff_zero = compute_difference(img1, img1)
    assert np.all(diff_zero == 0)


def test_apply_threshold():
    diff = np.array([
        [10, 30, 45],
        [40, 50, 80],
        [0, 255, 39],
    ], dtype=np.uint8)

    mask, thresh_val = apply_threshold(diff, threshold_value=40, use_otsu=False)
    assert thresh_val == 40
    # In OpenCV THRESH_BINARY: Values > 40 are 255, values <= 40 are 0
    expected = np.array([
        [0, 0, 255],
        [0, 255, 255],
        [0, 255, 0],
    ], dtype=np.uint8)
    assert np.array_equal(mask, expected)


def test_apply_morphology_noise_removal():
    # 20x20 binary mask with a single 1x1 noise speck and a 6x6 solid block
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[2, 2] = 255  # Isolated speck
    mask[8:14, 8:14] = 255  # Solid region

    cleaned = apply_morphology(mask, kernel_size=3, kernel_shape="rect", open_iterations=1, close_iterations=0)

    # Speck at (2,2) should be removed by opening
    assert cleaned[2, 2] == 0
    # Solid block center should remain intact
    assert cleaned[10, 10] == 255


def test_filter_contours():
    # Create mask with one large square (10x10 = 100 px) and one small speck (2x2 = 4 px)
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[5:15, 5:15] = 255  # 10x10 area ~ 100 px
    mask[30:32, 30:32] = 255  # 2x2 area ~ 4 px

    filtered_mask, contours, regions = filter_contours(mask, min_area=30)

    # Small speck should be filtered out
    assert len(regions) == 1
    assert len(contours) == 1
    assert regions[0]["area_pixels"] >= 30
    # Center of large square remains 255
    assert filtered_mask[10, 10] == 255
    # Center of small speck is 0
    assert filtered_mask[31, 31] == 0


def test_calculate_change_statistics():
    mask = np.zeros((100, 100), dtype=np.uint8)
    # Fill 25% of image (2,500 pixels out of 10,000)
    mask[0:50, 0:50] = 255

    regions = [{"area_pixels": 2500, "region_id": 1}]
    stats = calculate_change_statistics(mask, regions)

    assert stats["total_pixels"] == 10000
    assert stats["changed_pixels"] == 2500
    assert stats["unchanged_pixels"] == 7500
    assert stats["changed_percentage"] == 25.0
    assert stats["number_of_regions"] == 1
    assert stats["largest_region_pixels"] == 2500


def test_evaluate_against_reference_metrics():
    # 100% overlap
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 255

    perf = evaluate_against_reference(mask, mask)
    assert perf["precision"] == 1.0
    assert perf["recall"] == 1.0
    assert perf["iou_jaccard"] == 1.0
    assert perf["f1_dice"] == 1.0

    # Zero overlap
    opposite_mask = np.zeros((20, 20), dtype=np.uint8)
    opposite_mask[0:4, 0:4] = 255
    zero_perf = evaluate_against_reference(mask, opposite_mask)
    assert zero_perf["true_positives"] == 0
    assert zero_perf["iou_jaccard"] == 0.0


def test_full_pipeline_synthetic_execution():
    from utils import create_synthetic_flood_pair

    before, after, gt_mask, _ = create_synthetic_flood_pair(width=256, height=256)
    results = full_pipeline(
        before,
        after,
        threshold_value=35,
        use_otsu=False,
        kernel_size=5,
        min_contour_area=50,
        enable_alignment=False,
        reference_mask=gt_mask,
    )

    assert "before_processed" in results
    assert "after_processed" in results
    assert "diff_gray" in results
    assert "final_mask" in results
    assert "heatmap" in results
    assert "overlay" in results
    assert "statistics" in results
    assert results["statistics"]["changed_percentage"] > 0.0
    assert results["evaluation_metrics"] is not None
    assert results["evaluation_metrics"]["iou_jaccard"] > 0.2


def test_detect_clouds_and_shadows():
    # Create 50x50 image: green terrain with a 15x15 white cloud
    img = np.full((50, 50, 3), [50, 120, 50], dtype=np.uint8)
    img[10:25, 10:25] = [250, 252, 255]  # Bright cloud

    res = detect_clouds_and_shadows(img, brightness_threshold=185, max_saturation_threshold=70)
    assert res["cloud_pixels"] >= 15 * 15
    assert res["cloud_percentage"] > 5.0
    assert res["cloud_mask"].shape == (50, 50)


def test_remove_clouds_with_reference():
    from image_processing import remove_clouds_with_reference
    cloudy = np.full((40, 40, 3), 50, dtype=np.uint8)
    clear_ref = np.full((40, 40, 3), 150, dtype=np.uint8)
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:20, 10:20] = 255  # 100 pixels

    out = remove_clouds_with_reference(cloudy, clear_ref, mask, enable_alignment=False, blend_boundary=False)
    assert out["replaced_pixels"] == 100
    assert out["replacement_percentage"] == 100.0
    # Replaced area should equal clear reference value
    assert np.all(out["declouled_image"][10:20, 10:20] == 150)
    # Outside area remains original cloudy terrain
    assert np.all(out["declouled_image"][0:5, 0:5] == 50)


def test_inpaint_cloudy_regions_disclaimer():
    cloudy = np.full((30, 30, 3), 100, dtype=np.uint8)
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[10:15, 10:15] = 255

    inpainted, meta = inpaint_cloudy_regions(cloudy, mask)
    assert meta["is_real_recovery"] is False
    assert "ESTIMATED VISUAL FILL" in meta["disclaimer"]
    assert inpainted.shape == cloudy.shape


def test_calculate_change_statistics_with_cloud_mask():
    # 100x100 = 10,000 pixels
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[0:20, 0:50] = 255  # 1,000 change pixels

    cloud = np.zeros((100, 100), dtype=np.uint8)
    cloud[50:100, 0:100] = 255  # 5,000 cloud pixels (50% of image)

    stats = calculate_change_statistics(mask, cloud_mask=cloud)
    assert stats["total_pixels"] == 10000
    assert stats["cloud_pixels"] == 5000
    assert stats["valid_pixels"] == 5000
    assert stats["valid_percentage"] == 50.0
    assert stats["changed_pixels"] == 1000
    assert stats["changed_percentage"] == 20.0  # 1,000 out of 5,000 valid pixels!


def test_generate_color_map_and_overlay():
    diff = np.zeros((50, 50), dtype=np.uint8)
    diff[10:30, 10:30] = 120
    heatmap = generate_color_map(diff)
    assert heatmap.shape == (50, 50, 3)
    assert heatmap.dtype == np.uint8

    base = np.full((50, 50, 3), 100, dtype=np.uint8)
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[10:30, 10:30] = 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = generate_overlay(base, mask, contours=contours)
    assert overlay.shape == (50, 50, 3)
    assert not np.array_equal(overlay, base)


def test_evaluate_against_reference_3d_mask():
    pred = np.zeros((20, 20), dtype=np.uint8)
    pred[5:15, 5:15] = 255
    ref_3d = np.zeros((20, 20, 3), dtype=np.uint8)
    ref_3d[5:15, 5:15] = 255
    perf = evaluate_against_reference(pred, ref_3d)
    assert perf["precision"] == 1.0
    assert perf["recall"] == 1.0
    assert perf["iou_jaccard"] == 1.0


def test_remove_clouds_with_reference_grayscale_and_declouded_key():
    cloudy = np.full((40, 40, 3), 50, dtype=np.uint8)
    clear_gray = np.full((40, 40), 180, dtype=np.uint8)  # 2D Grayscale
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[10:20, 10:20] = 255

    out = remove_clouds_with_reference(cloudy, clear_gray, mask, enable_alignment=False, blend_boundary=False)
    assert "declouded_image" in out
    assert "declouled_image" in out
    assert out["declouded_image"].shape == (40, 40, 3)
    assert np.all(out["declouded_image"][10:20, 10:20] == 180)


def test_calculate_change_statistics_3d_cloud_mask():
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[0:10, 0:10] = 255
    cloud_3d = np.zeros((50, 50, 3), dtype=np.uint8)
    cloud_3d[20:50, 0:50] = 255
    stats = calculate_change_statistics(mask, cloud_mask=cloud_3d)
    assert stats["total_pixels"] == 2500
    assert stats["cloud_pixels"] == 1500
    assert stats["valid_pixels"] == 1000
    assert stats["changed_pixels"] == 100


def test_create_synthetic_pairs_small_dimensions():
    from utils import create_synthetic_flood_pair, create_synthetic_cloud_pair

    # Ensure small dimensions do not throw ValueError: low >= high
    b, a, m, _ = create_synthetic_flood_pair(width=80, height=80)
    assert b.shape == (80, 80, 3)
    assert a.shape == (80, 80, 3)
    assert m.shape == (80, 80)

    clear, cloudy, c_mask, s_mask, _ = create_synthetic_cloud_pair(width=80, height=80)
    assert clear.shape == (80, 80, 3)
    assert cloudy.shape == (80, 80, 3)
    assert c_mask.shape == (80, 80)
    assert s_mask.shape == (80, 80)


def test_single_image_cloud_restoration_pipeline():
    """Verify single-image mode when no clear reference image is provided."""
    # Create an image with synthetic clouds
    img = np.full((100, 100, 3), 90, dtype=np.uint8)
    # Bright low-sat cloud patch
    img[20:40, 20:40] = [230, 230, 230]

    det = detect_clouds_and_shadows(img, brightness_threshold=185, max_saturation_threshold=70)
    assert det["cloud_pixels"] >= 400
    assert det["cloud_percentage"] > 3.9

    # Inpaint without reference
    inpainted, meta = inpaint_cloudy_regions(img, det["obscured_mask"])
    assert inpainted is not None
    assert inpainted.shape == img.shape
    assert meta["is_real_recovery"] is False
    # Verified cloud patch pixels have been replaced by border inpainting
    assert not np.all(inpainted[20:40, 20:40] == [230, 230, 230])


def test_nepal_user_picture_pipeline():
    """Verify pipeline processing on user downloaded sample images if present."""
    import os
    nepal_path = r"C:\Users\Adarsh\Downloads\nepal2.jpg"
    if os.path.exists(nepal_path):
        import cv2
        img = cv2.imread(nepal_path)
        assert img is not None
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        det = detect_clouds_and_shadows(img_rgb)
        assert "cloud_pixels" in det
        assert "cloud_percentage" in det
        inpainted, meta = inpaint_cloudy_regions(img_rgb, det["obscured_mask"])
        assert inpainted.shape == img_rgb.shape


