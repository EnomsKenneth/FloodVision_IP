"""Any image a user might upload must load correctly and flow through every workflow."""

import io
import json
import uuid

import cv2
import numpy as np
import pytest
from PIL import Image

from flood_risk import assess_flood_susceptibility, detect_water_bodies
from image_processing import full_pipeline
from report_generator import generate_flood_risk_pdf_report
from ui_components import _risk_core, class_shares
from utils import MAX_DIMENSION, ImageValidationError, validate_and_load_image


def scene(height=180, width=240):
    """Dry land with a dark blue river, so a correct load has a known mean brightness and water."""
    img = np.full((height, width, 3), [170, 150, 120], dtype=np.uint8)
    img[height // 2 - 12:height // 2 + 12, :] = [20, 45, 80]
    return img


def encoded(img, fmt, **kwargs):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def load(data, name):
    return validate_and_load_image(io.BytesIO(data), name)


class TestFormats:
    @pytest.mark.parametrize("fmt,name", [
        ("PNG", "a.png"), ("JPEG", "a.jpg"), ("JPEG", "A.JPG"), ("JPEG", "a.jfif"), ("WEBP", "a.webp"),
        ("BMP", "a.bmp"), ("TIFF", "a.tif"), ("GIF", "a.gif"), ("JPEG2000", "a.jp2"), ("PDF", "a.pdf"),
    ])
    def test_loads_with_correct_shape_and_brightness(self, fmt, name):
        img = scene()
        loaded, meta = load(encoded(img, fmt), name)
        assert loaded.shape == img.shape
        assert abs(loaded.mean() - img.mean()) < 8
        assert meta["filename"] == name

    def test_format_comes_from_content_not_the_file_name(self):
        loaded, _ = load(encoded(scene(), "PNG"), "actually_png.jpg")
        assert loaded.shape == (180, 240, 3)

    def test_pdf_renamed_as_png_loads(self):
        loaded, _ = load(encoded(scene(), "PDF"), "report.png")
        assert loaded.shape == (180, 240, 3)

    def test_pdf_uses_the_largest_colour_image_not_a_mask(self):
        pypdf = pytest.importorskip("pypdf")
        mask = np.zeros((180, 240), dtype=np.uint8)
        first = Image.fromarray(mask)
        buf = io.BytesIO()
        first.save(buf, format="PDF", save_all=True, append_images=[Image.fromarray(scene())])
        assert len(pypdf.PdfReader(io.BytesIO(buf.getvalue())).pages) == 2
        loaded, _ = load(buf.getvalue(), "two_pages.pdf")
        assert loaded.mean() > 100

    def test_unknown_extension_with_real_image_content_loads(self):
        loaded, _ = load(encoded(scene(), "PNG"), "export.satimg")
        assert loaded.shape == (180, 240, 3)


class TestDeepRasters:
    """16-bit and float data used to load nearly black and read as water."""

    def deep(self, encode):
        return encode((scene().astype(np.uint16) * 40)[:, :, ::-1])

    @pytest.mark.parametrize("ext", [".tif", ".png"])
    def test_16_bit_rgb_is_stretched_not_truncated(self, ext):
        data = self.deep(lambda a: cv2.imencode(ext, a)[1].tobytes())
        loaded, _ = load(data, f"sat{ext}")
        assert loaded.mean() > 60
        # The river stays darker than the land and blue stays dominant in it
        assert loaded[90, 120].mean() < loaded[10, 10].mean()
        assert loaded[90, 120, 2] > loaded[90, 120, 0]

    def test_float_multiband_tiff(self):
        tifffile = pytest.importorskip("tifffile")
        buf = io.BytesIO()
        tifffile.imwrite(buf, (scene() / 255.0).astype(np.float32))
        loaded, _ = load(buf.getvalue(), "reflectance.tif")
        assert loaded.dtype == np.uint8
        assert loaded.mean() > 60

    def test_sentinel_style_stack_uses_true_colour_bands(self):
        tifffile = pytest.importorskip("tifffile")
        img = scene().astype(np.uint16) * 40
        coastal = np.zeros(img.shape[:2], dtype=np.uint16) + 1000
        # Band order: coastal, blue, green, red, then nine others
        stack = np.stack([coastal, img[:, :, 2], img[:, :, 1], img[:, :, 0]] + [coastal] * 9)
        buf = io.BytesIO()
        tifffile.imwrite(buf, stack)
        loaded, _ = load(buf.getvalue(), "s2_stack.tif")
        assert loaded.shape == (180, 240, 3)
        assert loaded[10, 10, 0] > loaded[10, 10, 2]  # Land: red over blue
        assert loaded[90, 120, 2] > loaded[90, 120, 0]  # River: blue over red

    def test_nan_pixels_become_no_data(self):
        tifffile = pytest.importorskip("tifffile")
        data = (scene() / 255.0).astype(np.float32)
        data[:30] = np.nan
        buf = io.BytesIO()
        tifffile.imwrite(buf, data)
        loaded, _ = load(buf.getvalue(), "with_nan.tif")
        stats = assess_flood_susceptibility(loaded, geospatial_context={})["statistics"]
        assert stats["unknown_percentage"] == pytest.approx(30 / 180 * 100, abs=1)

    def test_one_outlier_cannot_leave_the_image_black(self):
        data = scene().astype(np.uint16) * 40
        data[0, 0] = 65535
        loaded, _ = load(cv2.imencode(".tif", data[:, :, ::-1])[1].tobytes(), "hot_pixel.tif")
        assert loaded.mean() > 60


class TestSizes:
    def test_large_image_is_reduced_and_keeps_its_source_size(self):
        big = cv2.resize(scene(), (5472, 3648), interpolation=cv2.INTER_NEAREST)
        loaded, meta = load(encoded(big, "JPEG"), "drone.jpg")
        assert max(loaded.shape[:2]) == MAX_DIMENSION
        assert meta["resized"] is True
        assert (meta["source_width"], meta["source_height"]) == (5472, 3648)

    def test_extreme_aspect_ratio_keeps_a_usable_short_side(self):
        strip = cv2.resize(scene(), (9000, 40), interpolation=cv2.INTER_AREA)
        loaded, _ = load(encoded(strip, "PNG"), "strip.png")
        assert max(loaded.shape[:2]) == MAX_DIMENSION
        assert min(loaded.shape[:2]) >= 8

    def test_too_small_is_rejected_with_its_size(self):
        with pytest.raises(ImageValidationError, match="too small"):
            load(encoded(scene(4, 4), "PNG"), "dot.png")


class TestBadFiles:
    @pytest.mark.parametrize("data,name", [
        (b"\x89PNG\r\n\x1a\nnot really", "corrupt.png"),
        (b"hello world, this is text", "notes.txt"),
        (b"%PDF-1.4\n%%EOF", "no_images.pdf"),
    ])
    def test_error_names_the_file(self, data, name):
        with pytest.raises(ImageValidationError, match=name.replace(".", r"\.")):
            load(data, name)


class TestTransparency:
    def rgba(self):
        arr = np.dstack([scene(), np.full((180, 240), 255, dtype=np.uint8)])
        arr[:, :120, 3] = 0
        return encoded(arr, "PNG")

    def test_transparent_pixels_are_white_on_screen_and_no_data_to_the_model(self):
        loaded, meta = load(self.rgba(), "cutout.png")
        assert np.all(loaded[5, 5] == [255, 255, 255])
        res = assess_flood_susceptibility(loaded, geospatial_context={}, nodata_mask=meta["nodata_mask"])
        assert res["statistics"]["unknown_percentage"] == pytest.approx(50, abs=0.5)
        assert np.all(res["risk_classes"][:, :120] == 4)

    def test_mask_follows_a_reduced_image(self):
        arr = np.dstack([cv2.resize(scene(), (4800, 3000), interpolation=cv2.INTER_NEAREST), np.full((3000, 4800), 255, dtype=np.uint8)])
        arr[:, :2400, 3] = 0
        loaded, meta = load(encoded(arr, "PNG"), "big_cutout.png")
        assert meta["nodata_mask"].shape == loaded.shape[:2]


class TestRiskModel:
    def test_same_scene_scores_alike_at_any_resolution(self):
        rng = np.random.default_rng(3)
        base = np.clip(rng.normal(135, 6, (240, 320, 3)), 0, 255).astype(np.uint8)
        base[110:130, :] = [20, 45, 80]
        shares = []
        for scale in (1, 2, 4):
            img = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            shares.append(assess_flood_susceptibility(img, geospatial_context={})["statistics"]["high_risk_percentage"])
        assert max(shares) - min(shares) < 8, shares

    def test_dark_forest_is_not_water(self):
        rng = np.random.default_rng(1)
        forest = np.clip(rng.normal([38, 63, 58], 12, (200, 200, 3)), 0, 255).astype(np.uint8)
        assert (detect_water_bodies(forest) > 0).mean() < 0.05

    def test_smooth_teal_sea_is_water(self):
        sea = np.full((200, 200, 3), [37, 80, 78], dtype=np.uint8)
        assert (detect_water_bodies(sea) > 0).mean() > 0.95

    def test_bright_blue_water_is_water(self):
        lagoon = np.full((200, 200, 3), [30, 110, 190], dtype=np.uint8)
        assert (detect_water_bodies(lagoon) > 0).mean() > 0.95

    def test_black_frame_is_no_data_not_water(self):
        img = scene()
        img[:40] = 0
        res = assess_flood_susceptibility(img, geospatial_context={})
        assert np.all(res["risk_classes"][:40] == 4)
        assert res["statistics"]["unknown_percentage"] == pytest.approx(40 / 180 * 100, abs=0.5)
        # The frame must not raise the score of land next to it the way a river would
        assert res["rfsi_score"][42, 120] < res["rfsi_score"][76, 120]

    def test_land_percentages_exclude_no_data(self):
        img = scene()
        img[:40] = 0
        stats = assess_flood_susceptibility(img, geospatial_context={})["statistics"]
        total = stats["high_risk_percentage"] + stats["moderate_risk_percentage"] + stats["low_risk_percentage"]
        assert total == pytest.approx(100, abs=0.1)


class TestEveryShapeReachesTheBrowser:
    """The scene payload is parsed as strict JSON. One NaN leaves the page unable to update."""

    @pytest.mark.parametrize("img", [
        cv2.resize(scene(), (8, 8)),
        cv2.resize(scene(), (16, 16)),
        cv2.resize(scene(), (8, 2400)),
        cv2.resize(scene(), (2400, 8)),
        np.zeros((64, 64, 3), np.uint8),
        np.full((64, 64, 3), 255, np.uint8),
        np.full((64, 64, 3), [30, 110, 190], np.uint8),
    ], ids=["8x8", "16x16", "tall", "wide", "black", "white", "all_water"])
    def test_payload_is_strict_json_and_pdf_builds(self, img):
        res = assess_flood_susceptibility(img, geospatial_context={})
        res["run_id"] = uuid.uuid4().hex
        core = _risk_core(res["run_id"], res)
        json.dumps({k: v for k, v in core.items() if k not in ("a", "d", "e", "overlay_fallback")}, allow_nan=False)
        assert generate_flood_risk_pdf_report(risk_results=res).startswith(b"%PDF-")

    def test_class_shares_on_an_image_narrower_than_the_bins(self):
        shares = class_shares(np.ones((8, 8), dtype=np.uint8), 1, bins=28)
        assert len(shares) == 28
        assert all(value == 100.0 for value in shares)


class TestChangeDetection:
    def test_identical_images_report_no_change(self):
        """A mask with no changed pixels used to crash the overlay."""
        res = full_pipeline(scene(), scene())
        assert res["statistics"]["changed_percentage"] == 0
        assert res["statistics"]["number_of_regions"] == 0

    def test_images_of_different_sizes_compare(self):
        res = full_pipeline(scene(), cv2.resize(scene(), (60, 40)))
        assert res["statistics"]["changed_percentage"] >= 0
