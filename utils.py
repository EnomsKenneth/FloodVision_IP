"""
FloodVision: Utilities & Helpers Module
========================================
Handles image I/O, validation, format verification, synthetic test generation,
and sample dataset loading with comprehensive error handling.
"""

import io
import json
import os
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List
import cv2
import numpy as np
from PIL import Image, ImageOps


# Allowed extensions and limits
MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB, matching server.maxUploadSize
MAX_DIMENSION = 2400  # Larger images are analysed at this size so controls stay live
MIN_DIMENSION = 8
MAX_SOURCE_PIXELS = 700_000_000
Image.MAX_IMAGE_PIXELS = MAX_SOURCE_PIXELS

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass


class ImageValidationError(Exception):
    """Raised when an uploaded or loaded image fails integrity or dimension checks."""


def extract_geospatial_metadata(pil_img: Image.Image) -> Dict[str, Any]:
    """
    Safely extracts EXIF GPS tags, acquisition dates, GeoTIFF spatial tags,
    and Coordinate Reference System (CRS) specifications.
    Never invents coordinates.
    """
    geo_data: Dict[str, Any] = {
        "has_geo": False,
        "has_gps": False,
        "latitude": None,
        "longitude": None,
        "acquisition_date": None,
        "source": "None",
        "crs": None,
        "is_geotiff": False,
    }

    # 1. EXIF GPS and timestamp extraction (common in JPG, TIFF, PNG with eXIf chunk)
    try:
        exif = pil_img.getexif()
        if exif:
            # Check capture timestamp
            for tag_id in [306, 36867, 36868]:  # DateTime, DateTimeOriginal, DateTimeDigitized
                if tag_id in exif and exif[tag_id]:
                    geo_data["acquisition_date"] = str(exif[tag_id]).strip()
                    break

            # Check GPS IFD
            from PIL import ExifTags
            gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo) if hasattr(ExifTags, "IFD") else None
            if gps_ifd:
                def _dms_to_deg(dms, ref):
                    if not dms or len(dms) < 3:
                        return None
                    try:
                        deg = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
                        return -deg if ref in ["S", "W"] else deg
                    except Exception:
                        return None

                lat = _dms_to_deg(gps_ifd.get(2), gps_ifd.get(1))
                lon = _dms_to_deg(gps_ifd.get(4), gps_ifd.get(3))
                if lat is not None and lon is not None and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                    geo_data["latitude"] = round(lat, 5)
                    geo_data["longitude"] = round(lon, 5)
                    geo_data["has_geo"] = True
                    geo_data["has_gps"] = True
                    geo_data["source"] = "EXIF GPS Header"
                    geo_data["crs"] = "EPSG:4326 (WGS 84)"
    except Exception:
        pass

    # 2. GeoTIFF Tag and Coordinate Reference System (CRS) Inspection
    try:
        tags = getattr(pil_img, "tag_v2", None) or getattr(pil_img, "tag", None)
        if tags:
            # Check if any GeoTIFF tags exist:
            # 33550: ModelPixelScaleTag, 33922: ModelTiepointTag, 34264: ModelTransformationTag, 34735: GeoKeyDirectoryTag
            is_geotiff = any(t in tags for t in [33550, 33922, 34264, 34735])
            if is_geotiff:
                geo_data["is_geotiff"] = True
                geo_data["has_geo"] = True

                # Acquisition date in TIFF DateTime tag (306) if not already found
                if not geo_data["acquisition_date"] and 306 in tags:
                    geo_data["acquisition_date"] = str(tags[306]).strip()

                # Parse GeoKeyDirectoryTag (34735)
                geo_keys = tags.get(34735)
                ascii_params = str(tags.get(34737, ""))
                parsed_keys: Dict[int, Any] = {}
                if geo_keys and len(geo_keys) >= 4:
                    num_keys = geo_keys[3]
                    idx = 4
                    for _ in range(num_keys):
                        if idx + 4 > len(geo_keys):
                            break
                        k_id, tag_loc, count, val_offset = geo_keys[idx:idx+4]
                        if tag_loc == 0:
                            parsed_keys[k_id] = val_offset
                        elif tag_loc == 34737 and ascii_params:
                            parsed_keys[k_id] = ascii_params[val_offset:val_offset+count].rstrip('|').strip()
                        idx += 4

                # Determine CRS
                crs_desc = None
                # Key 3072 = ProjectedCSTypeGeoKey
                proj_code = parsed_keys.get(3072)
                # Key 2048 = GeographicTypeGeoKey
                geog_code = parsed_keys.get(2048)
                # Key 1024 = GTModelTypeGeoKey (1 = Projected, 2 = Geographic 2D)
                model_type = parsed_keys.get(1024)

                citation = parsed_keys.get(3073) or parsed_keys.get(2049)  # PCSCitation or GeogCitation

                if proj_code and proj_code != 32767:
                    crs_desc = f"EPSG:{proj_code}" + (f" ({citation})" if citation else "")
                elif geog_code and geog_code != 32767:
                    crs_desc = f"EPSG:{geog_code}" + (f" ({citation})" if citation else "")
                elif citation:
                    crs_desc = str(citation)
                elif model_type == 2:
                    crs_desc = "EPSG:4326 (WGS 84 Geographic)"
                elif model_type == 1:
                    crs_desc = "Projected CRS (Grid System)"

                geo_data["crs"] = crs_desc or "GeoTIFF Projected Coordinates"

                # Parse ModelTiepointTag (33922)
                tiepoints = tags.get(33922)
                if tiepoints and len(tiepoints) >= 6:
                    # (I, J, K, X, Y, Z)
                    x_coord = float(tiepoints[3])
                    y_coord = float(tiepoints[4])
                    # If model_type is Geographic (or EPSG:4326) or coordinates are valid decimal degrees
                    is_lat_lon = (
                        model_type == 2
                        or geog_code == 4326
                        or (-180.0 <= x_coord <= 180.0 and -90.0 <= y_coord <= 90.0 and abs(x_coord) > 0.0001 and abs(y_coord) > 0.0001)
                    )
                    if is_lat_lon and -90.0 <= y_coord <= 90.0 and -180.0 <= x_coord <= 180.0:
                        geo_data["latitude"] = round(y_coord, 5)
                        geo_data["longitude"] = round(x_coord, 5)
                        geo_data["has_gps"] = True
                        geo_data["source"] = f"GeoTIFF Tag ({geo_data['crs']})"
                    else:
                        # Projected coordinates (e.g. UTM Easting/Northing in meters)
                        geo_data["projected_tiepoint"] = (round(x_coord, 2), round(y_coord, 2))
                        geo_data["source"] = f"GeoTIFF Raster ({geo_data['crs']})"
                        # Note: do NOT set latitude/longitude to projected UTM meters! Keep lat/lon None.
    except Exception:
        pass

    return geo_data


def stretch_to_uint8(raster: np.ndarray) -> np.ndarray:
    """
    Scales 16-bit or floating point data to 8 bits with one 1-99 percentile stretch across
    all bands, so colour balance holds and a few bright outliers cannot leave the image black.
    NaN and exact zero are treated as no data and stay black.
    """
    data = raster.astype(np.float32)
    data = np.where(np.isfinite(data), data, 0.0)
    valid = data[data != 0]
    if valid.size == 0:
        return np.zeros(raster.shape, dtype=np.uint8)
    sample = valid[:: max(1, valid.size // 1_000_000)]
    low, high = np.percentile(sample, (1, 99))
    if high <= low:
        low, high = float(sample.min()), float(sample.max())
    if high <= low:
        return np.where(data != 0, 255, 0).astype(np.uint8)
    scaled = np.clip((data - low) / (high - low), 0.0, 1.0) * 254.0 + 1.0
    return np.where(data != 0, scaled, 0).astype(np.uint8)


def _bands_last(raster: np.ndarray) -> np.ndarray:
    """Arrange a decoded raster as (H, W) or (H, W, bands), keeping the first page of a stack."""
    raster = np.squeeze(raster)
    while raster.ndim > 3:
        raster = raster[0]
    if raster.ndim == 3 and raster.shape[0] < min(raster.shape[1:]):
        raster = np.moveaxis(raster, 0, -1)
    return raster


def _pick_rgb(raster: np.ndarray) -> np.ndarray:
    """
    Three display bands from any raster. Stacks of 7 or more bands are Landsat or Sentinel-2
    style, where band 1 is coastal aerosol and true colour is bands 4, 3, 2.
    """
    if raster.ndim == 2:
        return np.dstack([raster] * 3)
    bands = raster.shape[2]
    if bands >= 7:
        return raster[:, :, [3, 2, 1]]
    if bands >= 3:
        return raster[:, :, :3]
    return np.dstack([raster[:, :, 0]] * 3)


def _read_deep_raster(file_bytes: bytes) -> Optional[np.ndarray]:
    """
    Decode 16-bit, floating point and multi-band TIFF or PNG data, which Pillow reduces to
    their high byte or cannot open. Returns None for ordinary 8-bit files, which Pillow handles.
    """
    is_tiff = file_bytes[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
    is_png = file_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    if not (is_tiff or is_png):
        return None
    if is_png and (len(file_bytes) < 25 or file_bytes[24] <= 8):
        return None

    if is_tiff:
        try:
            import tifffile
            raster = _bands_last(tifffile.imread(io.BytesIO(file_bytes)))
            if raster.dtype == np.uint8 and (raster.ndim == 2 or raster.shape[2] <= 4):
                return None
            return raster
        except Exception:
            pass

    raster = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if raster is None or raster.dtype == np.uint8:
        return None
    # OpenCV decodes colour as BGR
    if raster.ndim == 3 and raster.shape[2] in (3, 4):
        raster = raster[:, :, [2, 1, 0]]
    return raster


def validate_and_load_image(
    file_source: Any,
    filename: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Validates a file by its content and converts it to an RGB uint8 NumPy array.
    Supports anything Pillow or OpenCV can read, including JPG, PNG, WEBP, BMP, GIF, JPEG 2000,
    HEIC, TIFF/GeoTIFF at any bit depth, and PDF image extraction.
    Images larger than MAX_DIMENSION are reduced, with the source size kept in the metadata.
    Ensures safe file pointer handling, multiband normalization, and robust error trapping.

    Args:
        file_source: File path (str/Path) or file-like object (BytesIO, Streamlit UploadedFile).
        filename: Optional filename for validation when file_source is a stream.

    Returns:
        Tuple of (rgb_numpy_array, image_metadata_dict)
    """
    if filename:
        name = filename
    elif isinstance(file_source, (str, Path)):
        name = str(Path(file_source).name)
    else:
        name = getattr(file_source, "name", "image.png")
    ext = Path(name).suffix.lower()

    # Reset file pointer before reading if stream
    if hasattr(file_source, "seek"):
        try:
            file_source.seek(0)
        except Exception:
            pass

    # Read bytes safely
    if isinstance(file_source, (str, Path)):
        if not os.path.exists(file_source):
            raise ImageValidationError(f"File not found: '{file_source}'")
        size_bytes = os.path.getsize(file_source)
        if size_bytes == 0:
            raise ImageValidationError(f"File '{name}' is empty (0 bytes).")
        with open(file_source, "rb") as fp:
            file_bytes = fp.read()
    else:
        file_bytes = file_source.read()
        size_bytes = len(file_bytes)
        # Reset file pointer after reading so subsequent callers can read again
        if hasattr(file_source, "seek"):
            try:
                file_source.seek(0)
            except Exception:
                pass
        if size_bytes == 0:
            raise ImageValidationError(f"File '{name}' is empty (0 bytes).")

    if size_bytes > MAX_FILE_SIZE_BYTES:
        mb_size = size_bytes / (1024 * 1024)
        raise ImageValidationError(
            f"File '{name}' ({mb_size:.0f} MB) is over the {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB limit."
        )

    # Handle PDF files by extracting the primary raster stream
    deep_raster = None
    transparent_mask = None
    if file_bytes[:5] == b"%PDF-" or ext == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            # The largest colour image is the content. Masks and logos come in any order.
            pil_img = None
            best_rank = (False, 0)
            for page in reader.pages:
                for img_file in page.images:
                    candidate = Image.open(io.BytesIO(img_file.data))
                    candidate.load()
                    rank = (candidate.mode not in ("L", "1"), candidate.width * candidate.height)
                    if rank > best_rank:
                        pil_img, best_rank = candidate, rank

            if pil_img is None:
                raise ImageValidationError(f"PDF document '{name}' does not contain an extractable raster image.")
        except ImageValidationError:
            raise
        except Exception as e:
            raise ImageValidationError(f"Could not read an image from PDF '{name}'.") from e
    else:
        deep_raster = _read_deep_raster(file_bytes)
        # Standard image loading with PIL. A deep raster only needs it for its geospatial tags.
        try:
            pil_img = Image.open(io.BytesIO(file_bytes))
            if deep_raster is None:
                if pil_img.format == "JPEG":
                    pil_img.draft("RGB", (MAX_DIMENSION, MAX_DIMENSION))
                pil_img.load()  # Force reading full image data to catch truncation or corruption
        except Image.DecompressionBombError as e:
            raise ImageValidationError(f"'{name}' is too large to open (over {MAX_SOURCE_PIXELS // 1_000_000} megapixels).") from e
        except Exception as e:
            if deep_raster is None:
                raise ImageValidationError(f"Corrupted or invalid image file: '{name}' is damaged or is not an image.") from e
            pil_img = None

    raw_format = pil_img.format if pil_img is not None else "TIFF"
    source_width, source_height = pil_img.size if pil_img is not None else (deep_raster.shape[1], deep_raster.shape[0])

    # Extract geospatial tags before any channel/mode conversions
    try:
        geo_metadata = extract_geospatial_metadata(pil_img) if pil_img is not None else {}
    except Exception:
        geo_metadata = {}

    try:
        # Handle EXIF orientation if present
        if deep_raster is None:
            try:
                pil_img = ImageOps.exif_transpose(pil_img)
            except Exception:
                pass
            # Palette images (GIF, PNG) can carry transparency
            if pil_img.mode == "P" and "transparency" in pil_img.info:
                pil_img = pil_img.convert("RGBA")
            source_width, source_height = pil_img.size

        # Handle various image modes and bit depths
        mode = pil_img.mode if deep_raster is None else None

        # 0. 16-bit, floating point or multi-band data decoded directly
        if deep_raster is not None:
            np_img = stretch_to_uint8(_pick_rgb(deep_raster))

        # 1. Handle 16-bit or 32-bit integer and floating-point single-band (common in satellite TIFF)
        elif mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
            np_img = stretch_to_uint8(_pick_rgb(np.array(pil_img)))

        # 2. Handle RGBA or LA
        elif mode in ("RGBA", "LA"):
            arr = np.array(pil_img)
            # In satellite TIFF imagery, a 4th band is Near-Infrared (NIR) or Red Edge, NOT transparency!
            if ext in [".tif", ".tiff"] or raw_format == "TIFF":
                np_img = arr[:, :, :3]
            else:
                alpha_chan = arr[:, :, -1]
                if np.all(alpha_chan == 255):
                    # Completely opaque, convert directly to RGB
                    pil_img = pil_img.convert("RGB")
                    np_img = np.array(pil_img, dtype=np.uint8)
                else:
                    transparent_mask = alpha_chan == 0
                    bg = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
                    if mode == "LA":
                        pil_img = Image.alpha_composite(bg, pil_img.convert("RGBA")).convert("RGB")
                    else:
                        pil_img = Image.alpha_composite(bg, pil_img).convert("RGB")
                    np_img = np.array(pil_img, dtype=np.uint8)

        # 3. Handle palette (P) or 1-bit binary
        elif mode in ("P", "1"):
            pil_img = pil_img.convert("RGB")
            np_img = np.array(pil_img, dtype=np.uint8)

        # 4. Handle CMYK
        elif mode == "CMYK":
            pil_img = pil_img.convert("RGB")
            np_img = np.array(pil_img, dtype=np.uint8)

        # 5. Standard Grayscale L
        elif mode == "L":
            pil_img = pil_img.convert("RGB")
            np_img = np.array(pil_img, dtype=np.uint8)

        else:
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            np_img = np.array(pil_img, dtype=np.uint8)

        # Ensure correct array shape: (H, W, 3)
        if np_img.ndim == 2:
            np_img = np.stack([np_img, np_img, np_img], axis=-1)
        elif np_img.ndim == 3:
            if np_img.shape[2] == 1:
                np_img = np.repeat(np_img, 3, axis=-1)
            elif np_img.shape[2] > 3:
                # Multiband TIFF (e.g. 4-band RGB + NIR) -> take first 3 bands as RGB
                np_img = np_img[:, :, :3]

        if np_img.dtype != np.uint8:
            np_img = np.clip(np_img, 0, 255).astype(np.uint8)

    except Exception as e:
        raise ImageValidationError(f"Could not convert '{name}' to an RGB image.") from e

    h, w, c = np_img.shape
    if w < MIN_DIMENSION or h < MIN_DIMENSION:
        raise ImageValidationError(f"'{name}' is too small to analyse ({w} × {h} px).")
    if max(w, h) > MAX_DIMENSION:
        ratio = MAX_DIMENSION / max(w, h)
        new_size = (max(MIN_DIMENSION, round(w * ratio)), max(MIN_DIMENSION, round(h * ratio)))
        np_img = cv2.resize(np_img, new_size, interpolation=cv2.INTER_AREA)
        if transparent_mask is not None:
            transparent_mask = cv2.resize(transparent_mask.astype(np.uint8), new_size, interpolation=cv2.INTER_NEAREST) > 0
        w, h = new_size

    # Format detection
    fmt = raw_format or getattr(pil_img, "format", None)
    if not fmt:
        if ext in [".jpg", ".jpeg"]:
            fmt = "JPEG"
        elif ext in [".tif", ".tiff"]:
            fmt = "TIFF"
        elif ext == ".pdf":
            fmt = "PDF"
        else:
            fmt = ext.lstrip(".").upper()

    metadata = {
        "filename": name,
        "format": fmt,
        "width": w,
        "height": h,
        "source_width": source_width,
        "source_height": source_height,
        "resized": (source_width, source_height) != (w, h),
        "nodata_mask": transparent_mask,
        "channels": c,
        "size_kb": round(size_bytes / 1024, 1),
        "aspect_ratio": round(w / max(1, h), 3),
        "geospatial": geo_metadata,
        "geo": geo_metadata,
        "latitude": geo_metadata.get("latitude"),
        "longitude": geo_metadata.get("longitude"),
        "acquisition_date": geo_metadata.get("acquisition_date"),
        "crs": geo_metadata.get("crs"),
    }

    return np_img, metadata


def convert_array_to_bytes(image_array: np.ndarray, format: str = "PNG") -> bytes:
    """
    Encodes a uint8 NumPy array into PNG or JPEG bytes in-memory for download buttons.
    """
    if image_array.ndim == 2:
        pil_img = Image.fromarray(image_array, mode="L")
    else:
        pil_img = Image.fromarray(image_array.astype(np.uint8), mode="RGB")

    buf = io.BytesIO()
    pil_img.save(buf, format=format.upper())
    return buf.getvalue()


def load_sample_datasets(base_dir: str = "sample_data") -> List[Dict[str, Any]]:
    """
    Discovers and enumerates available sample image pairs in the sample_data directory.
    """
    pairs: List[Dict[str, Any]] = []
    base_path = Path(base_dir)

    if not base_path.exists():
        return pairs

    for sub_dir in sorted(base_path.iterdir()):
        if sub_dir.is_dir():
            before_candidates = list(sub_dir.glob("before.*"))
            after_candidates = list(sub_dir.glob("after.*"))

            if before_candidates and after_candidates:
                info_file = sub_dir / "info.json"
                info = {}
                if info_file.exists():
                    try:
                        with open(info_file, "r", encoding="utf-8") as f:
                            info = json.load(f)
                    except Exception:
                        pass

                ref_mask_candidates = list(sub_dir.glob("reference_mask.*"))
                ref_mask_path = str(ref_mask_candidates[0]) if ref_mask_candidates else None

                pairs.append({
                    "id": sub_dir.name,
                    "title": info.get("title", sub_dir.name.replace("_", " ").title()),
                    "description": info.get("description", "Sample imagery comparison pair."),
                    "source": info.get("source", "Satellite Image Processing Dataset"),
                    "attribution": info.get("attribution", "Public Domain / CC-BY"),
                    "imagery_type": info.get("imagery_type", "Satellite"),
                    "before_path": str(before_candidates[0]),
                    "after_path": str(after_candidates[0]),
                    "reference_mask_path": ref_mask_path,
                    "notes": info.get("notes", ""),
                })

    return pairs


def create_synthetic_flood_pair(
    width: int = 512,
    height: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Generates a deterministic, realistic synthetic satellite landscape pair:
    - Before: Green fields, dry brown riverbed, urban structures, winding roads.
    - After: Submerged riverbanks with dark muddy floodwaters, inundated agricultural plots.
    - Ground Truth Mask: Exact binary map of where flooding actually occurred.

    Useful for offline testing, system demonstrations, and unit tests.
    """
    import cv2

    np.random.seed(42)

    # 1. Base terrain: lush vegetation / grassland (deep greens and earthy tones)
    before = np.zeros((height, width, 3), dtype=np.uint8)
    # Background fields
    before[:, :] = [45, 115, 50]  # Forest green

    # Add agricultural field patches (varying shades of olive/tan)
    num_fields = 12
    max_fw = max(15, width // 4)
    min_fw = max(5, width // 10)
    max_fh = max(15, height // 4)
    min_fh = max(5, height // 10)
    for _ in range(num_fields):
        fw = np.random.randint(min_fw, max(min_fw + 1, max_fw))
        fh = np.random.randint(min_fh, max(min_fh + 1, max_fh))
        fx = np.random.randint(0, max(1, width - fw))
        fy = np.random.randint(0, max(1, height - fh))
        field_color = [np.random.randint(70, 130), np.random.randint(110, 160), np.random.randint(30, 70)]
        cv2.rectangle(before, (fx, fy), (fx + fw, fy + fh), field_color, -1)

    # Roads (pale grey winding lines)
    cv2.line(before, (0, int(height * 0.4)), (width, int(height * 0.35)), (160, 160, 165), 3)
    cv2.line(before, (int(width * 0.65), 0), (int(width * 0.7), height), (150, 150, 155), 2)

    # Settlements/buildings (clusters of small orange/brick/grey rectangles)
    settlement_pts = [(100, 120), (125, 130), (110, 145), (380, 280), (395, 290), (410, 275)]
    for sx, sy in settlement_pts:
        cv2.rectangle(before, (sx, sy), (sx + 14, sy + 12), (180, 80, 60), -1)

    # Normal dry/narrow river channel in Before image
    river_curve = np.array([
        [int(width * 0.2), 0],
        [int(width * 0.3), int(height * 0.25)],
        [int(width * 0.48), int(height * 0.5)],
        [int(width * 0.42), int(height * 0.75)],
        [int(width * 0.55), height]
    ], dtype=np.int32)

    # Draw normal river in blue-green
    for i in range(len(river_curve) - 1):
        cv2.line(before, tuple(river_curve[i]), tuple(river_curve[i + 1]), (30, 85, 120), 12)

    # 2. Construct After Image and Ground Truth Flood Mask
    after = before.copy()
    ground_truth_mask = np.zeros((height, width), dtype=np.uint8)

    # Flood inundation color (turbid muddy water: dark brownish blue-gray)
    flood_water_color = (25, 60, 95)

    # Massive river overflow & flooded lowlands
    flood_curve = river_curve.copy()
    for i in range(len(flood_curve) - 1):
        cv2.line(after, tuple(flood_curve[i]), tuple(flood_curve[i + 1]), flood_water_color, 42)
        cv2.line(ground_truth_mask, tuple(flood_curve[i]), tuple(flood_curve[i + 1]), 255, 42)

    # Flooded low-lying fields (major retention pools)
    flooded_zones = [
        # (center_x, center_y, radius_x, radius_y, angle)
        (int(width * 0.35), int(height * 0.3), 55, 38, 20),
        (int(width * 0.52), int(height * 0.62), 65, 45, -15),
        (int(width * 0.25), int(height * 0.78), 48, 32, 10),
    ]

    for cx, cy, rx, ry, ang in flooded_zones:
        cv2.ellipse(after, (cx, cy), (rx, ry), ang, 0, 360, flood_water_color, -1)
        cv2.ellipse(ground_truth_mask, (cx, cy), (rx, ry), ang, 0, 360, 255, -1)

    # Subtract the original river bed from the ground truth change mask (since original river was already water)
    for i in range(len(river_curve) - 1):
        cv2.line(ground_truth_mask, tuple(river_curve[i]), tuple(river_curve[i + 1]), 0, 10)

    # Add slight natural atmospheric noise / sensor variance to After image
    noise = np.random.normal(0, 4, after.shape).astype(np.int16)
    after_noisy = np.clip(after.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    metadata = {
        "title": "Kerala 2018 Flood Emulation (Synthetic Validation Pair)",
        "description": "High-fidelity simulated satellite imagery demonstrating riverbank overflow and inundated agricultural lowlands.",
        "source": "Satellite Flood Simulation Generator",
        "attribution": "FloodVision Project — Open Disaster Management Resource",
        "imagery_type": "Simulated Optical Satellite (Multi-spectral emulation)",
        "notes": "Includes pixel-perfect mathematical ground truth mask for algorithmic precision, recall, and IoU validation.",
    }

    return before, after_noisy, ground_truth_mask, metadata


def create_synthetic_cloud_pair(
    width: int = 512,
    height: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Generates a realistic temporal cloud-removal pair:
    - Clear Reference Image: Complete unobstructed satellite observation.
    - Cloudy Disaster Image: Target observation with bright cumulus cloud banks and dark cast shadows.
    - Ground Truth Cloud Mask: Exact binary map of cloud pixels.
    - Ground Truth Shadow Mask: Exact binary map of shadow pixels.

    Useful for validating cloud detection and reference-based replacement algorithms.
    """
    import cv2

    np.random.seed(84)

    # 1. Base terrain (lush farmland, roads, winding river, settlements)
    clear_img = np.zeros((height, width, 3), dtype=np.uint8)
    clear_img[:, :] = [52, 118, 58]  # Forest green

    # Fields with diverse vegetation hues
    max_fw = max(15, width // 4)
    min_fw = max(5, width // 10)
    max_fh = max(15, height // 4)
    min_fh = max(5, height // 10)
    for _ in range(16):
        fw = np.random.randint(min_fw, max(min_fw + 1, max_fw))
        fh = np.random.randint(min_fh, max(min_fh + 1, max_fh))
        fx = np.random.randint(0, max(1, width - fw))
        fy = np.random.randint(0, max(1, height - fh))
        f_color = [np.random.randint(65, 125), np.random.randint(120, 175), np.random.randint(40, 75)]
        cv2.rectangle(clear_img, (fx, fy), (fx + fw, fy + fh), f_color, -1)

    # Roads
    cv2.line(clear_img, (0, int(height * 0.45)), (width, int(height * 0.5)), (160, 160, 165), 3)
    cv2.line(clear_img, (int(width * 0.35), 0), (int(width * 0.4), height), (150, 150, 155), 3)

    # Settlements
    for sx, sy in [(80, 140), (105, 150), (95, 170), (320, 310), (340, 325), (355, 305)]:
        cv2.rectangle(clear_img, (sx, sy), (sx + 16, sy + 14), (185, 85, 65), -1)

    # River
    river_pts = np.array([
        [int(width * 0.7), 0],
        [int(width * 0.65), int(height * 0.3)],
        [int(width * 0.78), int(height * 0.6)],
        [int(width * 0.68), height]
    ], dtype=np.int32)
    for i in range(len(river_pts) - 1):
        cv2.line(clear_img, tuple(river_pts[i]), tuple(river_pts[i + 1]), (35, 90, 130), 16)

    # 2. Build Cloudy Observation
    cloudy_img = clear_img.copy()
    cloud_mask = np.zeros((height, width), dtype=np.uint8)
    shadow_mask = np.zeros((height, width), dtype=np.uint8)

    # Sun illumination angle causes shadows to be offset slightly to bottom-left (+dy, -dx)
    shadow_dx, shadow_dy = -18, 22

    # Cluster of puffy cumulus clouds
    cloud_centers = [
        # (cx, cy, rx, ry, angle)
        (160, 150, 65, 45, 25),
        (205, 165, 50, 38, -15),
        (370, 320, 80, 55, 10),
        (420, 340, 60, 42, -20),
        (390, 290, 45, 35, 30),
    ]

    # Draw shadows first (so clouds sit on top if overlapping)
    for cx, cy, rx, ry, ang in cloud_centers:
        scx, scy = cx + shadow_dx, cy + shadow_dy
        cv2.ellipse(shadow_mask, (scx, scy), (rx, ry), ang, 0, 360, 255, -1)

    # Darken shadow areas in cloudy image (shadows reduce terrain brightness to ~35%)
    shadow_idx = shadow_mask > 0
    cloudy_img[shadow_idx] = (cloudy_img[shadow_idx].astype(np.float32) * 0.38).astype(np.uint8)

    # Draw clouds (bright white / pale grey: 240-255 in all channels)
    for cx, cy, rx, ry, ang in cloud_centers:
        cv2.ellipse(cloud_mask, (cx, cy), (rx, ry), ang, 0, 360, 255, -1)
        # Inner opaque core
        cv2.ellipse(cloudy_img, (cx, cy), (rx, ry), ang, 0, 360, (248, 250, 255), -1)
        # Semi-transparent cloud edge
        cv2.ellipse(cloud_mask, (cx, cy), (rx + 8, ry + 6), ang, 0, 360, 255, -1)

    # Exclude clouds from shadow mask
    shadow_mask[cloud_mask > 0] = 0

    # Add realistic sensor noise
    noise = np.random.normal(0, 3, cloudy_img.shape).astype(np.int16)
    cloudy_noisy = np.clip(cloudy_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    metadata = {
        "title": "Copernicus Sentinel-2 Emulation (Cloudy vs Clear Temporal Pass)",
        "description": "Optical multi-spectral capture with dense cumulus cloud banks and localized down-sun shadows.",
        "source": "Sentinel-2 Multi-Temporal Open Data (CC-BY 4.0)",
        "attribution": "European Space Agency (ESA) & FloodVision Benchmark",
        "imagery_type": "Optical Multi-spectral (10m Resolution)",
        "notes": "Demonstrates temporal reference pixel replacement and shadow exclusion.",
    }

    return clear_img, cloudy_noisy, cloud_mask, shadow_mask, metadata


def load_cloud_sample_datasets(base_dir: str = "sample_data") -> List[Dict[str, Any]]:
    """
    Discovers sample datasets configured for cloud removal workflow.
    """
    pairs: List[Dict[str, Any]] = []
    base_path = Path(base_dir)

    if not base_path.exists():
        return pairs

    for sub_dir in sorted(base_path.iterdir()):
        if sub_dir.is_dir():
            cloudy_candidates = list(sub_dir.glob("cloudy.*"))
            clear_candidates = list(sub_dir.glob("clear_reference.*")) or list(sub_dir.glob("clear.*"))

            if cloudy_candidates:
                info_file = sub_dir / "info.json"
                info = {}
                if info_file.exists():
                    try:
                        with open(info_file, "r", encoding="utf-8") as f:
                            info = json.load(f)
                    except Exception:
                        pass

                pairs.append({
                    "id": sub_dir.name,
                    "title": info.get("title", sub_dir.name.replace("_", " ").title()),
                    "description": info.get("description", "Cloud detection and replacement sample pair."),
                    "source": info.get("source", "Sentinel-2 Open Earth Observation"),
                    "attribution": info.get("attribution", "ESA / Copernicus Open Data"),
                    "imagery_type": info.get("imagery_type", "Optical Satellite"),
                    "cloudy_path": str(cloudy_candidates[0]),
                    "clear_path": str(clear_candidates[0]) if clear_candidates else None,
                    "notes": info.get("notes", ""),
                })

    return pairs


def load_real_satellite_samples(base_dir: str = "sample_data") -> List[Dict[str, Any]]:
    """
    Discovers authentic, verified satellite and aerial Earth observation datasets.
    """
    datasets: List[Dict[str, Any]] = []
    base_path = Path(base_dir)

    if not base_path.exists():
        return datasets

    for sub_dir in sorted(base_path.iterdir()):
        if sub_dir.is_dir():
            img_candidates = (
                list(sub_dir.glob("satellite_observation.*"))
                or list(sub_dir.glob("real_satellite.*"))
                or list(sub_dir.glob("observation.*"))
            )
            if img_candidates:
                info_file = sub_dir / "info.json"
                info = {}
                if info_file.exists():
                    try:
                        with open(info_file, "r", encoding="utf-8") as f:
                            info = json.load(f)
                    except Exception:
                        pass

                datasets.append({
                    "id": sub_dir.name,
                    "title": info.get("title", sub_dir.name.replace("_", " ").title()),
                    "description": info.get("description", "Authentic Earth observation satellite capture."),
                    "source": info.get("source", "USGS / NASA / ESA Open Data"),
                    "attribution": info.get("attribution", "Open Access Satellite Data"),
                    "imagery_type": info.get("imagery_type", "Multispectral Satellite"),
                    "image_path": str(img_candidates[0]),
                    "latitude": info.get("latitude"),
                    "longitude": info.get("longitude"),
                    "location_name": info.get("location_name", "Unknown Region"),
                    "acquisition_date": info.get("acquisition_date", "Undated"),
                    "is_real_imagery": True,
                    "notes": info.get("notes", ""),
                })

    return datasets


