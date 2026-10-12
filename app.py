"""
Streamlit inference app for the SN7 building segmentation model.

Upload a trained checkpoint (.pt from train_sn7_unet.py) and one or more
GeoTIFF image tiles.

  * One image  -> predicted building mask, overlay, building count (connected-
                  component labeling) and, with an optional ground-truth mask,
                  an IoU score and side-by-side comparison.

  * Many images (e.g. all 24 monthly mosaics of one AOI) -> the app orders them
                  chronologically (date parsed from the filename, e.g.
                  global_monthly_2018_01_mosaic_..., or from TIFF tags), runs the
                  model on every frame, and builds an animated GIF of the
                  predicted building footprints developing over time, plus
                  building-count / building-pixel-% curves per month.

Handles images larger than the model's training tile size (256x256) by
tiling the input, running inference per-tile, and stitching the predictions
back together -- so you can run this on a full 1024x1024 mosaic, not just
pre-cut 256x256 tiles.

Run with:
    streamlit run app.py
"""

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

import streamlit as st
from streamlit.errors import StreamlitAPIException


# ---------------------------------------------------------------------------
# Model architecture -- MUST match train_sn7_unet.py exactly, since we're
# loading a state_dict that was trained there. If you change the training
# script's model, mirror the change here too.
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SmallUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_ch=32):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.enc4 = ConvBlock(base_ch * 4, base_ch * 8)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base_ch * 8, base_ch * 16)

        self.up4 = nn.ConvTranspose2d(base_ch * 16, base_ch * 8, 2, stride=2)
        self.dec4 = ConvBlock(base_ch * 16, base_ch * 8)
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)

        self.out_conv = nn.Conv2d(base_ch, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out_conv(d1)


# ---------------------------------------------------------------------------
# Core inference logic -- pure functions, no Streamlit calls, so this half
# of the file is unit-testable standalone without spinning up the UI.
# ---------------------------------------------------------------------------

def load_model(weights_bytes: bytes, base_ch: int = 32, device: str = "cpu") -> SmallUNet:
    model = SmallUNet(in_channels=3, out_channels=1, base_ch=base_ch)
    state_dict = torch.load(io.BytesIO(weights_bytes), map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def read_tif_bands(file_bytes: bytes) -> tuple[np.ndarray, dict]:
    """Reads a GeoTIFF from raw bytes. Returns (bands array (C,H,W), rasterio profile dict)."""
    with rasterio.MemoryFile(file_bytes) as memfile:
        with memfile.open() as src:
            arr = src.read()
            profile = src.profile
    return arr, profile


def pad_to_multiple(arr: np.ndarray, tile_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    """arr: (C,H,W). Pads H,W up to the next multiple of tile_size (reflect padding,
    so edge tiles aren't dominated by artificial zeros). Returns (padded_arr, (orig_h, orig_w))."""
    c, h, w = arr.shape
    pad_h = (tile_size - h % tile_size) % tile_size
    pad_w = (tile_size - w % tile_size) % tile_size
    padded = np.pad(arr, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    return padded, (h, w)


def predict_mask(model: SmallUNet, img_bands: np.ndarray, tile_size: int = 256,
                  device: str = "cpu", progress_cb=None) -> tuple[np.ndarray, np.ndarray]:
    """img_bands: (bands,H,W) uint8, at least 3 bands (RGB assumed first three,
    matching training which dropped the alpha/nodata band).

    Tiles the image into tile_size x tile_size windows (padding the last row/col
    of tiles if the image isn't an exact multiple), runs the model per tile, and
    stitches the predicted probability map back to the original image size.

    progress_cb(done_tiles, total_tiles), if given, is called after every tile.

    Returns (binary_mask uint8 (H,W), probability_map float32 (H,W)).
    """
    rgb = img_bands[:3].astype(np.float32) / 255.0
    padded, (orig_h, orig_w) = pad_to_multiple(rgb, tile_size)
    _, ph, pw = padded.shape

    prob_map = np.zeros((ph, pw), dtype=np.float32)
    total_tiles = (ph // tile_size) * (pw // tile_size)
    done_tiles = 0

    with torch.no_grad():
        for row in range(0, ph, tile_size):
            for col in range(0, pw, tile_size):
                tile = padded[:, row:row + tile_size, col:col + tile_size]
                tile_t = torch.from_numpy(tile).unsqueeze(0).to(device)
                logits = model(tile_t)
                probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
                prob_map[row:row + tile_size, col:col + tile_size] = probs
                done_tiles += 1
                if progress_cb:
                    progress_cb(done_tiles, total_tiles)

    prob_map = prob_map[:orig_h, :orig_w]
    binary_mask = (prob_map > 0.5).astype(np.uint8)
    return binary_mask, prob_map


def count_buildings(binary_mask: np.ndarray, min_pixel_area: int = 15) -> tuple[int, np.ndarray]:
    """Connected-component count of distinct building blobs, filtering out
    specks smaller than min_pixel_area (noise, not real buildings)."""
    labeled, num_features = ndi.label(binary_mask)
    if num_features == 0:
        return 0, labeled
    sizes = ndi.sum(binary_mask, labeled, range(1, num_features + 1))
    valid = sizes >= min_pixel_area
    return int(valid.sum()), labeled


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return 1.0 if union == 0 else float(intersection) / float(union)


def rgb_for_display(img_bands: np.ndarray) -> np.ndarray:
    return np.transpose(img_bands[:3], (1, 2, 0)).astype(np.uint8)


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color=(255, 60, 60), alpha: float = 0.45) -> np.ndarray:
    overlay = rgb.copy().astype(np.float32)
    mask_bool = mask.astype(bool)
    for c in range(3):
        overlay[..., c] = np.where(mask_bool, overlay[..., c] * (1 - alpha) + color[c] * alpha, overlay[..., c])
    return overlay.astype(np.uint8)


def mask_to_geotiff_bytes(mask: np.ndarray, profile: dict) -> bytes:
    """Packages a predicted mask as a proper single-band GeoTIFF, preserving the
    original image's georeferencing, so the download is usable in GIS tools too."""
    out_profile = profile.copy()
    out_profile.update(count=1, dtype="uint8", compress="lzw",
                       height=mask.shape[0], width=mask.shape[1])
    with rasterio.MemoryFile() as memfile:
        with memfile.open(**out_profile) as dst:
            dst.write(mask.astype("uint8"), 1)
        return memfile.read()


def get_pixel_area_m2(profile: dict):
    """Reads the real ground pixel size from the raster's own geotransform + CRS,
    rather than assuming SN7's nominal 4m -- edge-of-mosaic or reprojected tiles
    can differ slightly. Returns pixel area in square meters, or None if the
    CRS isn't in meters (e.g. an unprojected lat/lon raster) and can't be
    interpreted directly as a ground distance.
    """
    crs = profile.get("crs")
    transform = profile.get("transform")
    if crs is None or transform is None:
        return None
    if crs.is_geographic:
        # transform units would be degrees, not meters -- can't give a straight
        # meters-per-pixel answer without reprojecting, so bail out cleanly
        return None
    pixel_w = abs(transform.a)
    pixel_h = abs(transform.e)
    return pixel_w * pixel_h


def extract_activations(model: SmallUNet, rgb_image: np.ndarray, device: str = "cpu") -> dict:
    """Runs a forward pass on a 256x256 patch of the image to extract feature maps via hooks."""
    activations = {}
    
    def get_activation(name):
        def hook(module, input, output):
            activations[name] = output.detach().cpu()
        return hook

    # Register hooks on the most interesting parts of the SmallUNet
    handles = [
        model.enc1.register_forward_hook(get_activation('1. Early Encoder (Finds Edges)')),
        model.bottleneck.register_forward_hook(get_activation('2. Bottleneck (Abstract Context)')),
        model.dec1.register_forward_hook(get_activation('3. Late Decoder (Precise Outlines)'))
    ]

    # Grab a single 256x256 tile to visualize (to keep memory usage low)
    # rgb_image is (H,W,3) uint8 from the display array
    tile_np = rgb_image[:256, :256, :].astype(np.float32) / 255.0
    tile_t = torch.from_numpy(tile_np).permute(2, 0, 1).unsqueeze(0).to(device)

    # Run the forward pass to trigger the hooks
    with torch.no_grad():
        _ = model(tile_t)

    # Clean up hooks so they don't slow down normal inference later
    for h in handles:
        h.remove()

    return activations


# ---------------------------------------------------------------------------
# Time-lapse helpers -- also pure functions (no Streamlit calls), so they can
# be unit-tested without spinning up the UI.
# ---------------------------------------------------------------------------

ORDER_AUTO = "Auto (date in filename or TIFF tags)"
ORDER_NAME = "Filename (A→Z)"
ORDER_UPLOAD = "Upload order"

MODE_FILL = "Filled overlay on imagery"
MODE_OUTLINE = "Outlines on imagery"
MODE_MASK = "Mask only (black & white)"
MODE_SIDE = "Side by side (imagery | overlay)"
RENDER_MODES = [MODE_FILL, MODE_OUTLINE, MODE_MASK, MODE_SIDE]

BUILDING_COLOR = (255, 60, 60)   # predicted building pixels
NEW_COLOR = (60, 255, 120)       # pixels predicted as building for the first time

# SN7 filenames look like: global_monthly_2018_01_mosaic_L15-0506E-1204N_2027_3374_13.tif
_MONTHLY_RE = re.compile(r"monthly[_-](\d{4})[_-](\d{2})")
_GENERIC_DATE_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})[_\-.]?(0[1-9]|1[0-2])(?!\d)")
_AOI_RE = re.compile(r"(L\d+-\d{4}[EW]-\d{4}[NS]_\d+_\d+_\d+)")
_TAG_DATE_RE = re.compile(r"((?:19|20)\d{2})[:\-/](0[1-9]|1[0-2])")
_DATE_TAG_KEYS = ("TIFFTAG_DATETIME", "ACQUISITIONDATETIME", "ACQUISITION_DATE", "DATETIME", "DATE")

# Pillow renamed these constants in 9.1; look them up in a way that works on both.
_Resampling = getattr(Image, "Resampling", Image)
_Quantize = getattr(Image, "Quantize", Image)


def read_tif_profile(file_bytes: bytes) -> dict:
    """Reads only the raster metadata (CRS, transform, size...) -- no pixel data."""
    with rasterio.MemoryFile(file_bytes) as memfile:
        with memfile.open() as src:
            return src.profile


def read_tif_with_meta(file_bytes: bytes):
    """Returns (bands array (C,H,W), profile dict, dataset-level tags dict)."""
    with rasterio.MemoryFile(file_bytes) as memfile:
        with memfile.open() as src:
            return src.read(), src.profile, dict(src.tags())


def parse_frame_date(filename: str, tags=None):
    """Works out when a frame was captured. Tries the filename first (SN7's
    'monthly_YYYY_MM' pattern, then any YYYY_MM / YYYYMM), then date-like TIFF
    tags. Returns (sort_key (year, month) or None, 'YYYY-MM' label or None,
    human-readable source)."""
    m = _MONTHLY_RE.search(filename) or _GENERIC_DATE_RE.search(filename)
    if m:
        year, month = int(m.group(1)), int(m.group(2))
        if 1 <= month <= 12:
            return (year, month), f"{year}-{month:02d}", "filename"

    tags = tags or {}
    for key in _DATE_TAG_KEYS:
        val = tags.get(key)
        if val:
            m2 = _TAG_DATE_RE.search(str(val))
            if m2:
                year, month = int(m2.group(1)), int(m2.group(2))
                return (year, month), f"{year}-{month:02d}", f"TIFF tag {key}"

    return None, None, "not found"


def load_frames(files):
    """files: list of (filename, raw bytes). Reads every GeoTIFF and parses its
    date / AOI id. Raises ValueError (naming the file) if one can't be used."""
    frames = []
    for idx, (name, data) in enumerate(files):
        try:
            bands, profile, tags = read_tif_with_meta(data)
        except Exception as e:
            raise ValueError(f"Could not read '{name}' as a GeoTIFF: {e}") from e
        if bands.shape[0] < 3:
            raise ValueError(f"'{name}' has only {bands.shape[0]} band(s); need at least 3 (RGB).")

        sort_key, date_label, source = parse_frame_date(name, tags)
        aoi = _AOI_RE.search(name)
        frames.append({
            "name": name,
            "upload_idx": idx,
            "bands": bands,
            "profile": profile,
            "sort_key": sort_key,
            "date_label": date_label,
            "date_source": source,
            "aoi": aoi.group(1) if aoi else None,
        })
    return frames


def order_frames(frames, order_mode: str):
    """Sorts frames and assigns each a display 'label'. Returns (ordered, notes)
    where notes are human-readable warnings worth showing the user."""
    notes = []

    if order_mode == ORDER_UPLOAD:
        ordered = sorted(frames, key=lambda f: f["upload_idx"])
    elif order_mode == ORDER_NAME:
        ordered = sorted(frames, key=lambda f: f["name"])
    else:
        undated = [f["name"] for f in frames if f["sort_key"] is None]
        if undated and len(frames) > 1:
            shown = ", ".join(undated[:3]) + (" ..." if len(undated) > 3 else "")
            notes.append(
                f"Couldn't read a date for {len(undated)} of {len(frames)} files ({shown}), "
                f"so all frames were ordered by filename instead. Rename the files to include "
                f"YYYY_MM, or pick an explicit ordering in the sidebar."
            )
            ordered = sorted(frames, key=lambda f: f["name"])
        else:
            ordered = sorted(frames, key=lambda f: (f["sort_key"] or (0, 0), f["name"]))
            labels = [f["date_label"] for f in ordered]
            dupes = sorted({l for l in labels if l and labels.count(l) > 1})
            if dupes:
                notes.append(
                    f"More than one file shares the same date ({', '.join(dupes)}); "
                    f"they appear back-to-back in the GIF."
                )

    width = len(str(len(ordered)))
    for i, f in enumerate(ordered):
        f["label"] = f["date_label"] or f"frame {i + 1:0{width}d}"
    return ordered, notes


def crop_to_common_size(frames):
    """Crops every frame to the smallest height/width in the set (top-left
    aligned) so frames can be stacked into one animation. SN7 mosaics of the
    same AOI can differ by a pixel or two. Returns a note string, or None."""
    sizes = [(f["bands"].shape[1], f["bands"].shape[2]) for f in frames]
    if len(set(sizes)) <= 1:
        return None
    min_h = min(s[0] for s in sizes)
    min_w = min(s[1] for s in sizes)
    for f in frames:
        f["bands"] = f["bands"][:, :min_h, :min_w]
    return (
        f"Images differ in size ({len(set(sizes))} different sizes, e.g. "
        f"{sizes[0][0]}×{sizes[0][1]} vs {max(sizes)[0]}×{max(sizes)[1]}); all frames were cropped to the "
        f"common {min_h}×{min_w} area (top-left aligned)."
    )


def prepare_frames(files, order_mode: str = ORDER_AUTO):
    """Read -> order -> crop to a common size. Returns (frames, notes)."""
    frames = load_frames(files)
    ordered, notes = order_frames(frames, order_mode)

    aois = sorted({f["aoi"] for f in ordered if f["aoi"]})
    if len(aois) > 1:
        notes.append(
            f"These files come from {len(aois)} different AOIs ({', '.join(aois[:3])}"
            f"{' ...' if len(aois) > 3 else ''}). A time-lapse across different locations "
            f"won't show development of one place."
        )

    crop_note = crop_to_common_size(ordered)
    if crop_note:
        notes.append(crop_note)
    return ordered, notes


def predict_frames(model, frames, device: str = "cpu", ignore_nodata: bool = True, progress_cb=None):
    """Runs the model on every frame (in place). Each frame dict gains 'rgb'
    (H,W,3 uint8), 'alpha' (H,W or None) and 'mask' (H,W uint8); the raw
    'bands' array is dropped afterwards to keep memory down.

    ignore_nodata: zero out predictions wherever the alpha band is 0 (the
    cloud/nodata flag in SN7 mosaics), so black edges can't produce phantom
    buildings."""
    n = len(frames)
    for i, fr in enumerate(frames):
        def tile_cb(done, total, i=i, fr=fr):
            if progress_cb:
                progress_cb((i + done / total) / n, f"Frame {i + 1}/{n} — {fr['label']}")

        bands = fr["bands"]
        mask, _ = predict_mask(model, bands, tile_size=256, device=device, progress_cb=tile_cb)

        alpha = bands[3] if bands.shape[0] >= 4 else None
        if ignore_nodata and alpha is not None:
            mask = mask * (alpha > 0).astype(np.uint8)

        fr["rgb"] = rgb_for_display(bands)
        fr["alpha"] = alpha
        fr["mask"] = mask
        fr.pop("bands", None)

    if progress_cb:
        progress_cb(1.0, "Done")
    return frames


def clean_mask(mask: np.ndarray, min_pixel_area: int):
    """Drops connected blobs smaller than min_pixel_area. Returns (cleaned mask,
    number of surviving blobs). One labeling pass serves both the visual and the
    count, so the two always agree."""
    labeled, n = ndi.label(mask)
    if n == 0:
        return mask.astype(np.uint8).copy(), 0
    sizes = np.bincount(labeled.ravel(), minlength=n + 1)
    keep = sizes >= min_pixel_area
    keep[0] = False  # background is never a building
    return keep[labeled].astype(np.uint8), int(keep.sum())


def first_appearances(masks, tolerance: int = 2):
    """For each frame, the pixels predicted as building for the *first time* in
    the series. Compared against the union of all earlier frames (dilated by
    `tolerance` px, so small boundary jitter between months doesn't count as
    'new'). Frame 0 has none by definition. Using the running union rather than
    just the previous month keeps a cloud-covered month from making every
    building behind it look newly built the month after."""
    seen = None
    out = []
    for m in masks:
        mb = m.astype(bool)
        if seen is None:
            out.append(np.zeros(mb.shape, dtype=np.uint8))
            seen = mb.copy()
        else:
            near_seen = ndi.binary_dilation(seen, iterations=tolerance) if tolerance > 0 else seen
            out.append((mb & ~near_seen).astype(np.uint8))
            seen |= mb
    return out


def edge_of(mask: np.ndarray, thickness: int = 2) -> np.ndarray:
    """Boolean outline of the blobs in a mask (visible even after downscaling)."""
    m = mask.astype(bool)
    if not m.any():
        return m
    edge = m & ~ndi.binary_erosion(m)
    if thickness > 1:
        edge = ndi.binary_dilation(edge, iterations=thickness - 1)
    return edge


def render_frame(rgb: np.ndarray, mask: np.ndarray, mode: str, new_mask=None) -> np.ndarray:
    """Draws one animation frame (H,W,3 uint8, or H,2W,3 for side-by-side)."""
    has_new = new_mask is not None and bool(np.any(new_mask))

    if mode == MODE_MASK:
        out = np.zeros_like(rgb)
        out[mask.astype(bool)] = (255, 255, 255)
        if has_new:
            out[new_mask.astype(bool)] = NEW_COLOR
        return out

    if mode == MODE_OUTLINE:
        out = rgb.copy()
        out[edge_of(mask)] = BUILDING_COLOR
        if has_new:
            out[edge_of(new_mask)] = NEW_COLOR
        return out

    filled = overlay_mask(rgb, mask, color=BUILDING_COLOR, alpha=0.5)
    if has_new:
        filled = overlay_mask(filled, new_mask, color=NEW_COLOR, alpha=0.85)
    if mode == MODE_SIDE:
        return np.concatenate([rgb, filled], axis=1)
    return filled


def _load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no size argument
        return ImageFont.load_default()


def add_banner(img: Image.Image, text: str) -> Image.Image:
    """Stamps a label (e.g. '2018-06 · 1,864 buildings') in the top-left corner."""
    img = img.convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    font = _load_font(max(14, img.width // 26))
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = max(6, img.width // 90)
    draw.rectangle([0, 0, text_w + 2 * pad, text_h + 2 * pad], fill=(0, 0, 0, 175))
    draw.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=(255, 255, 255, 255))
    return img


def build_gif(arrays, labels, duration_ms: int = 600, scale: float = 0.5, smooth: bool = True) -> bytes:
    """Assembles rendered frames into an animated, looping GIF (returned as
    bytes). The last frame is held 3x as long so the end state is readable."""
    resample = _Resampling.LANCZOS if smooth else _Resampling.NEAREST
    pil_frames = []
    for arr, label in zip(arrays, labels):  # `arrays` may be a lazy generator
        im = Image.fromarray(arr)
        if scale != 1.0:
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), resample)
        im = add_banner(im, label)
        # GIF frames get at most 256 colours. Pillow's default adaptive palette lets thousands of
        # background shades crowd out small saturated clusters (e.g. the green first-appearance
        # boxes turn olive on smooth imagery); the octree quantizer keeps them intact.
        pil_frames.append(im.quantize(colors=256, method=_Quantize.FASTOCTREE))

    if not pil_frames:
        raise ValueError("No frames to build a GIF from.")

    durations = [duration_ms] * len(pil_frames)
    durations[-1] = duration_ms * 3

    buf = io.BytesIO()
    pil_frames[0].save(
        buf, format="GIF", save_all=True, append_images=pil_frames[1:],
        duration=durations, loop=0, disposal=2,
    )
    return buf.getvalue()


def masks_zip_bytes(frames, masks) -> bytes:
    """Zips one georeferenced predicted-mask GeoTIFF per frame, numbered in
    chronological order."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, (fr, m) in enumerate(zip(frames, masks), start=1):
            stem = Path(fr["name"]).stem
            zf.writestr(f"{i:02d}_{stem}_predicted_mask.tif", mask_to_geotiff_bytes(m, fr["profile"]))
    return buf.getvalue()


def frames_table(frames, counts, building_pct) -> pd.DataFrame:
    return pd.DataFrame({
        "Order": range(1, len(frames) + 1),
        "Date": [f["label"] for f in frames],
        "Date source": [f["date_source"] for f in frames],
        "File": [f["name"] for f in frames],
        "Buildings": counts,
        "Building pixels (%)": [round(p, 2) for p in building_pct],
    })


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def stretch(fn, *args, **kwargs):
    """Calls a Streamlit element so it fills its container. Newer Streamlit spells
    this width="stretch" (use_container_width is deprecated there); older
    versions only understand use_container_width=True."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except (TypeError, StreamlitAPIException):
        return fn(*args, use_container_width=True, **kwargs)


def legend_text(mode: str, show_new: bool) -> str:
    """Plain-language key for the colours used in the preview and the GIF."""
    base = "White" if mode == MODE_MASK else "Red"
    text = f"**{base}** = predicted building in that month."
    if show_new:
        text += (" **Green** = first predicted in that month (not in any earlier month) -- "
                 "a candidate for new construction, but also what a building the model missed "
                 "earlier looks like.")
    return text


def show_single_frame(frame: dict, min_area: int, gt_file):
    """One image in -> mask, overlay, count, GeoTIFF download, optional GT scoring."""
    rgb, binary_mask = frame["rgb"], frame["mask"]
    count, _ = count_buildings(binary_mask, min_pixel_area=min_area)
    overlay = overlay_mask(rgb, binary_mask)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Input image")
        stretch(st.image, rgb)
    with col2:
        st.subheader("Predicted mask")
        stretch(st.image, (binary_mask * 255).astype(np.uint8), clamp=True)
    with col3:
        st.subheader("Overlay")
        stretch(st.image, overlay)

    st.metric("Predicted building count", count)

    st.download_button(
        "Download predicted mask (GeoTIFF)",
        data=mask_to_geotiff_bytes(binary_mask, frame["profile"]),
        file_name="predicted_mask.tif",
        mime="image/tiff",
    )

    st.divider()
    if st.checkbox("🔍 X-Ray Vision: View Internal U-Net Activations"):
        st.markdown("Visualizing what the neural network 'sees' as the image passes through its layers.")
        
        with st.spinner("Extracting feature maps..."):
            activations = extract_activations(st.session_state.model, frame["rgb"], device=st.session_state.device)
            
            cols = st.columns(len(activations))
            for col, (layer_name, act_tensor) in zip(cols, activations.items()):
                with col:
                    st.write(f"**{layer_name}**")
                    # Average across all feature channels to create a single 2d heat map
                    heat_map = torch.mean(act_tensor.squeeze(0), dim=0).numpy()
                    
                    # Normalize between 0 and 1 for display
                    heat_map = (heat_map - heat_map.min()) / (heat_map.max() - heat_map.min() + 1e-8)
                    
                    # Apply a colormap (viridis) for presentation-friendly visuals
                    colormap = plt.get_cmap('viridis')
                    colored_map = (colormap(heat_map)[:, :, :3] * 255).astype(np.uint8)
                    
                    stretch(st.image, colored_map, clamp=True)
                    st.caption(f"Shape: {act_tensor.shape[1]} channels, {act_tensor.shape[2]}x{act_tensor.shape[3]} pixels")

    if gt_file is not None:
        try:
            gt_bands, _ = read_tif_bands(gt_file.getvalue())
            gt_mask = gt_bands[0]
        except Exception as e:
            st.error(f"Failed to read ground-truth mask: {e}")
            return

        if gt_mask.shape != binary_mask.shape:
            st.warning(
                f"Ground-truth mask shape {gt_mask.shape} doesn't match predicted mask "
                f"shape {binary_mask.shape} -- skipping comparison. Make sure you uploaded "
                f"the matching label for this exact image tile."
            )
        else:
            st.divider()
            st.subheader("Comparison against ground truth")

            iou = compute_iou(binary_mask, gt_mask)
            gt_count, _ = count_buildings(gt_mask, min_pixel_area=min_area)

            gcol1, gcol2, gcol3, gcol4 = st.columns(4)
            with gcol1:
                stretch(st.image, (gt_mask * 255).astype(np.uint8), caption="Ground truth mask", clamp=True)
            with gcol2:
                st.metric("Ground truth building count", gt_count)
            with gcol3:
                st.metric("Predicted count", count, delta=count - gt_count)
            with gcol4:
                st.metric("IoU (pred vs ground truth)", f"{iou:.4f}")


def ensure_clean_masks(result: dict, min_area: int) -> dict:
    """Filters every frame's mask by min_area and works out first-appearance
    masks. Cached on the result dict, so dragging the GIF/preview controls
    doesn't redo it -- only changing the minimum-size slider does."""
    clean = result.get("clean")
    if clean is None or clean["min_area"] != min_area:
        masks, counts = [], []
        for fr in result["frames"]:
            cm, c = clean_mask(fr["mask"], min_area)
            masks.append(cm)
            counts.append(c)
        clean = {
            "min_area": min_area,
            "masks": masks,
            "counts": counts,
            "building_pct": [float(m.mean() * 100) for m in masks],
            "first": first_appearances(masks, tolerance=2),
        }
        result["clean"] = clean
    return clean


def show_timelapse(result: dict, min_area: int):
    """Many images in -> chronological curves, a frame scrubber, and a GIF."""
    frames = result["frames"]
    n = len(frames)

    with st.spinner("Applying minimum-size filter..."):
        clean = ensure_clean_masks(result, min_area)
    masks, counts, pct, first = clean["masks"], clean["counts"], clean["building_pct"], clean["first"]
    table = frames_table(frames, counts, pct)

    m1, m2, m3 = st.columns(3)
    m1.metric("Frames", n)
    m2.metric("Buildings (first → last)", f"{counts[0]:,} → {counts[-1]:,}", delta=counts[-1] - counts[0])
    m3.metric("Building pixels (first → last)", f"{pct[0]:.2f}% → {pct[-1]:.2f}%",
              delta=f"{pct[-1] - pct[0]:+.2f} pp")
    aois = sorted({f["aoi"] for f in frames if f["aoi"]})
    st.caption(f"{frames[0]['label']} → {frames[-1]['label']}" + (f"  ·  AOI {aois[0]}" if len(aois) == 1 else ""))

    with st.expander("Frame order and detected dates", expanded=False):
        stretch(st.dataframe, table, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Predicted buildings per month")
        st.line_chart(pd.Series(counts, index=table["Date"], name="Buildings"))
    with c2:
        st.subheader("Building pixels (% of tile)")
        st.line_chart(pd.Series(pct, index=table["Date"], name="Building pixels (%)"))
    st.caption(
        "A one-month dip usually means a cloud / nodata patch is hiding buildings, not that "
        "they were demolished -- the same pattern the EDA found at 2018-06 and 2019-11."
    )

    st.divider()
    st.subheader("Time-lapse of predicted buildings")

    s1, s2, s3, s4 = st.columns(4)
    mode = s1.selectbox("Style", RENDER_MODES, key="tl_mode")
    show_new = s2.checkbox(
        "Highlight first appearance (green)", value=True, key="tl_new",
        help="Pixels predicted as building for the first time in the series, compared against "
             "all earlier months (not just the previous one).",
    )
    duration = s3.slider("Frame duration (ms)", 100, 2000, 600, 50, key="tl_duration")
    scale = s4.slider("GIF scale", 0.25, 1.0, 0.5, 0.25, key="tl_scale",
                       help="Fraction of the original resolution. 1.0 on 24 full-size frames can be very large.")

    if st.button("Generate GIF", type="primary", key="tl_gif_btn"):
        with st.spinner(f"Rendering {n} frames..."):
            arrays = (
                render_frame(fr["rgb"], cm, mode, nm if show_new else None)
                for fr, cm, nm in zip(frames, masks, first)
            )
            labels = [f"{fr['label']}  ·  {c:,} buildings" for fr, c in zip(frames, counts)]
            gif_bytes = build_gif(arrays, labels, duration_ms=duration, scale=scale, smooth=(mode != MODE_MASK))
        result["gif"] = {
            "bytes": gif_bytes,
            "desc": f"{mode} · {duration} ms/frame · {int(scale * 100)}% scale · min size {min_area} px",
            "legend": legend_text(mode, show_new),
        }

    left, right = st.columns(2)
    with left:
        st.markdown("**Preview** — drag to scrub through the months")
        idx = st.slider("Frame", 1, n, 1, key="tl_preview") - 1
        preview = render_frame(frames[idx]["rgb"], masks[idx], mode, first[idx] if show_new else None)
        stretch(st.image, preview,
                caption=f"{frames[idx]['label']}  ·  {counts[idx]:,} buildings  ·  {frames[idx]['name']}")
        st.caption(legend_text(mode, show_new))
    with right:
        gif = result.get("gif")
        if gif:
            st.markdown("**Generated GIF**")
            st.image(gif["bytes"])
            st.caption(f"{gif['desc']}  ·  {len(gif['bytes']) / 1e6:.1f} MB")
            st.caption(gif["legend"])
            st.download_button("Download GIF", data=gif["bytes"], file_name="building_development.gif", mime="image/gif")
        else:
            st.info("Pick a style above and click **Generate GIF** to build the animation.")

    st.divider()
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download per-month counts (CSV)", data=table.to_csv(index=False).encode("utf-8"),
        file_name="building_counts_over_time.csv", mime="text/csv",
    )
    with d2:
        if st.checkbox("Prepare all predicted masks (ZIP of GeoTIFFs)", key="tl_zip_check"):
            st.download_button(
                "Download masks (ZIP)", data=masks_zip_bytes(frames, masks),
                file_name="predicted_masks.zip", mime="application/zip",
            )


def main():
    st.set_page_config(page_title="SN7 Building Segmentation Inference", layout="wide")
    st.title("SpaceNet 7 Building Segmentation — Inference")
    st.caption(
        "Upload a trained checkpoint (.pt) and one GeoTIFF for a single prediction — or several "
        "(e.g. all 24 monthly mosaics of one AOI) to get a time-lapse GIF of the predicted buildings."
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    with st.sidebar:
        st.header("1. Model")
        base_ch = st.number_input(
            "Model base channel width",
            value=32, step=8, min_value=8,
            help="Must match the --base-ch value used when this checkpoint was trained.",
        )
        weights_file = st.file_uploader("Trained weights (.pt)", type=["pt"])

        st.header("2. Input image(s)")
        image_files = st.file_uploader(
            "GeoTIFF image tile(s) (.tif)", type=["tif", "tiff"], accept_multiple_files=True,
            help="One image = a single prediction. Several images (e.g. the monthly mosaics of one "
                 "AOI) = a time-lapse. Dates are read from filenames like 'monthly_2018_01'.",
        )
        n_files = len(image_files)

        order_mode = ORDER_AUTO
        if n_files > 1:
            order_mode = st.selectbox(
                "Frame order", [ORDER_AUTO, ORDER_NAME, ORDER_UPLOAD],
                help="Auto reads a YYYY_MM date from each filename (or a date tag in the TIFF) "
                     "and sorts chronologically.",
            )

        pixel_area_m2 = None
        if n_files >= 1:
            try:
                pixel_area_m2 = get_pixel_area_m2(read_tif_profile(image_files[0].getvalue()))
                if pixel_area_m2 is not None:
                    st.caption(
                        f"Detected resolution: ~{pixel_area_m2 ** 0.5:.2f} m/pixel "
                        f"→ {pixel_area_m2:.1f} m² per pixel"
                    )
                else:
                    st.caption("Couldn't determine ground resolution from this file's CRS "
                               "(SN7 mosaics are ~4.78 m/pixel).")
            except Exception:
                pixel_area_m2 = None

        mask_file = None
        if n_files == 1:
            st.header("3. Optional ground truth")
            mask_file = st.file_uploader("Ground-truth mask (.tif), optional", type=["tif", "tiff"])

        st.header("4. Settings")
        min_area = st.slider("Minimum building size (pixels) to count", 1, 200, 15)
        if pixel_area_m2 is not None:
            st.caption(f"≈ {min_area * pixel_area_m2:.0f} m² at this image's resolution")
        ignore_nodata = st.checkbox(
            "Ignore nodata pixels (alpha = 0)", value=True,
            help="Removes predictions inside the cloud / nodata patches flagged by the 4th band.",
        )

        run_button = stretch(st.button, "Run inference", type="primary")

    if not weights_file or not image_files:
        st.info("Upload a model checkpoint and at least one image in the sidebar to get started.")
        return

    # Anything that changes the *predictions* goes in the signature. (min_area only
    # changes counting/filtering, which is recomputed live from the stored masks.)
    sig = (
        tuple((f.name, f.size) for f in image_files),
        (weights_file.name, weights_file.size),
        int(base_ch), bool(ignore_nodata), order_mode,
    )

    if run_button:
        try:
            with st.spinner("Loading model..."):
                model = load_model(weights_file.getvalue(), base_ch=base_ch, device=device)
                st.session_state.model = model
                st.session_state.device = device
        except Exception as e:
            st.error(f"Failed to load model weights: {e}\n\nCheck that 'base channel width' matches training.")
            return

        try:
            with st.spinner("Reading and ordering images..."):
                frames, notes = prepare_frames([(f.name, f.getvalue()) for f in image_files], order_mode)
        except ValueError as e:
            st.error(str(e))
            return

        progress = st.progress(0.0, text=f"Running inference on {device}...")

        def on_progress(frac, text):
            progress.progress(min(max(float(frac), 0.0), 1.0), text=text)

        predict_frames(model, frames, device=device, ignore_nodata=ignore_nodata, progress_cb=on_progress)
        progress.empty()
        st.session_state["result"] = {"sig": sig, "frames": frames, "notes": notes}

    result = st.session_state.get("result")
    if result is None:
        st.info("Ready. Click **Run inference** in the sidebar.")
        return

    if result["sig"] != sig:
        st.warning("The uploaded files or model settings changed since the last run -- "
                   "showing the previous results. Click **Run inference** to refresh.")
    for note in result["notes"]:
        st.warning(note)

    if len(result["frames"]) == 1:
        show_single_frame(result["frames"][0], min_area, mask_file)
    else:
        show_timelapse(result, min_area)


if __name__ == "__main__":
    main()
