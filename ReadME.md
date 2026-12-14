# SpaceNet 7: Multi-Temporal Urban Development & Building Segmentation

Live-App Link: https://sn7buildingdetection.streamlit.app/

An end-to-end deep learning pipeline and interactive **Streamlit** geospatial application for automated building footprint segmentation and multi-temporal urban growth tracking. Built around a lightweight, custom PyTorch **U-Net** (`SmallUNet`), the system processes single GeoTIFF tiles as well as multi-year monthly satellite time series to quantify urbanization, detect new construction, and export georeferenced GIS outputs.

---

## Context & Data Authority

Quantifying population statistics and monitoring rapid urbanization are critical to achieving **67 of the 232 United Nations Sustainable Development Goals (SDGs)**, yet the **World Bank** estimates that more than **100 countries** currently lack effective Civil Registration systems. To address this deficit using overhead computer vision, **SpaceNet Partners**—in collaboration with **Planet Labs**—launched the **SpaceNet 7 (SN7) Multi-Temporal Urban Development Challenge** (featured at the **2020 NeurIPS Competition Track**).

Unlike conventional video object tracking, SN7 introduces distinct computer vision challenges:
* **Small Object Footprints:** Individual structures occupy very few pixels at medium resolution.
* **High Object Density:** Thousands of tightly packed buildings appear within a single frame.
* **High Inter-Frame Variance:** Dramatic seasonal, atmospheric, and radiometric differences occur between monthly satellite revisits.

### Official SpaceNet 7 Dataset Specifications

According to official documentation published by **SpaceNet Partners** ([spacenet.ai/sn7-challenge](https://spacenet.ai/sn7-challenge/)), the full benchmark dataset comprises:

| Metric | Specification |
| :--- | :--- |
| **Areas of Interest (AOIs)** | **101** unique global geographies ($\sim 4\text{ km} \times 4\text{ km}$ data cubes) |
| **Total Observations** | **2,389** monthly satellite mosaics ($\sim 24$ monthly frames per AOI over 2 years) |
| **Total Observed Area** | **$41,000\text{ km}^2$** (over $40,000\text{ km}^2$ of commercial Planet imagery) |
| **Annotated Building Footprints** | **11,080,000** exhaustive, pixel-aligned polygon annotations |
| **Mean Buildings per Observation** | **4,700** structures |
| **Mean Building Area** | **$190\text{ m}^2$** |
| **Mean Ground Sample Distance (GSD)** | **$4.0\text{ m}$** ($\sim 4.78\text{ m/pixel}$ depending on latitude and projection) |
| **AWS Open Data Registry** | `s3://spacenet-dataset/spacenet/SN7_buildings/` |
| **Data License** | [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](http://creativecommons.org/licenses/by-sa/4.0/) |

---

## System Architecture & Pipeline Overview

The project is organized into three modular stages that bridge raw satellite data ingestion, model training, and interactive deployment:

```text
SN7 Raw Data (images_masked/*.tif + labels_match_pix/*.geojson)
       │
       ▼
[1. Dataset_Creation.ipynb — Geospatial Preprocessing]
   ├── Stage 1: Rasterizes pixel-space GeoJSON polygons into uint8 masks
   ├── Stage 2: Slices mosaics into georeferenced 256×256 GeoTIFF tiles
   └── Stage 3: Splits by source mosaic (70% Train / 15% Val / 15% Test) -> manifest.csv
       │
       ▼
[2. training_small_unet.py — Model Training & Evaluation]
   ├── Trains 4-level SmallUNet from scratch using hybrid BCE + Dice Loss
   ├── Evaluates validation Intersection over Union (IoU) per epoch
   └── Checkpoints best weights -> best_model.pt & training_history.csv
       │
       ▼
[3. app.py — Streamlit Inference & Time-Lapse Engine]
   ├── Single GeoTIFF  -> Tiled Inference, Mask, Overlay, Count, IoU, X-Ray Maps, GeoTIFF
   └── Multi-GeoTIFF   -> Chronological Sort, Growth Curves, First-Appearance GIF
```

---

## Data Preparation Pipeline (`Dataset_Creation.ipynb`)

Raw SpaceNet 7 data consists of 4-band (`R, G, B, Alpha/Nodata`) monthly Planet mosaics and pixel-aligned vector building footprints (`labels_match_pix/*.geojson`). The preprocessing pipeline executes three deterministic stages:

1. **Pixel-Space Mask Rasterization:**
   * Building polygons in `labels_match_pix` are already aligned to raster array coordinates rather than a geographic CRS. The pipeline rasterizes polygons using an identity transform (avoiding double-warping) into single-band `uint8` binary masks (`0` = background, `1` = building), then attaches the source mosaic's affine geotransform and CRS metadata (`LZW`-compressed GeoTIFF).
2. **Georeferenced Sliding-Window Tiling:**
   * Full mosaics (typically $1024 \times 1024$ pixels) are sliced into non-overlapping $256 \times 256$ tiles (`TILE_SIZE = 256`, `TILE_STRIDE = 256`). Each tile preserves its exact spatial window transform (`rasterio.windows.Window`), allowing individual tiles to be opened and aligned in GIS tools like QGIS or ArcGIS.
   * For a single sample AOI (24 monthly mosaics), this produces **384** paired image/mask tiles.
3. **Leak-Free Mosaic-Level Splitting:**
   * Rather than splitting randomly at the tile level—which leaks spatially adjacent or identical footprints across sets—the pipeline groups and shuffles by **source mosaic** (`RANDOM_SEED = 42`), allocating **70% Train (288 tiles)**, **15% Validation (48 tiles)**, and **15% Test (48 tiles)** into `manifest.csv`.

---

## Model Architecture & Training (`training_small_unet.py`)

### `SmallUNet` Architecture
Because medium-resolution satellite imagery ($4.0\text{ m}$ GSD) features small, dense structures and limited sample-AOI data volume, `SmallUNet` is built from scratch without heavy ImageNet backbones:
* **Input & Spectral Filtering:** Accepts 3-channel RGB tensors normalized to $[0, 1]$. The 4th alpha/nodata channel is dropped during training so the network learns strictly from spectral features rather than nodata mask boundaries.
* **Encoder Path:** Four downsampling stages (`base_ch = 32` $\rightarrow 64 \rightarrow 128 \rightarrow 256$), each consisting of two $3 \times 3$ `Conv2d` layers (`padding=1`), `BatchNorm2d`, and `ReLU` activations, followed by $2 \times 2$ `MaxPool2d`.
* **Bottleneck:** Expands feature representation to $512$ channels (`base_ch * 16`) at $16 \times 16$ spatial resolution (for a $256 \times 256$ input).
* **Decoder Path & Skip Connections:** Four upsampling stages using $2 \times 2$ `ConvTranspose2d` (`stride=2`) concatenated with corresponding encoder feature maps along the channel dimension, followed by double convolution blocks and a final $1 \times 1$ output projection (`out_channels = 1` raw logits).

### Loss Function & Optimization Strategy
* **Hybrid BCE + Dice Loss:**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCEWithLogits}}(y, \hat{y}) + \left(1 - \frac{2 \sum p_i y_i + \epsilon}{\sum p_i + \sum y_i + \epsilon}\right)$$
  Combining pixel-wise Binary Cross-Entropy with soft Dice Loss stabilizes early gradient updates while directly optimizing spatial overlap under severe foreground/background class imbalance.
* **Optimizer & Hyperparameters:**
  * **Optimizer:** Adam (`lr = 1e-3`)
  * **Batch Size:** `8`
  * **Epochs:** `15` (with automatic checkpointing whenever validation IoU improves)
  * **Pre-Flight Integrity Validation:** Before training begins, `validate_manifest_paths()` verifies that every `image_tile` and `mask_tile` referenced in `manifest.csv` exists on disk to prevent mid-epoch I/O failures.

### Benchmark Training & Test Evaluation Results

On the single-AOI pipeline verification run (288 train / 48 validation / 48 test tiles across 24 monthly observations), the model achieved its best validation checkpoint at **Epoch 3**, demonstrating end-to-end convergence before overfitting on the single-geography sample:

| Evaluation Metric | Value | Notes |
| :--- | :--- | :--- |
| **Best Checkpoint Epoch** | `3` | Saved automatically via highest validation IoU |
| **Test Loss (BCE + Dice)** | `0.941602` | Evaluated on held-out test mosaics (`split == "test"`) |
| **Test IoU (Jaccard Index)** | `0.225135` | Binarized at probability threshold `0.5` |

> **Scaling Note:** Because a single sample AOI contains only 24 monthly snapshots of a single urban geography, rapid memorization occurs after early epochs. Pointing `training_small_unet.py` at the full **101-AOI ($\sim 1,400+$ mosaic) SN7 training set** enables cross-geography generalization without changing any pipeline code.

---

## Interactive Inference Application (`app.py`)

The Streamlit application (`app.py`) separates pure, unit-testable geospatial/PyTorch functions from UI rendering and supports two operational modes:

### 1. Single-Tile Inspection & GIS Export
* **Seamless Full-Mosaic Tiling:** Handles arbitrary image sizes (such as full $1024 \times 1024$ mosaics) by applying reflection padding (`pad_to_multiple`) to avoid border artifacts, running sliding-window inference at $256 \times 256$, and stitching predicted probabilities back to exact input dimensions.
* **Connected-Component Building Counting:** Uses `scipy.ndimage.label` to count discrete structures while filtering out sub-threshold noise specks via an interactive minimum pixel area slider (dynamically converted to $\text{m}^2$ from the raster's CRS geotransform).
* **Ground-Truth Comparison:** Uploading an optional ground-truth mask calculates real-time **IoU**, ground-truth building counts, and predicted count deltas.
* **Georeferenced GeoTIFF Download:** Packages binary masks as single-band, `LZW`-compressed GeoTIFFs preserving the original CRS and affine transform for immediate use in QGIS or ArcGIS.
* **Neural Network "X-Ray Vision":** Registers PyTorch forward hooks on `enc1` (edge detection), `bottleneck` (abstract spatial context), and `dec1` (precise building outlines) to render Viridis feature activation heatmaps.

### 2. Multi-Temporal Time-Lapse & Urban Growth Analytics
* **Automated Chronological Ordering:** Parses acquisition dates from SN7 filenames (`global_monthly_YYYY_MM_mosaic_...`) or embedded TIFF metadata tags (`TIFFTAG_DATETIME`, `ACQUISITION_DATE`).
* **Cloud & Nodata Suppression:** Uses the 4th alpha/nodata band in SN7 mosaics to zero out false-positive predictions inside cloud-covered or missing-data patches.
* **First-Appearance Change Detection:** Tracks cumulative building footprints across all prior months (with morphological dilation tolerance to suppress boundary jitter) to highlight newly constructed buildings in **green** against existing structures in **red**.
* **Growth Analytics & Animated GIF Export:** Plots monthly building counts and built-area percentages, provides an interactive frame scrubber, and builds customizable animated `.gif` time-lapses (Filled Overlay, Outlines, Mask Only, or Side-by-Side) using Fast-Octree quantization (`FASTOCTREE`), alongside downloadable CSV metrics and zipped GeoTIFF archives.

---

## Getting Started

### 1. Installation
```bash
git clone https://github.com/VAMpire29122004/SN7_Building_Detection
cd spacenet7-building-segmentation
pip install -r requirements.txt
```
*(Core dependencies: `numpy`, `pandas`, `matplotlib`, `rasterio`, `torch`, `Pillow`, `scipy`, and `streamlit`. Install `geopandas` and `tqdm` if running dataset preprocessing and model training.)*

### 2. Download & Prepare Dataset
1. Fetch the SpaceNet 7 archive from AWS Open Data:
   ```bash
   aws s3 cp s3://spacenet-dataset/spacenet/SN7_buildings/tarballs/SN7_buildings_train.tar.gz .
   ```
2. Set `DATASET_ROOT` and `OUTPUT_ROOT` in `Dataset_Creation.ipynb` and run all cells to generate `processed/manifest.csv` and the $256 \times 256$ GeoTIFF tiles.

### 3. Train `SmallUNet`
```bash
python training_small_unet.py \
  --manifest ./processed/manifest.csv \
  --epochs 15 \
  --batch-size 8 \
  --lr 0.001 \
  --base-ch 32 \
  --out-dir ./training_output
```
This saves `best_model.pt` and `training_history.csv` inside `./training_output/`.

### 4. Launch the Streamlit Application
```bash
streamlit run app.py
```
1. Upload `best_model.pt` in the sidebar and confirm the **base channel width** (`32`).
2. Upload **one GeoTIFF** for single-frame segmentation, IoU scoring, and X-Ray activation maps—or upload **multiple monthly GeoTIFFs** from an AOI to generate an urban development time-lapse GIF and growth curves.

---

## References & Citations

1. **SpaceNet Partners.** *SN7: Multi-Temporal Urban Development Challenge* (2020). Hosted on AWS Open Data (`s3://spacenet-dataset/spacenet/SN7_buildings/`). Licensed under [CC BY-SA 4.0](http://creativecommons.org/licenses/by-sa/4.0/). Available at: <https://spacenet.ai/sn7-challenge/>
2. **Van Etten, A., Hogan, D., Martinez Manso, J., Shermeyer, J., Weir, N., & Lewis, R.** *The Multi-Temporal Urban Development SpaceNet Dataset.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) / NeurIPS 2020 Competition Track.
