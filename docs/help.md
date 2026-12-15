# Paper Conservation Analysis — Help

This app compares images of paper (with or without ink) taken before and after a conservation treatment, and reports how much the colour or surface has changed.

**Contents**

- [Before you start](#before-you-start)
- [Workflow overview](#workflow-overview)
- [Tab status circles](#tab-status-circles)
- [1. Load images](#1-load-images)
- [2. Mask](#2-mask)
- [3. Align](#3-align)
- [4. Analysis](#4-analysis)
- [5. Heatmap](#5-heatmap)
- [Normal Maps mode](#normal-maps-mode)
- [Viewing images: zoom and pan](#viewing-images-zoom-and-pan)
- [Tips and troubleshooting](#tips-and-troubleshooting)

---

## Before you start

The app does **not** prepare your images. Before loading them:

- **Colour-correct** the scans so they are comparable.
- **Align and crop** them so the same pixel shows the same point on the paper in every image (for example with *Auto-Align Layers* in Photoshop).
- For per-pixel heatmaps and combined masks, all images must have the **same resolution**.

Supported formats: PNG, JPEG, TIFF and BMP (8- or 16-bit).

---

## Workflow overview

Work through the tabs from left to right:

1. **Load images** — choose the analysis mode, add images, mark each one as *Before* or *After*, and load them.
2. **Mask** — optionally separate each image into *paper* and *ink* regions so they can be measured separately.
3. **Align** — visually check that the images line up.
4. **Analysis** — choose what to measure, click **Analyse**, and read the report. Export it to CSV if needed.
5. **Heatmap** — if you asked for a per-pixel comparison, explore where on the sheet the change happened.

Tabs further along stay unavailable until the steps they depend on are done. Hover over a tab to see why it is unavailable.

**One image or many.** You can load a single *Before* image to measure it on its own, or several Before and After images to compare them. With two or more images on one side, the app averages them and uses the difference between them to estimate measurement variation, shown as **±** in the report.

---

## Tab status circles

Each tab shows a small circle describing its state:

| Circle | Meaning |
|---|---|
| Grey outline | Unavailable — an earlier step is needed first |
| Orange outline | Incomplete — this step still needs doing |
| Green outline | Skipped — optional step not used |
| Solid green | Complete |
| Solid blue | In progress |
| Solid orange | Out of date — something changed since this step ran; run it again |

On the **Align** tab, *complete* only means you have viewed the preview. It does not check that the images really are aligned.

---

## 1. Load images

### Analysis mode

| Option | What it does |
|---|---|
| **Color Images** | Compare colour (sRGB and CIELAB) between ordinary scans or photographs. |
| **Normal Maps** | Compare surface shape (roughness, tilt, curvature) using normal maps. See [Normal Maps mode](#normal-maps-mode). |

Switching mode unloads any loaded images, so choose the mode first.

### Adding and removing images

- **Upload images** — choose one or more image files. You can also drag and drop files onto the image area.
- **Clear unselected** — remove every image that is not ticked as Before or After.
- **Clear unloaded** — remove every image that has not been loaded yet.

### Image cards

Each image appears as a card with these controls:

| Control | What it does |
|---|---|
| **Before** / **After** | Marks the image's role in the comparison. |
| **Load** | Loads just this image (tick Before or After first). |
| **◀** / **▶** | Moves the image earlier or later in the order. The order sets the labels *Before 1*, *Before 2*, *After 1* and so on. |
| **✕** | Removes the image from the workspace. |
| **Invert Y (DirectX)** | *Normal Maps mode only.* Tick for DirectX-style normal maps (+Y down); leave unticked for OpenGL-style (+Y up). |

### Loading

Click **Load selected** to load every ticked image that is not already loaded. At least one *Before* image is required.

Loading runs in the background, with progress shown at the bottom of the window. Click the red **✕** next to the progress bar to cancel. Loading a new set clears the previous masks, previews and report, but keeps your settings.

---

## 2. Mask

Masks split each image into **paper** and **ink** pixels, so the report and heatmaps can measure each separately. Masking is optional: if you skip it, the whole image is analysed.

### Mask settings

| Option | What it does |
|---|---|
| **Use mask** | Turns masking on. Mask generation, import and export are only available while this is ticked. |
| **Luminance** | Classifies pixels by brightness: pixels at or below the threshold are ink. |
| **Luminance threshold** | The brightness cut-off (0–255, default 80). |
| **Reference colour** | Classifies pixels by whether they are closer to the image's paper colour or its ink colour. |
| **Reference weight** | Balances paper against ink in Reference colour mode (0–1, default 0.50). Higher values favour paper. |
| **Mask border (px)** | Removes this many pixels from each side of the paper/ink boundary (default 4). This keeps edge pixels, which mix paper and ink, out of both regions. |

Each slider has a box for typing an exact value and a reset button to restore its default.

### Buttons for all images

| Button | What it does |
|---|---|
| **Set paper colours** / **Set ink colours** | Sets the same paper or ink reference colour on every image. |
| **Generate masks** | Generates masks for all loaded images using the current settings. |
| **Export masks** | Saves each image's mask to its export path, asking before overwriting. |
| **Import masks** | Loads masks found at each image's export path and reports any that are missing or invalid. |

### Mask cards (one per image)

| Control | What it does |
|---|---|
| **Paper colour** / **Ink colour** | Picks this image's reference colours (used by Reference colour mode). |
| **Generate mask** / **Remove mask** | Creates or clears this image's mask. |
| **Import mask** / **Export mask** | Loads or saves this image's mask as a PNG file. |
| **🗀** and path box | Chooses where this image's mask is exported. The default is the image's own folder, with `_mask.png` added to the file name. |

### Mask file colours

Exported mask PNGs use these colours, and imported masks must use them too:

| Colour | Meaning |
|---|---|
| White | Paper |
| Black | Ink |
| 50% grey (RGB 128, 128, 128) | Both paper and ink |
| Red (or any other colour on import) | Excluded |

An imported mask must have the same resolution as its image. Exporting before any mask exists saves a solid grey image (everything counts as both paper and ink).

---

## 3. Align

The app assumes images are already aligned. This tab lets you check that they are.

| Option | What it does |
|---|---|
| Image buttons (above the preview) | Choose which image to show. Switch between them to look for shifts. |
| **Original** | Shows the image without any mask. |
| **Mask** | Shows the mask: paper white, ink black, both grey, excluded red. |
| **Paper mask** / **Ink mask** | Shows the image with pixels outside the paper (or ink) mask covered in the overlay colour. |
| **Combined mask** | Shows only the pixels that fall inside the mask in *every* image. Display only, and all images must be the same resolution. |
| **Mask overlay colour** | The colour used to cover pixels outside the selected mask. |
| **Reset zoom** | Fits the image back into the preview. |
| **Auto-align** | Not available yet. |

---

## 4. Analysis

Choose the options on the left, click **Analyse**, and the report appears on the right. Analysis runs in the background and can be cancelled with the red **✕** at the bottom of the window; the previous report is kept if you cancel.

If you change a setting after analysing, the tab turns orange (*out of date*) until you analyse again.

### Debug data

| Option | What it does |
|---|---|
| **Show analysis options** | Adds the settings used to the report. |
| **Show image data** | Adds image sizes and mask pixel counts to the report. |

### Masks

| Option | What it does |
|---|---|
| **Use masks** | Reports paper and ink separately. Requires **Use mask** on the Mask tab. |
| **Combined mask** | Uses only pixels that are in the matching mask in *every* image, so all images are compared over exactly the same area. Requires the same resolution. Required for per-pixel heatmaps when masks are used. |

### Whole image (average)

| Option | What it does |
|---|---|
| **Mean comparison** | Compares the average colour of each image (or region) and reports the difference. With only Before images this is labelled *Mean colour statistics*. |
| **sRGB comparison** | Includes sRGB colour values and the sRGB Euclidean and redmean distances. |
| **CEILAB comparison** | Includes CIELAB (L\*, a\*, b\*) values and ΔE colour differences. |
| **sRGB scale** | The scale used to report R, G and B (default 255, so 0–255; set 1.0 for 0–1). Also used for heatmap channels. |
| **CEILAB L\* scale** | The maximum shown for L\* (default 100). |
| **CEILAB a\*/b\* scale** | a\* and b\* are shown from minus to plus this value (default 128). |

sRGB distances and CIELAB ΔE use different units, so don't compare them directly with each other.

### Normal map metrics

Shown only in Normal Maps mode. See [Normal Maps mode](#normal-maps-mode).

### Per-pixel (heatmap)

| Option | What it does |
|---|---|
| **Per-pixel comparison** | Compares the average Before image with the average After image at every pixel and creates heatmaps for the **Heatmap** tab. |
| **Colour space change** | Colour-difference heatmaps: sRGB Euclidean, sRGB redmean, ΔE76, ΔE94, ΔE2000, ΔE CMC. |
| **Channel change** | Change in a single channel: R, G, B, L\*, a\*, b\*. |
| **All** | Selects or clears every heatmap in its group. |
| **Heatmap x / y divisions** | Reserved for a future feature; it currently has no effect. |

Per-pixel comparison needs at least one Before and one After image, all at the same resolution.

### Reading the report

- **Before / After / Change** — averages and standard deviations for each region (whole image, or paper and ink).
- **±** — appears when a side has two or more images. It is half the spread between those images and gives a rough measurement uncertainty.
- **Summary** — a plain-language reading of each change. A change no larger than its ± is reported as within replicate variation.

### Export CSV

**Export CSV** lets you pick which report fields to save and where. You can include uncertainties (±), the analysis options, and one row of image data per file.

---

## 5. Heatmap

Shows the per-pixel heatmaps created by **Per-pixel comparison**. Choose a heatmap with the buttons above the preview. Hover over the image to read the value under the cursor. The overlay in the corner shows statistics for the selected region.

### Heatmap settings

| Option | What it does |
|---|---|
| **Region: Both / Paper / Ink** | Which pixels to show. *Both* uses paper and ink together. Paper and Ink need masks. |
| **Colour map** | The colour gradient used to draw values. *Diverging* maps (white in the middle) suit signed changes centred on zero. |
| **Low value** / **High value** | The values at each end of the colour scale. Values outside the range are drawn in the end colour. |
| **Min possible** / **Max possible** | Sets that end of the scale to its widest possible value. |
| **Image minimum** / **Image maximum** | Sets that end of the scale to the lowest or highest value in the selected region. |
| Reset button (next to each slider) | Restores the default for that end. |
| **Absolute change** | Shows the size of a channel change regardless of direction (for example, both +5 and −5 show as 5). |
| **Mask display** | How excluded pixels are drawn: **Scale minimum** (lowest scale colour), **Manual colour** (a colour you pick), or **Closest point** (the colour of the nearest included pixel). |
| **Lock symbol** (top of the preview) | Click to pause preview updates while you change several settings, then click again to apply them all at once. Useful for large images. |
| **Reset zoom** | Fits the heatmap back into the preview. |

The defaults highlight small changes: ΔE 0–10, sRGB distances 0–20, and channel changes ±10% of the channel scale. Scale settings are remembered for each heatmap until you analyse again.

### Points

Points let you measure small areas of the sheet, for example a stain and a clean area next to it.

| Control | What it does |
|---|---|
| **Add point** | Click this, then click the heatmap to place a point. |
| **Radius (px)** | Size of the next point. 0 measures a single pixel. |
| **Current points** | Lists each point's values. |

Drag a point to move it. Click a point and press **Delete** or **Backspace** to remove it.

### Exporting

| Button | What it does |
|---|---|
| **Export heatmaps** | Saves selected heatmaps and regions as full-resolution PNG images (without the statistics overlay), using the current colour map, mask display and scale. |
| **Export points CSV** | Saves the values at your points, for the heatmaps you choose, to a CSV file. |

If a heatmap's scale is still waiting to be calculated, unlock the display before exporting.

---

## Normal Maps mode

A normal map records the direction the surface faces at each pixel, usually as an RGB image produced by photometric stereo or a 3D scan. Comparing Before and After normal maps shows changes in surface texture and shape that colour scans can miss.

Differences from Color Images mode:

- **Load images** — each card shows **Invert Y (DirectX)**. Set it to match how your normal maps were made. Changing it after analysing marks the analysis out of date.
- **Mask** — masks cannot be generated from normal maps. Generate and export them in Color Images mode from matching colour images, then **import** them here.
- **Analysis** — the colour options are replaced by **Normal map metrics**.

### Normal map metrics

| Metric | What it measures | Setting |
|---|---|---|
| **Roughness (ΔV)** | Local surface texture. Positive = roughened, negative = smoothed. | **Roughness Window Size** — the size of the neighbourhood measured, in pixels (odd numbers, 3–51, default 9). |
| **Macro-Tilt (Δα)** | Large-scale tilt of the sheet, such as cockling. Positive = more cockled, negative = flattened. | **Macro Smoothing Sigma (px)** — how much fine detail is smoothed away first (default 25). Larger values look at broader undulations. |
| **Mean Curvature (Δ\|H\|)** | Relief such as embossing or plate marks. Positive = relief increased, negative = relief crushed. | — |
| **Angular Deviation (θ)** | The angle, in degrees, between the Before and After surface directions at each pixel. Always positive. | **Pre-blur Sigma (px)** — smooths both maps before comparing (default 0 = no smoothing). |

With **Per-pixel comparison** ticked, a heatmap is created for every selected metric. The app picks a suitable colour map automatically when you select one.

---

## Viewing images: zoom and pan

These controls work in the preview areas on the Align and Heatmap tabs:

- **Scroll wheel** — zoom in and out around the cursor.
- **Right- or middle-drag** — pan.
- **Reset zoom** — fit the image back into the view.

---

## Tips and troubleshooting

- **A tab or button is greyed out.** Hover over it: the tooltip says what is needed first.
- **Combined mask or per-pixel comparison is unavailable.** The images have different resolutions. Crop or resize them to match before loading.
- **A tab turned orange.** A setting, mask or image changed since that step ran. Run it again.
- **Paper/Ink regions are missing.** Tick **Use mask** on the Mask tab, create or import masks, then tick **Use masks** on the Analysis tab.
- **Loading large images is slow.** Very large images (around 8000 px wide) can take a minute or more to prepare previews.
- **Changing images.** Selecting different images or switching mode means loading again before masking, aligning or analysing.
