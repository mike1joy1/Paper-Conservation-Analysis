"""Per-pixel comparisons and heatmap rendering."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.color import deltaE_ciede94, deltaE_ciede2000, deltaE_cmc


HEATMAP_METRICS = (
    "sRGB Euclidean", "sRGB redmean", "ΔE76", "ΔE94", "ΔE2000", "ΔE CMC",
    "R", "G", "B", "L*", "a*", "b*",
)
CHANNEL_METRICS = frozenset(("R", "G", "B", "L*", "a*", "b*"))

HEATMAP_PALETTES = {
    "Viridis": ("#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"),
    "Magma": ("#000004", "#51127c", "#b73779", "#fc8961", "#fcfdbf"),
    "Plasma": ("#0d0887", "#7e03a8", "#cc4778", "#f89540", "#f0f921"),
    "Cividis": ("#00224e", "#434e6c", "#7d7c78", "#bcae6c", "#fee838"),
    "Greyscale": ("#000000", "#ffffff"),
    # Diverging palettes (white/grey at the centre) for signed changes centred on zero.
    "Blue-Red (diverging)": (
        "#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7",
        "#fddbc7", "#f4a582", "#d6604d", "#b2182b", "#67001f",
    ),
    "Coolwarm (diverging)": ("#3b4cc0", "#7092f3", "#aac7fd", "#dddddd", "#f7b89c", "#e7745b", "#b40426"),
}

# Normal map metrics, in report order. "label" is the heatmap name shown on the Heatmap tab;
# "palette" names an entry of HEATMAP_PALETTES; "decimals" is used for values and scale editors.
NORMAL_MAP_HEATMAP_METRICS = {
    "roughness": {
        "label": "ΔV (Roughness)",
        "name": "Roughness V",
        "palette": "Blue-Red (diverging)",
        "signed": True,
        "decimals": 5,
        "bounds": (-1.0, 1.0),
        "interpretation": "+ Roughened / - Smoothed",
        "words": ("roughened", "smoothed"),
    },
    "macro_tilt": {
        "label": "Δα (Macro-tilt)",
        "name": "Macro-tilt α (°)",
        "palette": "Coolwarm (diverging)",
        "signed": True,
        "decimals": 2,
        "bounds": (-90.0, 90.0),
        "interpretation": "- Flattened / + More cockled",
        "words": ("more cockled", "flattened"),
    },
    "mean_curvature": {
        "label": "Δ|H| (Curvature)",
        "name": "Mean curvature |H| (1/px)",
        "palette": "Coolwarm (diverging)",
        "signed": True,
        "decimals": 4,
        "bounds": (-1.0, 1.0),
        "interpretation": "- Relief crushed / + Relief increased",
        "words": ("relief increased", "relief crushed"),
    },
    "angular_deviation": {
        "label": "θ (Angular deviation)",
        "name": "Angular deviation θ (°)",
        "palette": "Viridis",
        "signed": False,
        "decimals": 2,
        "bounds": (0.0, 180.0),
        "interpretation": "Angle between before and after normals (degrees)",
        "words": None,
    },
}
NORMAL_HEATMAP_LABELS = {metadata["label"]: key for key, metadata in NORMAL_MAP_HEATMAP_METRICS.items()}


def normal_heatmap_metadata(metric):
    """Return the NORMAL_MAP_HEATMAP_METRICS entry for a heatmap label, or None for colour heatmaps."""
    key = NORMAL_HEATMAP_LABELS.get(metric)
    return None if key is None else NORMAL_MAP_HEATMAP_METRICS[key]


def heatmap_decimals(metric):
    """Decimal places used to show and edit a heatmap's values (colour heatmaps use 2)."""
    metadata = normal_heatmap_metadata(metric)
    return 2 if metadata is None else metadata["decimals"]


def heatmap_value_bounds(metric, options, absolute=False):
    """Return conservative bounds for changes between normalised sRGB images or normal maps."""
    metadata = normal_heatmap_metadata(metric)
    if metadata is not None:
        low, high = metadata["bounds"]
        return (0.0 if absolute else low), high
    if metric in CHANNEL_METRICS:
        if metric in ("R", "G", "B"):
            maximum = abs(options.srgb_scale)
        elif metric == "L*":
            maximum = abs(options.ceilab_l_scale)
        else:
            maximum = 2 * abs(options.ceilab_ab_scale)
        return (0.0 if absolute else -maximum, maximum)
    maxima = {
        "sRGB Euclidean": 100 * np.sqrt(3),
        "sRGB redmean": 300.0,
        "ΔE76": np.sqrt(100**2 + 256**2 + 256**2),
        "ΔE94": np.sqrt(100**2 + 256**2 + 256**2),
        "ΔE2000": 1000.0,
        "ΔE CMC": 2000.0,
    }
    return 0.0, float(maxima[metric])


def calculate_heatmaps(before_images, after_images, options, progress=None, check_cancelled=None, channel_values=None):
    """Compare the per-pixel mean of each side in the selected colour spaces.

    If channel_values is a dict it is filled with (before, after) arrays for each channel metric,
    scaled like the channel heatmaps.
    """
    if not before_images or not after_images:
        raise ValueError("Per-pixel comparison requires before and after images.")
    selected = tuple(options.heatmap_metrics)
    if not selected or any(metric not in HEATMAP_METRICS for metric in selected):
        raise ValueError("Select at least one valid heatmap comparison.")
    shapes = [image.get_pixels("rgb").shape for image in before_images + after_images]
    if len(set(shapes)) != 1:
        raise ValueError("Per-pixel comparison requires images with the same resolution.")

    results = {}
    for space, metrics in (
        ("rgb", HEATMAP_METRICS[:2] + HEATMAP_METRICS[6:9]),
        ("lab", HEATMAP_METRICS[2:6] + HEATMAP_METRICS[9:12]),
    ):
        requested = [metric for metric in metrics if metric in selected]
        if not requested:
            continue
        if check_cancelled:
            check_cancelled()
        if progress:
            progress(f"Averaging {space.upper()} images for heatmaps")
        # Accumulate without stacking all replicas into another large array.
        def average(images):
            total = np.zeros_like(images[0].get_pixels(space), dtype=np.float64)
            for image in images:
                if check_cancelled:
                    check_cancelled()
                total += image.get_pixels(space)
            return total / len(images)

        before, after = average(before_images), average(after_images)
        change = after - before
        for metric in requested:
            if check_cancelled:
                check_cancelled()
            if progress:
                progress(f"Calculating {metric} heatmap")
            if metric == "sRGB Euclidean":
                values = np.linalg.norm(change * 100.0, axis=-1)
            elif metric == "sRGB redmean":
                dr, dg, db = np.moveaxis(change * 100.0, -1, 0)
                red_mean = (before[..., 0] + after[..., 0]) * 255.0 / 2.0
                values = np.sqrt((2 + red_mean / 256) * dr**2 + 4 * dg**2
                                 + (2 + (255 - red_mean) / 256) * db**2)
            elif metric == "ΔE76":
                values = np.linalg.norm(change, axis=-1)
            elif metric == "ΔE94":
                values = deltaE_ciede94(before, after)
            elif metric == "ΔE2000":
                values = deltaE_ciede2000(before, after)
            elif metric == "ΔE CMC":
                values = deltaE_cmc(before, after)
            else:
                index = ("R", "G", "B").index(metric) if space == "rgb" else ("L*", "a*", "b*").index(metric)
                scale = options.srgb_scale if space == "rgb" else (
                    options.ceilab_l_scale / 100 if index == 0 else options.ceilab_ab_scale / 128
                )
                values = change[..., index] * scale
                if channel_values is not None:
                    channel_values[metric] = (
                        np.asarray(before[..., index] * scale, dtype=np.float32),
                        np.asarray(after[..., index] * scale, dtype=np.float32),
                    )
            results[metric] = np.asarray(values, dtype=np.float32)
    return {metric: results[metric] for metric in HEATMAP_METRICS if metric in results}


def render_heatmap(values, start, end, start_colour, end_colour, mask=None, *, palette=None):
    """Render a colour scale; excluded pixels are shown in mid-grey."""
    if not np.isfinite(start) or not np.isfinite(end) or start >= end:
        raise ValueError("Heatmap scale start must be less than its end.")
    fraction = np.clip((np.asarray(values) - start) / (end - start), 0, 1)[..., None]
    if palette is None:
        low = np.asarray(start_colour, dtype=np.float32)
        high = np.asarray(end_colour, dtype=np.float32)
        image = low + fraction * (high - low)
    else:
        stops = np.asarray(palette, dtype=np.float32)
        position = fraction[..., 0] * (len(stops) - 1)
        index = np.minimum(position.astype(np.intp), len(stops) - 2)
        weight = (position - index)[..., None]
        image = stops[index] + weight * (stops[index + 1] - stops[index])
    if mask is not None:
        image[~np.asarray(mask, dtype=bool)] = 0.5
    return image


def render_display_heatmap(values, start, end, palette, mask, mask_mode, mask_colour, nearest_indices=None):
    """Render the same scale and excluded-pixel mode used by the heatmap viewer."""
    if start > end:
        raise ValueError("Low value must not exceed high value.")
    if start == end:
        values = np.full_like(values, 0.5)
        start, end = 0.0, 1.0
    image = render_heatmap(values, start, end, palette[0], palette[-1], palette=palette)
    if mask is None or np.all(mask):
        return image
    if mask_mode == "Closest point":
        if not np.any(mask):
            raise ValueError("Closest point unavailable: the selected region is empty.")
        if nearest_indices is None:
            nearest_indices = distance_transform_edt(~mask, return_distances=False, return_indices=True)
        image[~mask] = image[nearest_indices[0][~mask], nearest_indices[1][~mask]]
    elif mask_mode == "Manual colour":
        image[~mask] = mask_colour
    elif mask_mode == "Scale minimum":
        image[~mask] = palette[0]
    else:
        raise ValueError(f"Unknown heatmap mask mode: {mask_mode}")
    return image
