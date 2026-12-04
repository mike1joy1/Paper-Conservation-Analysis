"""Analysis workflow for Normal Maps mode: report, CSV table and heatmaps.

This mirrors workflow.image_analysis for colour images and keeps the same report
conventions: replicate scans in a group are averaged and half their range is shown
as the uncertainty (±), and the change is after minus before.

Two aggregation rules from the design notes in "To Do.md" are applied:

* Compute-then-average for the high-frequency metrics (roughness V and mean
  curvature |H|): each metric is computed on every scan before averaging, so scan
  jitter cannot smooth away real fibre texture.
* Vector-average-then-compute for the low-frequency metrics (macro-tilt α and
  angular deviation θ) in the per-pixel heatmaps: the normal fields of a group are
  averaged first, then the angle is computed.

The whole-image report summarises every scan separately (including α), so that
replicate scans give an uncertainty just as they do for colour images.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np

from .heatmaps import NORMAL_MAP_HEATMAP_METRICS
from .normal_analysis import (
    compute_angular_deviation,
    compute_macro_tilt,
    compute_mean_curvature,
    compute_roughness,
    normalize_normals,
    normals_from_rgb,
)
from .workflow import (
    _analysis_masks,
    _combine_uncertainties,
    _combined_mask_files,
    _half_range,
    image_data_section,
)

__all__ = [
    "NORMAL_REPORT_HEADING",
    "NORMAL_TABLE_COLUMNS",
    "PER_SCAN_METRICS",
    "analyse_normal_maps",
    "enabled_normal_metrics",
    "image_normals",
    "normal_task_count",
    "per_scan_metric_map",
]

NORMAL_REPORT_HEADING = "Surface topography (normal maps)"
PER_SCAN_METRICS = ("roughness", "macro_tilt", "mean_curvature")
ANGULAR = "angular_deviation"

# Short column names for the CSV table.
TABLE_NAMES = {
    "roughness": "V",
    "macro_tilt": "α (°)",
    "mean_curvature": "|H| (1/px)",
    "angular_deviation": "θ (°)",
}
NORMAL_TABLE_VALUE_COLUMNS = tuple(
    column for name in TABLE_NAMES.values() for column in (name, name + " SD")
)
NORMAL_TABLE_COLUMNS = ("Image", "Image filename", "Mask", "Mask filename") + tuple(
    column for name in NORMAL_TABLE_VALUE_COLUMNS for column in (name, name + "+-")
)


def enabled_normal_metrics(op) -> tuple[str, ...]:
    """Return the normal map metrics selected on the Analysis tab, in report order."""
    flags = {
        "roughness": op.roughness_enabled,
        "macro_tilt": op.macro_tilt_enabled,
        "mean_curvature": op.curvature_enabled,
        "angular_deviation": op.angular_deviation_enabled,
    }
    return tuple(metric for metric in NORMAL_MAP_HEATMAP_METRICS if flags[metric])


def image_normals(image) -> np.ndarray:
    """Return an image's unit normals, honouring its Invert Y (DirectX) setting."""
    return normals_from_rgb(image.get_pixels("rgb"), invert_y=bool(getattr(image, "invert_y", False)))


def per_scan_metric_map(metric: str, normals: np.ndarray, op) -> np.ndarray:
    """Compute one per-scan metric map using the settings from the Analysis tab."""
    if metric == "roughness":
        return compute_roughness(normals, window_size=int(op.roughness_window_size))
    if metric == "macro_tilt":
        return compute_macro_tilt(normals, sigma=float(op.macro_tilt_sigma))
    if metric == "mean_curvature":
        return np.abs(compute_mean_curvature(normals))
    raise KeyError(f"Not a per-scan metric: {metric}")


def _same_resolution(images) -> bool:
    return len({image.get_pixels("rgb").shape for image in images}) <= 1


def _plan(before_images, after_images, op) -> dict:
    """Decide which calculations the selected options require."""
    metrics = enabled_normal_metrics(op)
    scan_metrics = tuple(metric for metric in metrics if metric in PER_SCAN_METRICS)
    same_resolution = _same_resolution(list(before_images) + list(after_images))
    compare = bool(after_images)
    per_pixel = bool(op.per_pixel_comparison and compare and same_resolution and metrics)
    angular_wanted = ANGULAR in metrics and compare
    angular = angular_wanted and same_resolution and (op.mean_comparison or per_pixel)
    scan_stats = tuple(scan_metrics) if op.mean_comparison else ()
    # High-frequency heatmaps average per-scan maps; macro-tilt and θ heatmaps need the mean normal fields.
    scan_maps = tuple(m for m in scan_metrics if m != "macro_tilt") if per_pixel else ()
    normal_sums = angular or (per_pixel and "macro_tilt" in scan_metrics)
    return {
        "metrics": metrics,
        "scan_metrics": scan_metrics,
        "scan_stats": scan_stats,
        "scan_maps": scan_maps,
        "normal_sums": normal_sums,
        "angular": angular,
        "angular_unavailable": angular_wanted and not same_resolution,
        "per_pixel": per_pixel,
        "per_image": bool(scan_stats or scan_maps or normal_sums),
    }


def normal_task_count(before_images, after_images, op) -> int:
    """Number of progress steps analyse_normal_maps reports for these images and options."""
    plan = _plan(before_images, after_images, op)
    count = 1 + int(bool(op.show_image_data))
    if plan["per_image"]:
        count += len(before_images) + len(after_images)
    count += int(plan["angular"])
    count += int(plan["per_pixel"])
    return count


def _as_2d(mask) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[..., 0]
    return array.astype(bool)


def _masked_mean_sd(values: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Mean and SD of the finite values inside a mask (NaN when no pixels are included)."""
    included = values[mask]
    included = included[np.isfinite(included)]
    if included.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(included)), float(np.std(included))


def _format(value, uncertainty, dp, signed=False) -> str:
    """Format a value with its optional uncertainty, using "n/a" when there were no pixels."""
    if value is None or not np.isfinite(value):
        return "n/a"
    text = f"{value:{'+' if signed else ''}{3 + dp}.{dp}f}"
    if uncertainty is not None and np.isfinite(uncertainty):
        text += f"  (±{uncertainty:.{dp}f})"
    return text


def describe_normal_change(metric: str, change: float, uncertainty: float | None) -> str:
    """Describe a change in plain language, noting when it is within replicate variation."""
    if not np.isfinite(change):
        return "No included pixels"
    if uncertainty is not None and np.isfinite(uncertainty) and abs(change) <= uncertainty:
        return "Within replicate variation"
    if change == 0:
        return "No change"
    positive, negative = NORMAL_MAP_HEATMAP_METRICS[metric]["words"]
    return (positive if change > 0 else negative).capitalize()


def _settings_text(op, metrics) -> str:
    parts = []
    if "roughness" in metrics:
        parts.append(f"roughness window {int(op.roughness_window_size)} px")
    if "macro_tilt" in metrics:
        parts.append(f"macro-tilt smoothing sigma {float(op.macro_tilt_sigma):.1f} px")
    if ANGULAR in metrics:
        parts.append(f"θ pre-blur sigma {float(op.angular_deviation_blur_sigma):.1f} px")
    return (", ".join(parts) or "no metrics selected") + ")"


def analyse_normal_maps(
    before_images,
    after_images,
    op,
    progress: Callable[[str], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> dict:
    """Analyse before and after normal maps.

    Returns a dictionary with:
      "report":   nested dictionary for the Analysis tab report
      "table":    rows for the CSV export, keyed by NORMAL_TABLE_COLUMNS
      "heatmaps": {heatmap label: per-pixel change map} when per-pixel comparison is on
      "channels": {heatmap label: (before map, after map)} for the heatmap point readouts
    """
    if not before_images:
        raise ValueError("At least one before image is required.")

    def checkpoint():
        if check_cancelled is not None:
            check_cancelled()

    def step(description):
        if progress is not None:
            progress(description)
        checkpoint()

    images = {f"b{index}": image for index, image in enumerate(before_images, start=1)}
    images.update({f"a{index}": image for index, image in enumerate(after_images, start=1)})
    before_keys = [key for key in images if key.startswith("b")]
    after_keys = [key for key in images if key.startswith("a")]
    compare = bool(after_keys)
    plan = _plan(before_images, after_images, op)

    step("Preparing masks and image data")
    paper_mask, ink_mask = _analysis_masks(images, op)
    region_masks = {"paper": {key: _as_2d(mask) for key, mask in paper_mask.items()}}
    if op.use_masks:
        region_masks["ink"] = {key: _as_2d(mask) for key, mask in ink_mask.items()}

    report = {}
    if op.show_analysis_options:
        report["Analysis Options"] = op.to_dict()
    if op.show_image_data:
        step("Compiling image data")
        report["Image Data"] = image_data_section(images, paper_mask, ink_mask, check_cancelled)

    # Per-scan pass: region statistics, per-pixel sums and mean-normal sums, one scan at a time.
    stats = {metric: {region: {} for region in region_masks} for metric in plan["scan_stats"]}
    sums = {group: {metric: None for metric in plan["scan_maps"]} for group in ("before", "after")}
    normal_sums = {"before": None, "after": None}
    if plan["per_image"]:
        for key, image in images.items():
            group = "before" if key in before_keys else "after"
            number = key[1:]
            step(f"Computing surface metrics: {group.title()} {number}")
            normals = image_normals(image)
            for metric in plan["scan_metrics"]:
                if metric not in plan["scan_stats"] and metric not in plan["scan_maps"]:
                    continue
                checkpoint()
                values = per_scan_metric_map(metric, normals, op)
                if metric in plan["scan_stats"]:
                    for region, masks in region_masks.items():
                        stats[metric][region][key] = _masked_mean_sd(values, masks[key])
                if metric in plan["scan_maps"]:
                    total = sums[group][metric]
                    sums[group][metric] = values.astype(np.float64) if total is None else total + values
            if plan["normal_sums"]:
                total = normal_sums[group]
                normal_sums[group] = normals.astype(np.float64) if total is None else total + normals

    mean_normals = {
        group: normalize_normals(total) if total is not None else None
        for group, total in normal_sums.items()
    }

    # Angular deviation between the mean before and mean after normal fields.
    angular_map = None
    angular_stats = {}
    if plan["angular"]:
        step("Computing angular deviation")
        angular_map = compute_angular_deviation(
            mean_normals["before"], mean_normals["after"], float(op.angular_deviation_blur_sigma)
        )
        for region, masks in region_masks.items():
            common = np.logical_and.reduce([masks[key] for key in images])
            included = angular_map[common]
            if included.size:
                angular_stats[region] = {
                    "mean": float(np.mean(included)),
                    "sd": float(np.std(included)),
                    "median": float(np.median(included)),
                    "p95": float(np.percentile(included, 95)),
                }
            else:
                angular_stats[region] = None

    # Per-pixel heatmaps.
    heatmaps, channels = {}, {}
    if plan["per_pixel"]:
        step("Building surface heatmaps")
        for metric in plan["metrics"]:
            label = NORMAL_MAP_HEATMAP_METRICS[metric]["label"]
            if metric in plan["scan_maps"]:
                before = (sums["before"][metric] / len(before_keys)).astype(np.float32)
                after = (sums["after"][metric] / len(after_keys)).astype(np.float32)
            elif metric == "macro_tilt":
                before = compute_macro_tilt(mean_normals["before"], sigma=float(op.macro_tilt_sigma))
                after = compute_macro_tilt(mean_normals["after"], sigma=float(op.macro_tilt_sigma))
            elif metric == ANGULAR and angular_map is not None:
                heatmaps[label] = angular_map
                continue
            else:
                continue
            heatmaps[label] = (after - before).astype(np.float32)
            channels[label] = (before, after)
            checkpoint()

    report[NORMAL_REPORT_HEADING] = _report_section(
        op, plan, stats, angular_stats, before_keys, after_keys, compare
    )
    table = _table_rows(op, plan, stats, angular_stats, images, before_keys, after_keys) if op.mean_comparison else []
    checkpoint()
    return {"report": report, "table": table, "heatmaps": heatmaps, "channels": channels}


def _group_summary(per_key: dict, keys) -> tuple:
    """Average the per-scan (mean, SD) pairs of a group, with half their range as uncertainty."""
    means = [per_key[key][0] for key in keys]
    sds = [per_key[key][1] for key in keys]
    return (
        float(np.mean(means)), _half_range(np.asarray(means)),
        float(np.mean(sds)), _half_range(np.asarray(sds)),
    )


def _report_section(op, plan, stats, angular_stats, before_keys, after_keys, compare) -> dict:
    section = {"(Settings": _settings_text(op, plan["metrics"])}
    if not op.mean_comparison:
        return section
    region_titles = {"paper": "Paper" if op.use_masks else "Whole image", "ink": "Ink"}
    regions = ["paper", "ink"] if op.use_masks else ["paper"]
    for region in regions:
        output = section[region_titles[region]] = {}
        summaries = {}
        for metric in plan["scan_stats"]:
            per_key = stats[metric][region]
            summaries[metric] = {"before": _group_summary(per_key, before_keys)}
            if compare:
                summaries[metric]["after"] = _group_summary(per_key, after_keys)
        groups = (("before", "Before"), ("after", "After")) if compare else (("before", "Image"),)
        if summaries:
            for group, title in groups:
                output[title] = {"Mean": {}, "Standard Deviation": {}}
                for metric, summary in summaries.items():
                    meta = NORMAL_MAP_HEATMAP_METRICS[metric]
                    mean, mean_pm, sd, sd_pm = summary[group]
                    output[title]["Mean"][meta["name"]] = _format(mean, mean_pm, meta["decimals"])
                    output[title]["Standard Deviation"][meta["name"]] = _format(sd, sd_pm, meta["decimals"])
        if not compare:
            continue
        change = output["Change"] = {}
        if summaries:
            change["Mean"], change["Standard Deviation"], change["Summary"] = {}, {}, {}
            for metric, summary in summaries.items():
                meta = NORMAL_MAP_HEATMAP_METRICS[metric]
                b_mean, b_mean_pm, b_sd, b_sd_pm = summary["before"]
                a_mean, a_mean_pm, a_sd, a_sd_pm = summary["after"]
                mean_change = a_mean - b_mean
                mean_pm = _combine_uncertainties(b_mean_pm, a_mean_pm)
                change["Mean"][meta["name"]] = _format(mean_change, mean_pm, meta["decimals"], signed=True)
                change["Standard Deviation"][meta["name"]] = _format(
                    a_sd - b_sd, _combine_uncertainties(b_sd_pm, a_sd_pm), meta["decimals"], signed=True
                )
                change["Summary"][meta["name"]] = describe_normal_change(metric, mean_change, mean_pm)
        angular_name = NORMAL_MAP_HEATMAP_METRICS[ANGULAR]["name"]
        if plan["angular"]:
            values = angular_stats.get(region)
            dp = NORMAL_MAP_HEATMAP_METRICS[ANGULAR]["decimals"]
            if values is None:
                change[angular_name] = "No included pixels"
            else:
                change[angular_name] = {
                    "Mean": _format(values["mean"], None, dp),
                    "Standard Deviation": _format(values["sd"], None, dp),
                    "Median": _format(values["median"], None, dp),
                    "95th percentile": _format(values["p95"], None, dp),
                }
        elif plan["angular_unavailable"]:
            change[angular_name] = "Not available: the images must have the same resolution"
    return section


def _table_rows(op, plan, stats, angular_stats, images, before_keys, after_keys) -> list[dict]:
    """Build CSV rows (per image, group average and change) for each region."""
    compare = bool(after_keys)
    single = not compare and len(before_keys) == 1
    combined = _combined_mask_files(images, op)
    regions = [("paper", "Paper"), ("ink", "Ink")] if op.use_masks else [("paper", "None")]

    def label(group, key):
        return "Image" if single else f"{group} {key[1:]}"

    def new_row(name, region_name, key=None):
        row = dict.fromkeys(NORMAL_TABLE_COLUMNS, "")
        row["Image"] = name
        row["Mask"] = region_name
        row["Mask filename"] = combined
        if key is not None:
            path = getattr(images[key], "file_path", None)
            row["Image filename"] = os.path.basename(path) if path else ""
            mask_path = getattr(images[key], "mask_file_path", None) if op.use_masks else None
            row["Mask filename"] = combined or (os.path.basename(mask_path) if mask_path else "")
        return row

    def put(row, metric, value, uncertainty=None, sd=None, sd_uncertainty=None):
        name = TABLE_NAMES[metric]
        dp = NORMAL_MAP_HEATMAP_METRICS[metric]["decimals"]
        for column, number, pm in ((name, value, uncertainty), (name + " SD", sd, sd_uncertainty)):
            if number is not None and np.isfinite(number):
                row[column] = f"{number:.{dp}f}"
                if pm is not None and np.isfinite(pm):
                    row[column + "+-"] = f"{pm:.{dp}f}"

    rows = []
    for region, region_name in regions:
        summaries = {}
        for group, keys in (("Before", before_keys), ("After", after_keys)):
            if not keys:
                continue
            for key in keys:
                row = new_row(label(group, key), region_name, key)
                for metric in plan["scan_stats"]:
                    mean, sd = stats[metric][region][key]
                    put(row, metric, mean, sd=sd)
                rows.append(row)
            if single:
                continue
            average = new_row(f"{group} avg", region_name)
            for metric in plan["scan_stats"]:
                summary = _group_summary(stats[metric][region], keys)
                summaries[(group, metric)] = summary
                mean, mean_pm, sd, sd_pm = summary
                put(average, metric, mean, mean_pm, sd, sd_pm)
            rows.append(average)
        if not compare:
            continue
        change = new_row("Change", region_name)
        for metric in plan["scan_stats"]:
            b_mean, b_mean_pm, b_sd, b_sd_pm = summaries[("Before", metric)]
            a_mean, a_mean_pm, a_sd, a_sd_pm = summaries[("After", metric)]
            put(change, metric, a_mean - b_mean, _combine_uncertainties(b_mean_pm, a_mean_pm),
                a_sd - b_sd, _combine_uncertainties(b_sd_pm, a_sd_pm))
        values = angular_stats.get(region) if plan["angular"] else None
        if values is not None:
            put(change, ANGULAR, values["mean"], sd=values["sd"])
        rows.append(change)
    return rows
