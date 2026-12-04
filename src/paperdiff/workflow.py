"""Simple analysis workflow for already-aligned paper images.

This module is intentionally small and explicit. The research assumption is that
B1, B2 and A have already been aligned and cropped before they reach this app.
The code therefore focuses only on measuring the visual difference between the
reference image and the comparison images.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable

import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede94, deltaE_ciede2000, deltaE_cmc

from .analysis import compute_deltas, compute_ink_mask
from .heatmaps import CHANNEL_METRICS, HEATMAP_METRICS
from .image_state import analysis_options, image_data_colour

__all__ = ["image_analysis", "describe_region_change", "heatmap_report_statistics"]

def save_rgb_image(arr, folder, name, ext="png"):
    """
    Save a float RGB array (H, W, 3) with values in [0, 1] as an image.

    arr    : np.ndarray, shape (H, W, 3), floats in [0, 1]
    folder : output directory (created if it doesn't exist)
    name   : file name, with or without extension
    ext    : extension used if `name` doesn't already have one
    """
    arr = np.asarray(arr)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected shape (H, W, 3), got {arr.shape}")

    # Float [0, 1] -> uint8 [0, 255], clipping stray values and rounding properly
    img8 = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    os.makedirs(folder, exist_ok=True)
    if not os.path.splitext(name)[1]:
        name = f"{name}.{ext.lstrip('.')}"
    path = os.path.join(folder, name)

    Image.fromarray(img8, mode="RGB").save(path)

def describe_rgb_change(diff,
                        names=("red", "green", "blue"),
                        thresholds=(0.005, 0.03, 0.15),
                        labels=("slightly", "moderately", "significantly")):
    """
    Describe the direction and magnitude of each RGB channel change.

    diff       : array-like of 3 values in [-1, 1] (new minus old, per channel)
    thresholds : upper bounds of |diff| for 'no change' / each label except the last
    labels     : one more than... no, one per band above the 'no change' band
    """
    diff = np.asarray(diff, dtype=float)
    idx = np.searchsorted(thresholds, np.abs(diff), side="right")  # 0 = no change

    out = []
    for d, name, i in zip(diff, names, idx):
        if i == 0:
            out.append(f"No change in {name}")
        else:
            direction = "more" if d > 0 else "less"
            out.append(f"{labels[i - 1].capitalize()} {direction} {name}")
    return out

def describe_lab_change(diff,
                        thresholds=(1.0, 2.0, 10.0),
                        labels=("slightly", "moderately", "significantly")):
    """
    Describe the direction and magnitude of each CIELAB channel change.

    diff       : array-like [dL, da, db] (new minus old), in standard CIELAB units
                 (L: 0 to 100, a and b: roughly -128 to +127)
    thresholds : |diff| below the first = no change; each later one starts the next label
    labels     : one label per threshold
    """
    diff = np.asarray(diff, dtype=float)
    # (name, wording if positive, wording if negative)
    channels = (("lightness", "lighter", "darker"),
                ("red/green", "more red", "more green"),
                ("blue/yellow", "more yellow", "more blue"))

    idx = np.searchsorted(thresholds, np.abs(diff), side="right")  # 0 = no change

    out = []
    for d, (name, pos, neg), i in zip(diff, channels, idx):
        if i == 0:
            out.append(f"No change in {name}")
        else:
            out.append(f"{labels[i - 1].capitalize()} {pos if d > 0 else neg}")
    return out

def delta_e_dict(ref_lab, new_lab):
    """
    Calculate four CIELAB colour distances between two mean colours.

    ref_lab : [L, a, b] mean Lab of the reference (before) image
    new_lab : [L, a, b] mean Lab of the after image
    Returns {"ΔE76": float, "ΔE94": float, "ΔE2000": float, "ΔE CMC": float}
    """
    ref = np.asarray(ref_lab, dtype=np.float64)
    new = np.asarray(new_lab, dtype=np.float64)
    if ref.shape != (3,) or new.shape != (3,):
        raise ValueError("ref_lab and new_lab must each have 3 values")

    return {
        "ΔE76":   float(np.linalg.norm(new - ref)),
        "ΔE94":   float(deltaE_ciede94(ref, new)),
        "ΔE2000": float(deltaE_ciede2000(ref, new)),
        "ΔE CMC": float(deltaE_cmc(ref, new)),
    }


def rgb_distance_dict(ref_rgb, new_rgb):
    """Compare sRGB means in 0..1, returning distances on the report's 0..100 scale."""
    ref = np.asarray(ref_rgb, dtype=np.float64)
    new = np.asarray(new_rgb, dtype=np.float64)
    if ref.shape != (3,) or new.shape != (3,):
        raise ValueError("ref_rgb and new_rgb must each have 3 values")

    dr, dg, db = (new - ref) * 100.0
    red_mean_8bit = (ref[0] + new[0]) * 255.0 / 2.0
    return {
        "sRGB Euclidean": float(np.sqrt(dr ** 2 + dg ** 2 + db ** 2)),
        "sRGB redmean": float(np.sqrt(
            (2.0 + red_mean_8bit / 256.0) * dr ** 2
            + 4.0 * dg ** 2
            + (2.0 + (255.0 - red_mean_8bit) / 256.0) * db ** 2
        )),
    }


def _as_rgb(image: np.ndarray) -> np.ndarray:
    """Convert grayscale or RGB image-like input to a floating-point RGB array."""
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=-1)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    return array.astype(np.float32)


def _summarize_metric_map(values: np.ndarray) -> dict[str, float]:
    """Return the raw statistical summary for a region. This is kept visible so
    the output remains verifiable and audit-friendly.
    """
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return {"mean": 0.0, "std": 0.0, "max": 0.0, "median": 0.0, "n_pixels": 0.0}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "max": float(np.max(values)),
        "median": float(np.median(values)),
        "n_pixels": float(values.size),
    }


def describe_region_change(metrics: dict[str, float], region_name: str = "region") -> str:
    """Translate the numerical metrics into plain-language conservation notes.

    The app reports both the science metric (ΔE00) and the underlying Lab-direction
    components: lightness (L*) and yellow-blue shift (b*). This makes the result
    understandable to a new user without requiring them to decode the raw arrays.
    """
    mean_delta = float(metrics.get("mean", 0.0))
    dL = float(metrics.get("dL_median", metrics.get("dL_mean", 0.0)))
    db = float(metrics.get("db_median", metrics.get("db_mean", 0.0)))

    brightness = "unchanged"
    if dL > 0.5:
        brightness = "lighter"
    elif dL < -0.5:
        brightness = "darker"

    yellowing = "unchanged"
    if db > 0.5:
        yellowing = "more yellow"
    elif db < -0.5:
        yellowing = "more blue"

    return (
        f"{region_name.title()}: mean colour change {mean_delta:.2f} ΔE00; "
        f"brightness change {dL:.2f} L* ({brightness}); "
        f"yellow-blue shift {db:.2f} b* ({yellowing})."
    )


def image_avg(image, mask):
    """Return the masked per-channel mean, or zero when the mask is empty."""
    pixel_count = np.sum(mask)/3
    masked_image = image*mask

    if pixel_count == 0:
        return masked_image.reshape(-1, masked_image.shape[-1]).sum(axis=0, dtype=np.float64)*0
    else:
        return masked_image.reshape(-1, masked_image.shape[-1]).sum(axis=0, dtype=np.float64)/pixel_count

CIELAB_L_RANGE = 100.0
CIELAB_AB_RANGE = 128.0


def _ceilab_channel_scale(op) -> np.ndarray:
    """Per-channel multipliers mapping L* (0..100) to 0..L scale and a*/b* (-128..128) to -ab scale..ab scale."""
    ab = op.ceilab_ab_scale / CIELAB_AB_RANGE
    return np.array([op.ceilab_l_scale / CIELAB_L_RANGE, ab, ab])


def _scale_decimals(scale) -> int:
    """Decimal places giving about three significant digits for values spanning 0..scale."""
    return max(0, round(3 - math.log10(max(float(scale), 1e-9))))


def _channel_decimals(op, space):
    """Per-channel decimal places for a colour space, plus the fixed ΔE decimal places."""
    if space == "sRGB":
        return (_scale_decimals(op.srgb_scale),) * 3, op.dec_places
    ab = _scale_decimals(op.ceilab_ab_scale)
    return (_scale_decimals(op.ceilab_l_scale), ab, ab), op.dec_places


def _ceilab_scale_heading(op, dec_place) -> dict:
    l_dp, ab_dp = dec_place[0], dec_place[1]
    return {
        "(L* Scale": f"{0.0:.{l_dp}f} to {op.ceilab_l_scale:.{l_dp}f})",
        "(a*b* Scale": f"{-op.ceilab_ab_scale:.{ab_dp}f} to {op.ceilab_ab_scale:.{ab_dp}f})",
    }


def image_avg_sd(image, mask, check_cancelled: Callable[[], None] | None = None):
    """
    Per-channel mean and standard deviation of `image`
    over the unmasked pixels.
    image : (H, W, C), e.g. an RGB/Lab image or the difference between two images
    mask  : (H, W, C), 0/1, all channels equal
    Returns (avg, sd), each of shape (C,). Zeros if the mask is empty.
    
    For individual images:
        avg is the average colour
        SD is a measure of how uniform the image is (0 = completely uniform, e.g. smooth paper)
    For a differenced image (A-B):
        avg is the average colour change
        SD is a measure of how uniformly the image has changed (0 = same change everywhere)
    """
    channel_count = image.shape[-1]
    if check_cancelled is not None:
        check_cancelled()
    pixel_count = np.sum(mask) / channel_count

    if pixel_count == 0:
        return np.zeros(channel_count), np.zeros(channel_count)

    flat_image = image.reshape(-1, channel_count)
    flat_mask = np.asarray(mask).reshape(-1, channel_count)

    average = (flat_image * flat_mask).sum(axis=0, dtype=np.float64) / pixel_count
    if check_cancelled is not None:
        check_cancelled()
    squared_deviation = ((flat_image - average) ** 2) * flat_mask
    if check_cancelled is not None:
        check_cancelled()
    standard_deviation = np.sqrt(squared_deviation.sum(axis=0, dtype=np.float64) / pixel_count)
    return average, standard_deviation

def grid_averages(image_tiles, mask_tiles):
    """
    Calculate masked mean colours for each tile; return shape (y, x, 3).
    """
    y = len(image_tiles)
    x = len(image_tiles[0])
    
    averages = np.empty((y, x, 3))

    for j in range(y):
        for i in range(x):
            averages[j, i] = image_avg(image_tiles[j][i], mask_tiles[j][i])
    return averages


def _bounds(n_pixels, n_tiles):
    """Tile edges along one axis, identical to those used in split_image."""
    return np.array([i * n_pixels // n_tiles for i in range(n_tiles + 1)])


def split_image(img, x, y):
    """
    Split an image (H, W, ...) into a grid of x sub-images across and y down.
    Returns a nested list indexed [row][column].
    """
    img = np.asarray(img)
    h, w = img.shape[:2]
    if not (1 <= x <= w and 1 <= y <= h):
        raise ValueError(f"x must be 1..{w} and y must be 1..{h}")

    xs = _bounds(w, x)
    ys = _bounds(h, y)

    return [[img[ys[j]:ys[j + 1], xs[i]:xs[i + 1]] for i in range(x)]
            for j in range(y)]


def upscale_blocky(avgs, height, width, dtype=np.float32):
    """
    Expand a (y, x, 3) grid of tile colours to (height, width, 3),
    filling each tile's area with its colour.
    """
    avgs = np.asarray(avgs, dtype=dtype)
    y, x = avgs.shape[:2]
    row_counts = np.diff(_bounds(height, y))   # pixel rows in each tile row
    col_counts = np.diff(_bounds(width, x))    # pixel columns in each tile column
    return np.repeat(np.repeat(avgs, row_counts, axis=0), col_counts, axis=1)


def _interp_weights(n_pixels, n_tiles):
    """For each pixel along an axis: the two neighbouring tile indices and the blend weight."""
    edges = _bounds(n_pixels, n_tiles)
    centres = (edges[:-1] + edges[1:]) / 2.0          # tile centres, in pixel units
    px = np.arange(n_pixels) + 0.5                    # pixel centres
    # Fractional tile index of each pixel (clamped to the first/last tile at the borders)
    f = np.interp(px, centres, np.arange(n_tiles))
    i0 = np.clip(np.floor(f).astype(int), 0, max(n_tiles - 2, 0))
    i1 = np.minimum(i0 + 1, n_tiles - 1)
    t = f - i0
    return i0, i1, t


def upscale_smooth(avgs, height, width, dtype=np.float32):
    """
    Expand a (y, x, 3) grid of tile colours to (height, width, 3) with
    bilinear interpolation, treating each tile colour as the colour at
    the centre of that tile. Pixels beyond the outermost tile centres
    take the nearest tile's colour.
    """
    avgs = np.asarray(avgs, dtype=dtype)
    y, x = avgs.shape[:2]

    c0, c1, tx = _interp_weights(width, x)
    r0, r1, ty = _interp_weights(height, y)
    tx = tx.astype(dtype)[None, :, None]
    ty = ty.astype(dtype)[:, None, None]

    # Blend horizontally first: (y, width, 3)
    horiz = avgs[:, c0, :] * (1 - tx) + avgs[:, c1, :] * tx
    # Then vertically: (height, width, 3)
    return horiz[r0] * (1 - ty) + horiz[r1] * ty

def compare_b1_b2_a(
    b1, b2, a, b1_pm, b2_pm, a_pm, b1_im, b2_im, a_im, use_masks,
    scale=1.0, delta_e=False, delta_e_fn=delta_e_dict,
    check_cancelled: Callable[[], None] | None = None,
    progress: Callable[[str], None] | None = None,
    colour_space: str = "",
):
    """Compare masked before and after colour statistics and optional colour distances."""
    out_data = dict()
    
    if progress is not None:
        progress(f"Analysing {colour_space} paper: Before Image 1")
    b1p_avg, b1p_sd = image_avg_sd(b1,b1_pm,check_cancelled)
    if progress is not None:
        progress(f"Analysing {colour_space} paper: Before Image 2")
    b2p_avg, b2p_sd = image_avg_sd(b2,b2_pm,check_cancelled)
    if progress is not None:
        progress(f"Analysing {colour_space} paper: After Image")
    ap_avg,  ap_sd  = image_avg_sd(a,a_pm,check_cancelled)

    if delta_e:
        delta_e_paper_b1 = delta_e_fn(b1p_avg,ap_avg)
        delta_e_paper_b2 = delta_e_fn(b2p_avg,ap_avg)
        delta_e_paper_avg  = {k: (delta_e_paper_b1[k] + delta_e_paper_b2[k]) / 2.0 for k in delta_e_paper_b1}
        delta_e_paper_diff = {k: abs(delta_e_paper_b1[k] - delta_e_paper_b2[k]) for k in delta_e_paper_b1}

    b1p_avg *= scale
    b2p_avg *= scale
    ap_avg  *= scale
    b1p_sd  *= scale
    b2p_sd  *= scale
    ap_sd   *= scale
    
    bp_avg, bp_sd = (b1p_avg+b2p_avg)/2.0, (b1p_sd+b2p_sd)/2.0
    bp_avg_diff, bp_sd_diff = abs(b1p_avg-b2p_avg), abs(b1p_sd-b2p_sd)

    comp_avg_p_1, comp_sd_p_1 = ap_avg - b1p_avg, ap_sd - b1p_sd
    comp_avg_p_2, comp_sd_p_2 = ap_avg - b2p_avg, ap_sd - b2p_sd
    comp_avg_p,   comp_sd_p   = ap_avg - bp_avg,  ap_sd - bp_sd

    out_data["paper"] = {
        "before": {
            "avg": bp_avg,
            "sd" : bp_sd
        },
        "after": {
            "avg": ap_avg,
            "sd" : ap_sd
        },
        "change": {
            "avg": comp_avg_p,
            "sd" : comp_sd_p
        },
        "plus_minus": {
            "avg": bp_avg_diff,
            "sd" : bp_sd_diff
        }
    }

    if delta_e:
        out_data["paper"].update({
            "delta_e": {
                "avg": delta_e_paper_avg,
                "plus_minus": delta_e_paper_diff
            }
        })


    if use_masks:
        if progress is not None:
            progress(f"Analysing {colour_space} ink: Before Image 1")
        b1i_avg, b1i_sd = image_avg_sd(b1,b1_im,check_cancelled)
        if progress is not None:
            progress(f"Analysing {colour_space} ink: Before Image 2")
        b2i_avg, b2i_sd = image_avg_sd(b2,b2_im,check_cancelled)
        if progress is not None:
            progress(f"Analysing {colour_space} ink: After Image")
        ai_avg,  ai_sd  = image_avg_sd(a,a_im,check_cancelled)

        if delta_e:
            delta_e_ink_b1 = delta_e_fn(b1i_avg,ai_avg)
            delta_e_ink_b2 = delta_e_fn(b2i_avg,ai_avg)
            delta_e_ink_avg  = {k: (delta_e_ink_b1[k] + delta_e_ink_b2[k]) / 2.0 for k in delta_e_ink_b1}
            delta_e_ink_diff = {k: abs(delta_e_ink_b1[k] - delta_e_ink_b2[k]) for k in delta_e_ink_b1}

        b1i_avg *= scale
        b2i_avg *= scale
        ai_avg *= scale
        b1i_sd *= scale
        b2i_sd *= scale
        ai_sd *= scale

        
        bi_avg, bi_sd = (b1i_avg+b2i_avg)/2.0, (b1i_sd+b2i_sd)/2.0
        bi_avg_diff, bi_sd_diff = abs(b1i_avg-b2i_avg), abs(b1i_sd-b2i_sd)

        comp_avg_i_1, comp_sd_i_1 = ai_avg - b1i_avg, ai_sd - b1i_sd
        comp_avg_i_2, comp_sd_i_2 = ai_avg - b2i_avg, ai_sd - b2i_sd
        comp_avg_i,   comp_sd_i   = ai_avg - bi_avg,  ai_sd - bi_sd

        out_data["ink"] = {
            "before": {
                "avg": bi_avg,
                "sd" : bi_sd
            },
            "after": {
                "avg": ai_avg,
                "sd" : ai_sd
            },
            "change": {
                "avg": comp_avg_i,
                "sd" : comp_sd_i
            },
            "plus_minus": {
                "avg": bi_avg_diff/2.0,
                "sd" : bi_sd_diff/2.0
            }
        }

        if delta_e:
            out_data["ink"].update({
                "delta_e": {
                    "avg": delta_e_ink_avg,
                    "plus_minus": delta_e_ink_diff
                }
            })

    return out_data


def format_data_out(raw_data, paper_diff_text, ink_diff_text, c0, c1, c2, use_masks, dec_place, delta_e, delta_e_heading="Perceptual Colour Difference (ΔE)"):
    """Format region statistics and colour differences for the results report."""
    format_out = dict()

    format_out = {
        f"{"Paper" if use_masks else "Whole image"}": {
            "Before": {
                "Colour Average": {
                    c0: f"{raw_data["paper"]["before"]["avg"][0]:{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["avg"][0]/2.0:.{dec_place}f})",
                    c1: f"{raw_data["paper"]["before"]["avg"][1]:{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["avg"][1]/2.0:.{dec_place}f})",
                    c2: f"{raw_data["paper"]["before"]["avg"][2]:{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["avg"][2]/2.0:.{dec_place}f})"
                },
                "Colour Standard Deviation": {
                    c0: f"{raw_data["paper"]["before"]["sd"][0]:{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["sd"][0]/2.0:.{dec_place}f})",
                    c1: f"{raw_data["paper"]["before"]["sd"][1]:{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["sd"][1]/2.0:.{dec_place}f})",
                    c2: f"{raw_data["paper"]["before"]["sd"][2]:{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["sd"][2]/2.0:.{dec_place}f})"
                }
            },
            "After": {
                "Colour Average": {
                    c0: f"{raw_data["paper"]["after"]["avg"][0]:{4+dec_place}.{dec_place}f}",
                    c1: f"{raw_data["paper"]["after"]["avg"][1]:{4+dec_place}.{dec_place}f}",
                    c2: f"{raw_data["paper"]["after"]["avg"][2]:{4+dec_place}.{dec_place}f}"
                },
                "Colour Standard Deviation": {
                    c0: f"{raw_data["paper"]["after"]["sd"][0]:{4+dec_place}.{dec_place}f}",
                    c1: f"{raw_data["paper"]["after"]["sd"][1]:{4+dec_place}.{dec_place}f}",
                    c2: f"{raw_data["paper"]["after"]["sd"][2]:{4+dec_place}.{dec_place}f}"
                }
            },
            "Change": {
                "Colour Average": {
                    c0: f"{raw_data["paper"]["change"]["avg"][0]:+{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["avg"][0]/2.0:.{dec_place}f})",
                    c1: f"{raw_data["paper"]["change"]["avg"][1]:+{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["avg"][1]/2.0:.{dec_place}f})",
                    c2: f"{raw_data["paper"]["change"]["avg"][2]:+{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["avg"][2]/2.0:.{dec_place}f})"
                },
                "Colour Standard Deviation": {
                    c0: f"{raw_data["paper"]["change"]["sd"][0]:+{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["sd"][0]/2.0:.{dec_place}f})",
                    c1: f"{raw_data["paper"]["change"]["sd"][1]:+{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["sd"][1]/2.0:.{dec_place}f})",
                    c2: f"{raw_data["paper"]["change"]["sd"][2]:+{4+dec_place}.{dec_place}f}  (±{raw_data["paper"]["plus_minus"]["sd"][2]/2.0:.{dec_place}f})"
                },
                "Summary": {
                    c0: paper_diff_text[0],
                    c1: paper_diff_text[1],
                    c2: paper_diff_text[2]
                }
            }
        }
    }

    if delta_e:
        format_out[f"{"Paper" if use_masks else "Whole image"}"]["Change"].update(
            {
                delta_e_heading: {
                    name.ljust(6): f"{value:{3+dec_place}.{dec_place}f}  (±{raw_data['paper']['delta_e']['plus_minus'][name]/2.0:.{dec_place}f})"
                    for name, value in raw_data["paper"]["delta_e"]["avg"].items()
                }
            }
        )


    if use_masks:
        format_out.update({
            f"Ink": {
                "Before": {
                    "Colour Average": {
                        c0: f"{raw_data["ink"]["before"]["avg"][0]:{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["avg"][0]/2.0:.{dec_place}f})",
                        c1: f"{raw_data["ink"]["before"]["avg"][1]:{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["avg"][1]/2.0:.{dec_place}f})",
                        c2: f"{raw_data["ink"]["before"]["avg"][2]:{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["avg"][2]/2.0:.{dec_place}f})"
                    },
                    "Colour Standard Deviation": {
                        c0: f"{raw_data["ink"]["before"]["sd"][0]:{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["sd"][0]/2.0:.{dec_place}f})",
                        c1: f"{raw_data["ink"]["before"]["sd"][1]:{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["sd"][1]/2.0:.{dec_place}f})",
                        c2: f"{raw_data["ink"]["before"]["sd"][2]:{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["sd"][2]/2.0:.{dec_place}f})"
                    }
                },
                "After": {
                    "Colour Average": {
                        c0: f"{raw_data["ink"]["after"]["avg"][0]:{4+dec_place}.{dec_place}f}",
                        c1: f"{raw_data["ink"]["after"]["avg"][1]:{4+dec_place}.{dec_place}f}",
                        c2: f"{raw_data["ink"]["after"]["avg"][2]:{4+dec_place}.{dec_place}f}"
                    },
                    "Colour Standard Deviation": {
                        c0: f"{raw_data["ink"]["after"]["sd"][0]:{4+dec_place}.{dec_place}f}",
                        c1: f"{raw_data["ink"]["after"]["sd"][1]:{4+dec_place}.{dec_place}f}",
                        c2: f"{raw_data["ink"]["after"]["sd"][2]:{4+dec_place}.{dec_place}f}"
                    }
                },
                "Change": {
                    "Colour Average": {
                        c0: f"{raw_data["ink"]["change"]["avg"][0]:+{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["avg"][0]/2.0:.{dec_place}f})",
                        c1: f"{raw_data["ink"]["change"]["avg"][1]:+{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["avg"][1]/2.0:.{dec_place}f})",
                        c2: f"{raw_data["ink"]["change"]["avg"][2]:+{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["avg"][2]/2.0:.{dec_place}f})"
                    },
                    "Colour Standard Deviation": {
                        c0: f"{raw_data["ink"]["change"]["sd"][0]:+{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["sd"][0]/2.0:.{dec_place}f})",
                        c1: f"{raw_data["ink"]["change"]["sd"][1]:+{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["sd"][1]/2.0:.{dec_place}f})",
                        c2: f"{raw_data["ink"]["change"]["sd"][2]:+{4+dec_place}.{dec_place}f}  (±{raw_data["ink"]["plus_minus"]["sd"][2]/2.0:.{dec_place}f})"
                    },
                    "Summary": {
                        c0: ink_diff_text[0],
                        c1: ink_diff_text[1],
                        c2: ink_diff_text[2]
                    }
                }
            }
        })

        if delta_e:
            format_out["Ink"]["Change"].update(
                {
                    delta_e_heading: {
                        name.ljust(6): f"{value:{3+dec_place}.{dec_place}f}  (±{raw_data['ink']['delta_e']['plus_minus'][name]/2.0:.{dec_place}f})"
                        for name, value in raw_data["ink"]["delta_e"]["avg"].items()
                    }
                }
            )

    return format_out



def _image_names(before_count, after_count, suffix=""):
    """Name each image ("b1".., "a1"..); a group is only numbered when it holds several images."""
    if before_count == 1 and after_count == 0:
        return {"b1": "Image"}
    names = {}
    for group, prefix, count in (("Before", "b", before_count), ("After", "a", after_count)):
        for index in range(1, count + 1):
            names[f"{prefix}{index}"] = f"{group}{suffix}" if count == 1 else f"{group}{suffix} {index}"
    return names


def _half_range(values):
    """Return half the spread of the replicate values, or None for a single value."""
    if len(values) < 2:
        return None
    return (np.max(values, axis=0) - np.min(values, axis=0)) / 2


def _combine_uncertainties(*uncertainties):
    """Add independent uncertainties in quadrature, ignoring those that are unavailable."""
    present = [value for value in uncertainties if value is not None]
    if not present:
        return None
    return np.sqrt(sum(np.square(value) for value in present))


def _compare_configured_images(images, paper_masks, ink_masks, use_masks, before_keys, after_keys,
                               scale, distance_fn, check_cancelled, progress, colour_space):
    """Calculate region statistics and paired distances for any number of before and after images."""
    output = {}
    for region, masks in (("paper", paper_masks), ("ink", ink_masks)):
        if region == "ink" and not use_masks:
            continue
        measurements = {}
        for key in before_keys + after_keys:
            if progress is not None:
                progress(f"Analysing {colour_space} {region}: {key.upper()}")
            measurements[key] = image_avg_sd(images[key], masks[key], check_cancelled)

        def summarize(keys, index):
            values = [measurements[key][index] * scale for key in keys]
            return sum(values) / len(values), _half_range(values)

        region_data = {}
        for index, name in enumerate(("avg", "sd")):
            before, before_pm = summarize(before_keys, index)
            if not after_keys:
                region_data.setdefault("image", {})[name] = before
                region_data["image"][name + "_pm"] = before_pm
                continue
            after, after_pm = summarize(after_keys, index)
            for section, value, uncertainty in (
                ("before", before, before_pm),
                ("after", after, after_pm),
                ("change", after - before, _combine_uncertainties(before_pm, after_pm)),
            ):
                region_data.setdefault(section, {})[name] = value
                region_data[section][name + "_pm"] = uncertainty

        if not after_keys:
            output[region] = region_data
            continue
        distances = [
            distance_fn(measurements[before][0], measurements[after][0])
            for before in before_keys for after in after_keys
        ]
        region_data["delta_e"] = {}
        for name in distances[0]:
            values = [item[name] for item in distances]
            region_data["delta_e"][name] = (sum(values) / len(values), _half_range(values))
        output[region] = region_data
    return output


def _format_configured_data(raw_data, paper_text, ink_text, channels, use_masks,
                            channel_dps, delta_e_heading, delta_e_dp=1):
    """Format region statistics, omitting unavailable replicate uncertainties.

    channel_dps gives the decimal places for each channel; delta_e_dp is used for ΔE values.
    """
    result = {}

    def format_value(value, uncertainty, dp, signed=False):
        prefix = "+" if signed else ""
        text = f"{value:{prefix}{3 + dp}.{dp}f}"
        if uncertainty is not None:
            text += f"  (±{uncertainty:.{dp}f})"
        return text

    for region, heading, summary in (
        ("paper", "Paper" if use_masks else "Whole image", paper_text),
        ("ink", "Ink", ink_text),
    ):
        if region == "ink" and not use_masks:
            continue
        data = raw_data[region]
        output = result[heading] = {}
        sections = ("image",) if "image" in data else ("before", "after", "change")
        for section in sections:
            section_data = output[section.title()] = {}
            for field, label in (("avg", "Colour Average"), ("sd", "Colour Standard Deviation")):
                values = data[section][field]
                uncertainties = data[section][field + "_pm"]
                section_data[label] = {
                    channel: format_value(values[index], None if uncertainties is None else uncertainties[index],
                                          channel_dps[index], signed=section == "change")
                    for index, channel in enumerate(channels)
                }
            if section == "change":
                section_data["Summary"] = dict(zip(channels, summary))
                section_data[delta_e_heading] = {
                    name.ljust(6): format_value(value, uncertainty, delta_e_dp)
                    for name, (value, uncertainty) in data["delta_e"].items()
                }
    return result


def heatmap_report_statistics(before_images, after_images, options, masks, report, check_cancelled=None):
    """Prepare report-equivalent statistics for each heatmap metric and region."""
    images = {f"b{index}": image for index, image in enumerate(before_images, start=1)}
    images.update({f"a{index}": image for index, image in enumerate(after_images, start=1)})
    before_keys = [key for key in images if key.startswith("b")]
    after_keys = [key for key in images if key.startswith("a")]
    if masks is None:
        regions = {"both": None}
    else:
        paper, ink = masks
        regions = {"both": paper | ink, "paper": paper, "ink": ink}
    results = {region: {} for region in regions}
    selected = set(options.heatmap_metrics)
    for space, channels, metrics, heading, distance_heading, distance_fn in (
        ("sRGB", ("R", "G", "B"), HEATMAP_METRICS[:2] + HEATMAP_METRICS[6:9],
         "Overall change in sRGB colour space", "Colour Difference (sRGB)", rgb_distance_dict),
        ("CEILAB", ("L*", "a*", "b*"), HEATMAP_METRICS[2:6] + HEATMAP_METRICS[9:12],
         "Overall change in CEILAB (L*a*b*) colour space", "Perceptual Colour Difference (ΔE)", delta_e_dict),
    ):
        requested = selected.intersection(metrics)
        if not requested:
            continue
        pixels = None
        for region, mask in regions.items():
            if check_cancelled is not None:
                check_cancelled()
            if mask is not None and not np.any(mask):
                results[region] = None
                continue
            report_region = "Whole image" if masks is None else region.title()
            data = report.get(heading, {}).get(report_region)
            if data is None:
                if pixels is None:
                    pixel_space = "rgb" if space == "sRGB" else "lab"
                    pixels = {key: image.get_pixels(pixel_space) for key, image in images.items()}
                shape = next(iter(pixels.values())).shape
                region_mask = np.ones(shape, dtype=bool) if mask is None else np.broadcast_to(mask[..., None], shape)
                region_masks = dict.fromkeys(images, region_mask)
                scale = options.srgb_scale if space == "sRGB" else _ceilab_channel_scale(options)
                raw = _compare_configured_images(
                    pixels, region_masks, region_masks, False, before_keys, after_keys,
                    scale, distance_fn, check_cancelled, None, space,
                )
                channel_dps, delta_dp = _channel_decimals(options, space)
                data = _format_configured_data(
                    raw, (), (), channels, False, channel_dps, distance_heading, delta_dp,
                )["Whole image"]
            for metric in requested:
                if metric in CHANNEL_METRICS:
                    results[region][metric] = {
                        section: (
                            data[section]["Colour Average"][metric].strip(),
                            data[section]["Colour Standard Deviation"][metric].strip(),
                        )
                        for section in ("Before", "After", "Change")
                    }
                else:
                    results[region][metric] = {
                        "Change": (data["Change"][distance_heading][metric.ljust(6)].strip(), None),
                    }
    return results


def heatmap_display_statistics(heatmaps, masks, check_cancelled=None):
    """Return the average and SD of each heatmap over each region as {region: {(metric, absolute): (avg, sd)}}.

    Channel heatmaps are also summarised as absolute values, matching the display option.
    """
    if masks is None:
        regions = {"both": None}
    else:
        paper, ink = masks
        regions = {"both": paper | ink, "paper": paper, "ink": ink}
    results = {region: {} for region in regions}
    for region, mask in regions.items():
        for metric, values in heatmaps.items():
            if check_cancelled is not None:
                check_cancelled()
            included = values if mask is None else values[mask]
            included = included[np.isfinite(included)]
            for absolute in ((False, True) if metric in CHANNEL_METRICS else (False,)):
                if included.size == 0:
                    results[region][(metric, absolute)] = None
                    continue
                data = np.abs(included) if absolute else included
                results[region][(metric, absolute)] = (float(np.mean(data)), float(np.std(data)))
    return results


def _image_report_data(image, paper_mask, ink_mask):
    """Summarise the image dimensions and paper/ink mask coverage."""
    pixels = image.get_pixels("rgb")
    total = np.prod(pixels.shape[:2])
    paper = np.sum(paper_mask) / 3
    ink = np.sum(ink_mask) / 3
    unused = total - np.sum(np.maximum(paper_mask, ink_mask)) / 3
    both = np.sum(np.minimum(paper_mask, ink_mask)) / 3
    return {
        "Image Array Shape": pixels.shape,
        "Resolution": str(pixels.shape[0]) + "x" + str(pixels.shape[1]),
        "Total Pixels": str(total),
        "Paper Mask Array Shape": paper_mask.shape,
        "Paper Pixels": str(paper),
        "Paper Percentage": str(paper / total * 100.0),
        "Ink Mask Array Shape": ink_mask.shape,
        "Ink Pixels": str(ink),
        "Ink Percentage": str(ink / total * 100.0),
        "Unused Pixels": str(unused),
        "Unused Percentage": str(unused / total * 100.0),
        "Pixels in Both": str(both),
        "Pixels in Both Percentage": str(both / total * 100.0),
    }


def image_data_section(images, paper_mask, ink_mask, check_cancelled=None):
    """Build the report's "Image Data" section, keyed by a title naming each image."""
    section = {}
    for key, image in images.items():
        if check_cancelled is not None:
            check_cancelled()
        title = "Image" if len(images) == 1 else f"{'Before' if key[0] == 'b' else 'After'} image {key[1:]}"
        file_name = os.path.basename(image.file_path) if getattr(image, "file_path", None) else ""
        if file_name:
            title = f"{title} ({file_name})"
        section[title] = _image_report_data(image, paper_mask[key], ink_mask[key])
    return section


TABLE_VALUE_COLUMNS = (
    "R", "G", "B", "R SD", "G SD", "B SD",
    "L*", "a*", "b*", "L* SD", "a* SD", "b* SD",
    "sRGB Euclidean", "sRGB redmean", "ΔE76", "ΔE94", "ΔE2000", "ΔE CMC",
)
TABLE_COLUMNS = ("Image", "Image filename", "Mask", "Mask filename") + tuple(
    column for name in TABLE_VALUE_COLUMNS for column in (name, name + "+-")
)


def _analysis_masks(images, op):
    """Return the per-image paper and ink masks the analysis uses (full masks when masks are off)."""
    paper_mask = {key: np.ones_like(image.masks["paper"], dtype=bool) for key, image in images.items()}
    ink_mask = dict(paper_mask)
    if op.use_masks:
        paper_mask = {key: image.masks["paper"] for key, image in images.items()}
        ink_mask = {key: image.masks["ink"] for key, image in images.items()}
        if op.intersection_mask and len(images) > 1:
            if op.int_paper_mask is not None:
                paper_mask = {key: op.int_paper_mask for key in images}
            if op.int_ink_mask is not None:
                ink_mask = {key: op.int_ink_mask for key in images}
    return paper_mask, ink_mask


def _table_labels(before_count, after_count):
    """Name each image for the CSV tables ("Image", or "Before 1", "After 2", ...)."""
    if before_count == 1 and after_count == 0:
        return {"b1": "Image"}
    return {
        f"{prefix}{index}": f"{group} {index}"
        for group, prefix, count in (("Before", "b", before_count), ("After", "a", after_count))
        for index in range(1, count + 1)
    }


def _combined_mask_files(images, op):
    """Return the mask filenames merged into a combined mask, or "" when masks are not combined."""
    if not (op.use_masks and op.intersection_mask and len(images) > 1):
        return ""
    names = []
    for image in images.values():
        path = getattr(image, "mask_file_path", None)
        if path and os.path.basename(path) not in names:
            names.append(os.path.basename(path))
    return "; ".join(names)


IMAGE_DATA_COLUMNS = (
    "Image", "Image filename", "Mask filename", "Resolution", "Total Pixels",
    "Paper Pixels", "Paper Percentage", "Ink Pixels", "Ink Percentage",
    "Unused Pixels", "Unused Percentage", "Pixels in Both", "Pixels in Both Percentage",
)


def image_data_table(before_images, after_images, op) -> list[dict]:
    """Build one row of image and mask statistics per image file."""
    images = {f"b{index}": image for index, image in enumerate(before_images, start=1)}
    images.update({f"a{index}": image for index, image in enumerate(after_images, start=1)})
    labels = _table_labels(len(before_images), len(after_images))
    paper_mask, ink_mask = _analysis_masks(images, op)
    combined = _combined_mask_files(images, op)
    rows = []
    for key, image in images.items():
        data = _image_report_data(image, paper_mask[key], ink_mask[key])
        path = getattr(image, "file_path", None)
        mask_path = getattr(image, "mask_file_path", None) if op.use_masks else None
        row = {
            "Image": labels[key],
            "Image filename": os.path.basename(path) if path else "",
            "Mask filename": combined or (os.path.basename(mask_path) if mask_path else ""),
            "Resolution": data["Resolution"],
        }
        for name in IMAGE_DATA_COLUMNS[4:]:
            value = float(data[name])
            row[name] = f"{value:.2f}" if name.endswith("Percentage") else f"{value:.0f}"
        rows.append(row)
    return rows


def analysis_table(before_images, after_images, op, check_cancelled=None) -> list[dict]:
    """Build one row per image, average and change, keyed by TABLE_COLUMNS (unavailable cells are blank)."""
    if not before_images or not op.mean_comparison:
        return []
    images = {f"b{index}": image for index, image in enumerate(before_images, start=1)}
    images.update({f"a{index}": image for index, image in enumerate(after_images, start=1)})
    before_keys = [key for key in images if key.startswith("b")]
    after_keys = [key for key in images if key.startswith("a")]

    paper_mask, ink_mask = _analysis_masks(images, op)
    combined = _combined_mask_files(images, op)
    regions = [("Paper", paper_mask), ("Ink", ink_mask)] if op.use_masks else [("None", paper_mask)]

    spaces = []
    if op.rgb_comparison:
        spaces.append(("rgb", ("R", "G", "B"), op.srgb_scale, rgb_distance_dict, _channel_decimals(op, "sRGB")))
    if op.lab_comparison:
        spaces.append(("lab", ("L*", "a*", "b*"), _ceilab_channel_scale(op), delta_e_dict,
                       _channel_decimals(op, "CEILAB")))

    def label(group, key):
        if not after_keys and len(before_keys) == 1:
            return "Image"
        return f"{group} {key[1:]}"

    rows = []
    for region, masks in regions:
        region_rows = {}
        measurements = {}
        for space, _channels, _scale, _distance, _dps in spaces:
            pixels = {key: image.get_pixels(space) for key, image in images.items()}
            measurements[space] = {}
            for key in images:
                if check_cancelled is not None:
                    check_cancelled()
                measurements[space][key] = image_avg_sd(pixels[key], masks[key], check_cancelled)

        def new_row(name, key=None):
            row = dict.fromkeys(TABLE_COLUMNS, "")
            row["Image"] = name
            if key is not None:
                path = getattr(images[key], "file_path", None)
                row["Image filename"] = os.path.basename(path) if path else ""
                row["Mask"] = region
                mask_path = getattr(images[key], "mask_file_path", None) if op.use_masks else None
                row["Mask filename"] = combined or (os.path.basename(mask_path) if mask_path else "")
            else:
                row["Mask"] = region
                row["Mask filename"] = combined
            return row

        def fill(row, space, channels, dps, avg, avg_pm, sd, sd_pm):
            for index, channel in enumerate(channels):
                for name, value, pm in ((channel, avg, avg_pm), (channel + " SD", sd, sd_pm)):
                    row[name] = f"{value[index]:.{dps[index]}f}"
                    if pm is not None:
                        row[name + "+-"] = f"{pm[index]:.{dps[index]}f}"

        def group_rows(group, keys):
            group_data = []
            for key in keys:
                row = new_row(label(group, key), key)
                for space, channels, scale, _distance, (dps, _delta_dp) in spaces:
                    avg, sd = (value * scale for value in measurements[space][key])
                    fill(row, space, channels, dps, avg, None, sd, None)
                rows.append(row)
            if not after_keys and len(before_keys) == 1:
                return None
            average = new_row(f"{group} avg")
            summary = {}
            for space, channels, scale, _distance, (dps, _delta_dp) in spaces:
                values = [[value * scale for value in measurements[space][key]] for key in keys]
                avg = sum(item[0] for item in values) / len(values)
                sd = sum(item[1] for item in values) / len(values)
                avg_pm = _half_range([item[0] for item in values])
                sd_pm = _half_range([item[1] for item in values])
                fill(average, space, channels, dps, avg, avg_pm, sd, sd_pm)
                summary[space] = (avg, avg_pm, sd, sd_pm)
            rows.append(average)
            return summary

        before_summary = group_rows("Before", before_keys)
        if not after_keys:
            continue
        after_summary = group_rows("After", after_keys)
        change = new_row("Change")
        for space, channels, _scale, distance_fn, (dps, delta_dp) in spaces:
            b_avg, b_avg_pm, b_sd, b_sd_pm = before_summary[space]
            a_avg, a_avg_pm, a_sd, a_sd_pm = after_summary[space]
            fill(change, space, channels, dps, a_avg - b_avg, _combine_uncertainties(b_avg_pm, a_avg_pm),
                 a_sd - b_sd, _combine_uncertainties(b_sd_pm, a_sd_pm))
            distances = [
                distance_fn(measurements[space][before][0], measurements[space][after][0])
                for before in before_keys for after in after_keys
            ]
            for name in distances[0]:
                values = [item[name] for item in distances]
                change[name] = f"{sum(values) / len(values):.{delta_dp}f}"
                pm = _half_range(values)
                if pm is not None:
                    change[name + "+-"] = f"{pm:.{delta_dp}f}"
        rows.append(change)
    return rows


def image_analysis(
    before_images: list[image_data_colour],
    after_images: list[image_data_colour],
    op: analysis_options,
    progress: Callable[[str], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> dict:
    """Analyse any number of before images (at least one) and after images and return the formatted report.

    Without after images only the image data and colour statistics are reported. Otherwise the
    before and after images are each averaged (with half their spread as the uncertainty) and compared.
    If provided, progress is called with each task's description as it starts.
    check_cancelled may raise to stop the analysis between expensive operations.
    """
    if not before_images:
        raise ValueError("At least one before image is required.")
    images = {f"b{index}": image for index, image in enumerate(before_images, start=1)}
    images.update({f"a{index}": image for index, image in enumerate(after_images, start=1)})
    before_keys = [key for key in images if key.startswith("b")]
    after_keys = [key for key in images if key.startswith("a")]
    compare = bool(after_keys)

    if check_cancelled is not None:
        check_cancelled()
    if progress is not None:
        progress("Preparing masks and image data")
    results = {}
    if op.show_analysis_options:
        results["Analysis Options"] = op.to_dict()

    paper_mask = {}
    ink_mask = {}
    for key, image in images.items():
        if check_cancelled is not None:
            check_cancelled()
        paper = image.masks["paper"]
        ink = image.masks["ink"]
        if not op.use_masks:
            paper = np.ones_like(paper, dtype=bool)
            ink = np.ones_like(ink, dtype=bool)
        paper_mask[key] = paper
        ink_mask[key] = ink
    if op.use_masks and op.intersection_mask and len(images) > 1:
        if op.int_paper_mask is not None:
            paper_mask = {key: op.int_paper_mask for key in images}
        if op.int_ink_mask is not None:
            ink_mask = {key: op.int_ink_mask for key in images}

    if check_cancelled is not None:
        check_cancelled()
    if progress is not None:
        progress("Summarising mask data")
    if op.show_image_data:
        if progress is not None:
            progress("Compiling image data")
        results["Image Data"] = image_data_section(images, paper_mask, ink_mask, check_cancelled)

    for enabled, space, channels, distance_fn in (
        (op.rgb_comparison, "sRGB", ("R", "G", "B"), rgb_distance_dict),
        (op.lab_comparison, "CEILAB", ("L*", "a*", "b*"), delta_e_dict),
    ):
        if not enabled:
            continue
        if progress is not None:
            progress(f"Analysing {space} colours")
        channel_dps, delta_e_dp = _channel_decimals(op, space)
        if space == "sRGB":
            heading = "Overall change in sRGB colour space" if compare else "sRGB colour space"
            scale = op.srgb_scale
            results[heading] = {"(Scale": f"{0.0:.{channel_dps[0]}f} to {scale:.{channel_dps[0]}f})"}
            pixels = {key: image.get_pixels("rgb") for key, image in images.items()}
            describe, delta_e_heading = describe_rgb_change, "Colour Difference (sRGB)"
        else:
            heading = "Overall change in CEILAB (L*a*b*) colour space" if compare else "CEILAB (L*a*b*) colour space"
            scale = _ceilab_channel_scale(op)
            results[heading] = _ceilab_scale_heading(op, channel_dps)
            pixels = {key: image.get_pixels("lab") for key, image in images.items()}
            describe, delta_e_heading = describe_lab_change, "Perceptual Colour Difference (ΔE)"
        if not op.mean_comparison:
            continue
        raw = _compare_configured_images(
            pixels, paper_mask, ink_mask, op.use_masks, before_keys, after_keys,
            scale, distance_fn, check_cancelled, progress, space,
        )
        paper_text = ink_text = ()
        if compare:
            paper_text = describe(raw["paper"]["change"]["avg"] / scale)
            ink_text = describe(raw["ink"]["change"]["avg"] / scale) if op.use_masks else ["", "", ""]
        results[heading].update(_format_configured_data(
            raw, paper_text, ink_text, channels, op.use_masks, channel_dps,
            delta_e_heading if compare else "", delta_e_dp))
    if check_cancelled is not None:
        check_cancelled()
    return results
