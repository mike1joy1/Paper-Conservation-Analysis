"""Normal map analysis for surface topography comparison.

This module provides vectorized computation of surface metrics from normal maps,
including roughness (spherical variance), macro-tilt, mean curvature, and
angular deviation. It enforces the critical rule: compute-then-average for
high-frequency metrics to prevent artificial smoothing from scan jitter.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = [
    "load_normal_map",
    "normalize_normals",
    "compute_roughness",
    "compute_macro_tilt",
    "compute_mean_curvature",
    "compute_angular_deviation",
    "aggregate_normal_maps",
    "aggregate_normals_with_masks",
    "compute_summary_statistics",
]


def load_normal_map(
    path: str,
    invert_y: bool = False,
) -> np.ndarray:
    """Load a normal map image and convert to unit normal vectors.
    
    Loads 8-bit (uint8) or 16-bit (uint16) images without ICC/gamma distortion,
    unpacking RGB [0, 1] to unit vectors n = normalize(2.0 * rgb - 1.0).
    
    Args:
        path: File path to the normal map image (PNG, TIFF, etc.)
        invert_y: If True, flip n[..., 1] *= -1.0 for DirectX convention
                  (default False for OpenGL +Y up)
    
    Returns:
        Normal map as float32 array of shape (H, W, 3) with unit vectors.
    """
    from skimage import io
    from pathlib import Path
    
    # Load image without color profile conversion
    image = io.imread(path)
    
    # Ensure RGB (drop alpha if present)
    if image.ndim == 2:
        raise ValueError(f"Expected RGB normal map, got grayscale at {path}")
    if image.shape[-1] == 4:
        image = image[..., :3]
    if image.shape[-1] != 3:
        raise ValueError(f"Expected RGB normal map, got shape {image.shape} at {path}")
    
    # Convert to float32 in [0, 1] range
    image_float = np.asarray(image, dtype=np.float32)
    if image.dtype.kind in {"u", "i"}:
        max_value = np.iinfo(image.dtype).max
        image_float = image_float / float(max_value)
    elif image_float.max() > 1.0:
        image_float = image_float / 255.0
    
    # Unpack RGB [0, 1] to normals [-1, 1]
    normals = 2.0 * image_float - 1.0
    
    # Normalize to unit vectors
    normals = normalize_normals(normals)
    
    # Apply Y inversion if DirectX convention is requested
    if invert_y:
        normals[..., 1] *= -1.0
        normals = normalize_normals(normals)
    
    return normals.astype(np.float32)


def normalize_normals(normals: np.ndarray) -> np.ndarray:
    """Normalize normal vectors to unit length.
    
    Args:
        normals: Array of shape (..., 3) with 3D vectors
    
    Returns:
        Normalized normals, with zero-magnitude vectors handled gracefully
    """
    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    result = normals / norms
    
    # Handle any remaining NaNs
    result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    return np.asarray(result, dtype=np.float32)


def compute_roughness(
    normals: np.ndarray,
    window_size: int = 9,
) -> np.ndarray:
    """Compute local surface roughness as spherical variance.
    
    Roughness is defined as V = 1 - R, where R = |mean(n)| is the magnitude
    of the mean normal vector within a local window. This captures texture
    due to surface microfacet variance.
    
    Args:
        normals: Normal map array of shape (H, W, 3) with unit vectors
        window_size: Size of local averaging window (pixels, should be odd)
    
    Returns:
        Roughness map of shape (H, W), values in [0, 1]
    """
    h, w, _ = normals.shape
    roughness = np.zeros((h, w), dtype=np.float32)
    
    # Compute mean normal components within window via uniform_filter
    for c in range(3):
        roughness_component = ndimage.uniform_filter(
            normals[..., c],
            size=window_size,
            mode='reflect'
        )
        roughness += roughness_component ** 2
    
    # R = magnitude of mean normal, V = 1 - R
    R = np.sqrt(np.clip(roughness, 0.0, 1.0))
    V = 1.0 - R
    
    return np.asarray(V, dtype=np.float32)


def compute_macro_tilt(
    normals: np.ndarray,
    sigma: float = 25.0,
) -> np.ndarray:
    """Compute macro tilt as the tilt angle from vertical.
    
    After spatial smoothing, computes alpha = arccos(clip(n_z, -1, 1)),
    giving the angle in degrees from the +Z (up) direction. The result is
    clamped to [0, 180] degrees.
    
    Args:
        normals: Normal map array of shape (H, W, 3) with unit vectors
        sigma: Gaussian smoothing sigma (pixels) for macro tilt estimation
    
    Returns:
        Tilt angle map of shape (H, W), values in [0, 180] degrees
    """
    # Smooth the normal field
    normals_smooth = np.zeros_like(normals)
    for c in range(3):
        normals_smooth[..., c] = ndimage.gaussian_filter(
            normals[..., c],
            sigma=sigma,
            mode='reflect'
        )
    
    # Re-normalize after smoothing
    normals_smooth = normalize_normals(normals_smooth)
    
    # Compute tilt angle: alpha = arccos(n_z)
    # Clamp to avoid numerical issues with arccos
    nz = np.clip(normals_smooth[..., 2], -1.0, 1.0)
    alpha = np.degrees(np.arccos(nz))
    
    # Clamp to valid range [0, 180]
    alpha = np.clip(alpha, 0.0, 180.0)
    
    return np.asarray(alpha, dtype=np.float32)


def compute_mean_curvature(
    normals: np.ndarray,
) -> np.ndarray:
    """Compute mean curvature magnitude from normal map.
    
    Uses the relationship H = -0.5 * (∂p/∂y + ∂q/∂x) where
    p = -n_x/n_z and q = -n_y/n_z are surface slopes (assuming n_z > 0).
    
    Args:
        normals: Normal map array of shape (H, W, 3) with unit vectors
    
    Returns:
        Mean curvature magnitude map of shape (H, W), typically in [-1, 1]
    """
    # Avoid division by zero
    nz = np.maximum(normals[..., 2], 1e-4)
    
    # Compute surface slopes
    p = -normals[..., 0] / nz
    q = -normals[..., 1] / nz
    
    # Compute gradients (using numpy.gradient for 2D)
    # gradient returns (∂/∂y, ∂/∂x) for input arranged as (y, x)
    dp_dy, dp_dx = np.gradient(p)
    dq_dy, dq_dx = np.gradient(q)
    
    # Mean curvature: H = -0.5 * (∂p/∂y + ∂q/∂x)
    H = -0.5 * (dp_dy + dq_dx)
    
    return np.asarray(H, dtype=np.float32)


def compute_angular_deviation(
    normals_before: np.ndarray,
    normals_after: np.ndarray,
    pre_blur_sigma: float = 0.0,
) -> np.ndarray:
    """Compute per-pixel angular deviation between two normal maps.
    
    Returns the angle θ between pairs of normal vectors, optionally after
    smoothing with a pre-blur filter.
    
    Args:
        normals_before: Normal map array of shape (H, W, 3), unit vectors
        normals_after: Normal map array of shape (H, W, 3), unit vectors
        pre_blur_sigma: Optional Gaussian blur sigma before computing angles
    
    Returns:
        Angular deviation map of shape (H, W), values in [0, 180] degrees
    """
    if normals_before.shape != normals_after.shape:
        raise ValueError("Normal maps must have identical shapes")
    
    # Apply optional pre-blur
    if pre_blur_sigma > 0.0:
        normals_before = np.zeros_like(normals_before)
        normals_after = np.zeros_like(normals_after)
        for c in range(3):
            normals_before[..., c] = ndimage.gaussian_filter(
                normals_before[..., c],
                sigma=pre_blur_sigma,
                mode='reflect'
            )
            normals_after[..., c] = ndimage.gaussian_filter(
                normals_after[..., c],
                sigma=pre_blur_sigma,
                mode='reflect'
            )
        normals_before = normalize_normals(normals_before)
        normals_after = normalize_normals(normals_after)
    
    # Compute dot products
    dot_products = np.sum(normals_before * normals_after, axis=-1)
    
    # Clamp to [-1, 1] to avoid arccos numerical errors
    dot_products = np.clip(dot_products, -1.0, 1.0)
    
    # Compute angle in degrees
    theta = np.degrees(np.arccos(dot_products))
    
    return np.asarray(theta, dtype=np.float32)


def aggregate_normal_maps(
    normal_maps: list[np.ndarray],
    compute_then_average: bool = True,
) -> dict[str, np.ndarray]:
    """Aggregate multiple normal maps into mean and variance statistics.
    
    For compute-then-average metrics (high-frequency), computes the metric
    on each individual normal map first, then averages. For vector-average
    metrics, averages the normal vectors first, then re-normalizes.
    
    Args:
        normal_maps: List of normal map arrays of shape (H, W, 3)
        compute_then_average: If True, compute metrics per-map before averaging
    
    Returns:
        Dictionary with aggregated metrics:
        - 'normals_mean': Mean normal field (H, W, 3)
        - 'roughness_mean': Mean roughness (H, W)
        - 'roughness_std': Std dev of roughness (H, W)
        - 'tilt_mean': Mean tilt angle (H, W)
        - 'tilt_std': Std dev of tilt angle (H, W)
        - 'curvature_mean': Mean absolute curvature (H, W)
        - 'curvature_std': Std dev of curvature (H, W)
    """
    if not normal_maps:
        raise ValueError("At least one normal map required")
    
    num_maps = len(normal_maps)
    
    # For high-frequency metrics: compute per-map, then average
    roughness_maps = [compute_roughness(nm) for nm in normal_maps]
    curvature_maps = [compute_mean_curvature(nm) for nm in normal_maps]
    
    # For low-frequency metrics: average normals first, then compute
    normals_sum = np.sum(normal_maps, axis=0)
    normals_mean = normalize_normals(normals_sum / num_maps)
    
    result = {
        'normals_mean': normals_mean.astype(np.float32),
        'roughness_mean': np.mean(roughness_maps, axis=0).astype(np.float32),
        'roughness_std': np.std(roughness_maps, axis=0).astype(np.float32),
        'tilt_mean': compute_macro_tilt(normals_mean).astype(np.float32),
        'curvature_mean': np.mean(curvature_maps, axis=0).astype(np.float32),
        'curvature_std': np.std(curvature_maps, axis=0).astype(np.float32),
    }
    
    # Compute tilt std dev per-map
    tilt_maps = [compute_macro_tilt(nm) for nm in normal_maps]
    result['tilt_std'] = np.std(tilt_maps, axis=0).astype(np.float32)
    
    return result


def aggregate_normals_with_masks(
    normal_maps: list[np.ndarray],
    paper_masks: list[np.ndarray] | None = None,
    ink_masks: list[np.ndarray] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute aggregated metrics with mask-aware statistics.
    
    Performs mask-aware aggregation for roughness, tilt, and curvature
    over different regions: whole image, paper only, and ink only.
    
    Args:
        normal_maps: List of normal maps (H, W, 3)
        paper_masks: Optional list of paper masks (H, W, 3) or (H, W)
        ink_masks: Optional list of ink masks (H, W, 3) or (H, W)
    
    Returns:
        Dictionary of region-specific statistics, each with keys:
        - 'roughness_mean', 'roughness_median', 'roughness_std',
          'roughness_p05', 'roughness_p95'
        - 'tilt_mean', 'tilt_median', 'tilt_std', 'tilt_p05', 'tilt_p95'
        - 'curvature_mean', 'curvature_median', 'curvature_std',
          'curvature_p05', 'curvature_p95'
    """
    if not normal_maps:
        raise ValueError("At least one normal map required")
    
    # Convert masks to 2D boolean if needed
    def _to_bool_mask(mask):
        if mask is None:
            return None
        m = np.asarray(mask, dtype=bool)
        if m.ndim == 3:
            m = m[..., 0]
        return m
    
    # Initialize mask lists with full-image masks
    if paper_masks is None:
        paper_masks = [np.ones(nm.shape[:2], dtype=bool) for nm in normal_maps]
    else:
        paper_masks = [_to_bool_mask(m) for m in paper_masks]
    
    if ink_masks is None:
        ink_masks = [np.ones(nm.shape[:2], dtype=bool) for nm in normal_maps]
    else:
        ink_masks = [_to_bool_mask(m) for m in ink_masks]
    
    # Compute per-image metrics
    roughness_maps = [compute_roughness(nm) for nm in normal_maps]
    tilt_maps = [compute_macro_tilt(nm) for nm in normal_maps]
    curvature_maps = [compute_mean_curvature(nm) for nm in normal_maps]
    
    # Aggregate per region
    regions = {
        'whole': np.ones(normal_maps[0].shape[:2], dtype=bool),
        'paper': np.logical_and.reduce(paper_masks) if paper_masks else None,
        'ink': np.logical_and.reduce(ink_masks) if ink_masks else None,
    }
    
    result = {}
    for region_name, region_mask in regions.items():
        if region_mask is None:
            continue
        
        result[region_name] = compute_summary_statistics(
            roughness_maps, tilt_maps, curvature_maps, region_mask
        )
    
    return result


def compute_summary_statistics(
    roughness_maps: list[np.ndarray],
    tilt_maps: list[np.ndarray],
    curvature_maps: list[np.ndarray],
    mask: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Compute aggregated summary statistics for metric maps.
    
    Computes mean, median, std dev, 5th and 95th percentiles for each metric,
    aggregated across all supplied maps and optionally masked by a region.
    
    Args:
        roughness_maps: List of roughness maps (H, W)
        tilt_maps: List of tilt maps (H, W)
        curvature_maps: List of curvature magnitude maps (H, W)
        mask: Optional boolean mask (H, W) to restrict statistics to a region
    
    Returns:
        Dictionary with 'roughness', 'tilt', 'curvature' sub-dicts, each with
        keys: 'mean', 'median', 'std', 'p05', 'p95'
    """
    result = {}
    
    for metric_name, maps in (
        ('roughness', roughness_maps),
        ('tilt', tilt_maps),
        ('curvature', curvature_maps),
    ):
        # Flatten all maps
        flat_values = []
        for m in maps:
            if mask is not None:
                flat_values.append(m[mask].ravel())
            else:
                flat_values.append(m.ravel())
        
        combined = np.concatenate(flat_values)
        
        # Compute statistics
        result[metric_name] = {
            'mean': float(np.mean(combined)),
            'median': float(np.median(combined)),
            'std': float(np.std(combined)),
            'p05': float(np.percentile(combined, 5)),
            'p95': float(np.percentile(combined, 95)),
        }
    
    return result
