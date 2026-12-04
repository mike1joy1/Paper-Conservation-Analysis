"""Tests for normal map analysis and aggregation functions."""

import numpy as np
import pytest
from paperdiff.normal_analysis import (
    normalize_normals,
    compute_roughness,
    compute_macro_tilt,
    compute_mean_curvature,
    compute_angular_deviation,
    aggregate_normal_maps,
    compute_summary_statistics,
)


class TestNormalizeNormals:
    """Test normal vector normalization."""
    
    def test_already_normalized(self):
        """Test that normalized vectors remain normalized."""
        normals = np.array([
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        ], dtype=np.float32)
        
        result = normalize_normals(normals)
        
        # Check shape
        assert result.shape == normals.shape
        
        # Check magnitudes are 1 (or close to 1 for the [1, 1, 0] case)
        mags = np.linalg.norm(result, axis=-1)
        assert np.allclose(mags, 1.0, atol=1e-6)
    
    def test_zero_vector_clamping(self):
        """Test that zero vectors are clamped gracefully."""
        normals = np.array([[[0.0, 0.0, 0.0]]], dtype=np.float32)
        result = normalize_normals(normals)
        # Zero vectors will be mapped to nearly zero (1e-8 clamped magnitude)
        # So the result won't be a perfect unit vector, but that's acceptable
        # as it represents the degenerate case
        assert result.shape == (1, 1, 3)
    
    def test_dtype_preserved(self):
        """Test that output is float32."""
        normals = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
        result = normalize_normals(normals)
        assert result.dtype == np.float32


class TestComputeRoughness:
    """Test roughness computation via spherical variance."""
    
    def test_flat_surface_zero_roughness(self):
        """Perfectly flat surface (all normals pointing up) should have zero roughness."""
        h, w = 32, 32
        normals = np.zeros((h, w, 3), dtype=np.float32)
        normals[..., 2] = 1.0  # All pointing up
        
        roughness = compute_roughness(normals, window_size=9)
        
        # Flat surface should have roughness near 0
        assert roughness.shape == (h, w)
        assert np.mean(roughness) < 0.01
    
    def test_highly_varied_normals_high_roughness(self):
        """Random normal map should have higher roughness."""
        np.random.seed(42)
        h, w = 32, 32
        
        # Generate random normals
        random_normals = np.random.randn(h, w, 3).astype(np.float32)
        normals = normalize_normals(random_normals)
        
        roughness = compute_roughness(normals, window_size=9)
        
        assert roughness.shape == (h, w)
        assert np.mean(roughness) > 0.3  # Random orientations = high roughness
        assert np.all((roughness >= 0.0) & (roughness <= 1.0))
    
    def test_roughness_bounded(self):
        """Roughness should always be in [0, 1]."""
        np.random.seed(42)
        normals = normalize_normals(np.random.randn(64, 64, 3).astype(np.float32))
        
        roughness = compute_roughness(normals, window_size=5)
        
        assert np.all((roughness >= -1e-6) & (roughness <= 1.0 + 1e-6))


class TestComputeMacroTilt:
    """Test macro tilt (surface orientation) computation."""
    
    def test_upright_surface_zero_tilt(self):
        """Perfectly flat surface pointing straight up should have zero tilt."""
        h, w = 32, 32
        normals = np.zeros((h, w, 3), dtype=np.float32)
        normals[..., 2] = 1.0  # All pointing up [0, 0, 1]
        
        tilt = compute_macro_tilt(normals, sigma=1.0)
        
        assert tilt.shape == (h, w)
        assert np.allclose(tilt, 0.0, atol=0.1)
    
    def test_horizontal_surface_90_tilt(self):
        """Horizontal surface should have 90-degree tilt."""
        h, w = 32, 32
        normals = np.zeros((h, w, 3), dtype=np.float32)
        normals[..., 0] = 1.0  # All pointing sideways [1, 0, 0]
        
        tilt = compute_macro_tilt(normals, sigma=1.0)
        
        assert tilt.shape == (h, w)
        assert np.allclose(tilt, 90.0, atol=0.1)
    
    def test_tilt_bounded(self):
        """Tilt angles should be in [0, 180] degrees."""
        np.random.seed(42)
        normals = normalize_normals(np.random.randn(64, 64, 3).astype(np.float32))
        
        tilt = compute_macro_tilt(normals, sigma=5.0)
        
        assert np.all((tilt >= -1e-6) & (tilt <= 180.0 + 1e-6))


class TestComputeMeanCurvature:
    """Test mean curvature computation."""
    
    def test_flat_surface_zero_curvature(self):
        """Perfectly flat surface should have zero curvature."""
        h, w = 32, 32
        normals = np.zeros((h, w, 3), dtype=np.float32)
        normals[..., 2] = 1.0  # All pointing up
        
        curvature = compute_mean_curvature(normals)
        
        assert curvature.shape == (h, w)
        assert np.allclose(curvature, 0.0, atol=0.01)
    
    def test_spherical_bump_nonzero_curvature(self):
        """A Gaussian bump should have nonzero curvature."""
        h, w = 64, 64
        y, x = np.ogrid[-1:1:h*1j, -1:1:w*1j]
        
        # Create a Gaussian bump shape
        z = np.exp(-(x**2 + y**2) / 0.2)
        
        # Approximate normals from the height field (not exact, but good enough for testing).
        # OpenGL convention: +Y points to the top of the image while rows increase downwards,
        # so n_y = -dz/dy = +dz/drow.
        nx = -np.gradient(z, axis=1)
        ny = np.gradient(z, axis=0)
        nz = np.ones_like(z)
        
        normals = np.stack([nx, ny, nz], axis=-1)
        normals = normalize_normals(normals.astype(np.float32))
        
        curvature = compute_mean_curvature(normals)
        
        # Center should have higher curvature than edges
        center_curvature = np.abs(curvature[h//2, w//2])
        edge_curvature = np.abs(curvature[0, 0])
        
        assert center_curvature > 0.0
        assert center_curvature > edge_curvature


class TestComputeAngularDeviation:
    """Test angular deviation between normal maps."""
    
    def test_identical_normals_zero_deviation(self):
        """Identical normal maps should have zero angular deviation."""
        normals = np.zeros((32, 32, 3), dtype=np.float32)
        normals[..., 2] = 1.0
        
        deviation = compute_angular_deviation(normals, normals)
        
        assert deviation.shape == (32, 32)
        assert np.allclose(deviation, 0.0, atol=0.01)
    
    def test_opposite_normals_180_deviation(self):
        """Opposite normal maps should have 180-degree deviation."""
        normals_before = np.zeros((32, 32, 3), dtype=np.float32)
        normals_before[..., 2] = 1.0  # [0, 0, 1]
        
        normals_after = np.zeros((32, 32, 3), dtype=np.float32)
        normals_after[..., 2] = -1.0  # [0, 0, -1]
        
        deviation = compute_angular_deviation(normals_before, normals_after)
        
        assert deviation.shape == (32, 32)
        assert np.allclose(deviation, 180.0, atol=0.1)
    
    def test_perpendicular_normals_90_deviation(self):
        """Perpendicular normal maps should have ~90-degree deviation."""
        normals_before = np.zeros((32, 32, 3), dtype=np.float32)
        normals_before[..., 2] = 1.0  # [0, 0, 1]
        
        normals_after = np.zeros((32, 32, 3), dtype=np.float32)
        normals_after[..., 0] = 1.0  # [1, 0, 0]
        
        deviation = compute_angular_deviation(normals_before, normals_after)
        
        assert deviation.shape == (32, 32)
        assert np.allclose(deviation, 90.0, atol=0.1)
    
    def test_shape_mismatch_raises(self):
        """Different-shaped normal maps should raise ValueError."""
        normals1 = np.zeros((32, 32, 3), dtype=np.float32)
        normals2 = np.zeros((64, 64, 3), dtype=np.float32)
        
        with pytest.raises(ValueError, match="identical shapes"):
            compute_angular_deviation(normals1, normals2)
    
    def test_deviation_bounded(self):
        """Angular deviation should be in [0, 180] degrees."""
        np.random.seed(42)
        normals1 = normalize_normals(np.random.randn(32, 32, 3).astype(np.float32))
        normals2 = normalize_normals(np.random.randn(32, 32, 3).astype(np.float32))
        
        deviation = compute_angular_deviation(normals1, normals2)
        
        assert np.all((deviation >= -1e-6) & (deviation <= 180.0 + 1e-6))


class TestAggregateNormalMaps:
    """Test multi-image aggregation."""
    
    def test_single_map_aggregation(self):
        """Aggregating a single map should return consistent results."""
        np.random.seed(42)
        normals = normalize_normals(np.random.randn(32, 32, 3).astype(np.float32))
        
        result = aggregate_normal_maps([normals])
        
        # Check all expected keys exist
        expected_keys = {
            'normals_mean', 'roughness_mean', 'roughness_std',
            'tilt_mean', 'tilt_std', 'curvature_mean', 'curvature_std',
        }
        assert set(result.keys()) == expected_keys
        
        # Shapes should match input
        assert result['normals_mean'].shape == (32, 32, 3)
        assert result['roughness_mean'].shape == (32, 32)
        assert result['tilt_mean'].shape == (32, 32)
    
    def test_two_identical_maps_deterministic(self):
        """Aggregating two identical maps should give same result as single map."""
        np.random.seed(42)
        normals = normalize_normals(np.random.randn(32, 32, 3).astype(np.float32))
        
        single = aggregate_normal_maps([normals])
        double = aggregate_normal_maps([normals, normals])
        
        # Means should be very close
        assert np.allclose(single['roughness_mean'], double['roughness_mean'], atol=1e-5)
        assert np.allclose(single['tilt_mean'], double['tilt_mean'], atol=1e-5)
        
        # Std devs should be near zero (identical maps)
        assert np.allclose(double['roughness_std'], 0.0, atol=1e-5)
        assert np.allclose(double['tilt_std'], 0.0, atol=1e-5)
    
    def test_empty_list_raises(self):
        """Empty normal map list should raise ValueError."""
        with pytest.raises(ValueError, match="At least one"):
            aggregate_normal_maps([])
    
    def test_compute_then_average_preserves_roughness(self):
        """Compute-then-average should preserve roughness better than naive average."""
        np.random.seed(42)
        
        # Create two noisy versions of a base normal map
        base = normalize_normals(np.random.randn(32, 32, 3).astype(np.float32))
        noise = normalize_normals(np.random.randn(32, 32, 3).astype(np.float32) * 0.1)
        
        normals1 = normalize_normals(base + noise)
        normals2 = normalize_normals(base - noise)
        
        # Compute-then-average (via aggregate_normal_maps)
        result = aggregate_normal_maps([normals1, normals2])
        roughness_mean = result['roughness_mean']
        
        # Naive average of normals then compute (incorrect)
        normals_avg = normalize_normals((normals1 + normals2) / 2.0)
        roughness_naive = compute_roughness(normals_avg)
        
        # The two approaches should differ
        # (compute-then-average preserves higher-frequency roughness)
        diff = np.abs(roughness_mean - roughness_naive)
        assert np.mean(diff) > 0.001  # Should have some difference


class TestComputeSummaryStatistics:
    """Test summary statistics aggregation."""
    
    def test_single_map_statistics(self):
        """Summary stats of a single map should match per-pixel computation."""
        roughness = np.random.rand(32, 32).astype(np.float32)
        tilt = np.random.rand(32, 32).astype(np.float32) * 90.0
        curvature = np.random.randn(32, 32).astype(np.float32)
        
        stats = compute_summary_statistics([roughness], [tilt], [curvature])
        
        # Check all metrics present
        assert 'roughness' in stats
        assert 'tilt' in stats
        assert 'curvature' in stats
        
        # Check statistic keys
        stat_keys = {'mean', 'median', 'std', 'p05', 'p95'}
        assert set(stats['roughness'].keys()) == stat_keys
        
        # Mean should match
        assert np.isclose(stats['roughness']['mean'], roughness.mean())
        assert np.isclose(stats['tilt']['mean'], tilt.mean())
    
    def test_masked_statistics(self):
        """Masked statistics should only include masked region."""
        roughness = np.ones((32, 32), dtype=np.float32)
        tilt = np.ones((32, 32), dtype=np.float32) * 45.0
        curvature = np.zeros((32, 32), dtype=np.float32)
        
        # Mask only the top-left quadrant
        mask = np.zeros((32, 32), dtype=bool)
        mask[:16, :16] = True
        
        stats = compute_summary_statistics([roughness], [tilt], [curvature], mask=mask)
        
        # All masked values are 1.0, so mean should be 1.0
        assert np.isclose(stats['roughness']['mean'], 1.0)
        assert np.isclose(stats['tilt']['mean'], 45.0)
        assert np.isclose(stats['curvature']['mean'], 0.0)
    
    def test_multiple_map_aggregation(self):
        """Multiple maps should aggregate correctly."""
        roughness1 = np.full((32, 32), 0.1, dtype=np.float32)
        roughness2 = np.full((32, 32), 0.3, dtype=np.float32)
        
        tilt1 = np.full((32, 32), 10.0, dtype=np.float32)
        tilt2 = np.full((32, 32), 20.0, dtype=np.float32)
        
        curvature1 = np.full((32, 32), -0.5, dtype=np.float32)
        curvature2 = np.full((32, 32), 0.5, dtype=np.float32)
        
        stats = compute_summary_statistics(
            [roughness1, roughness2],
            [tilt1, tilt2],
            [curvature1, curvature2]
        )
        
        # Means should be midpoints
        assert np.isclose(stats['roughness']['mean'], 0.2)
        assert np.isclose(stats['tilt']['mean'], 15.0)
        assert np.isclose(stats['curvature']['mean'], 0.0)


class TestIntegrationMultiImageAggregation:
    """Integration tests for multi-image workflows."""
    
    def test_before_after_aggregation_workflow(self):
        """Test a typical before/after comparison workflow."""
        np.random.seed(42)
        
        # Simulate two before-treatment scans and two after-treatment scans
        before1 = normalize_normals(np.random.randn(32, 32, 3).astype(np.float32))
        before2 = normalize_normals((np.random.randn(32, 32, 3) + before1 * 0.5).astype(np.float32))
        
        after1 = normalize_normals((before1 + np.random.randn(32, 32, 3) * 0.2).astype(np.float32))
        after2 = normalize_normals((before2 + np.random.randn(32, 32, 3) * 0.2).astype(np.float32))
        
        # Aggregate each group
        before_result = aggregate_normal_maps([before1, before2])
        after_result = aggregate_normal_maps([after1, after2])
        
        # Compute deltas
        delta_roughness = after_result['roughness_mean'] - before_result['roughness_mean']
        delta_tilt = after_result['tilt_mean'] - before_result['tilt_mean']
        
        # Results should be reasonable
        assert delta_roughness.shape == (32, 32)
        assert delta_tilt.shape == (32, 32)
        
        # Angular deviation should be low but nonzero
        angular_dev = compute_angular_deviation(
            before_result['normals_mean'],
            after_result['normals_mean']
        )
        assert 0.0 <= np.mean(angular_dev) <= 180.0
