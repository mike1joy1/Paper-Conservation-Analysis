# TO DO - Normal Maps Mode Implementation

## Phase 1: Core Features (COMPLETED ✓)
- [x] Create normal_analysis.py computation module with:
  - [x] Normal map loading (8/16-bit RGB to unit vectors)
  - [x] Compute-then-average roughness ($\Delta V$) using spherical variance
  - [x] Vector-average-then-compute for macro-tilt ($\Delta \alpha$) and angular deviation ($\theta$)
  - [x] Mean curvature ($\Delta |H|$) calculation
  - [x] Mask-aware statistics aggregation
  - [x] 24 pytest tests for all core functions and integration workflows
- [x] Wire mode state ("Color Images" vs "Normal Maps") across Tab 1
- [x] Add mode radio button to Tab 1 (Load images)
- [x] Add AnalysisMode enum and state management to image_state.py
- [x] Add Invert Y checkbox support to image_data_colour class
- [x] Update analysis_options to store normal map metric parameters

## Phase 2: UI Tab Completion (COMPLETED ✓)
- [x] Tab 2 (Mask generation): Disable generate masks, only allow mask import in Normal Maps mode
  - [x] "Use mask" checkbox disabled in Normal Maps mode
  - [x] All mask generation controls disabled
  - [x] Informative message displayed
  - [x] Mask import enabled
- [x] Tab 4 (Analysis options): Replace color space selector with normal map metrics selection
  - [x] Roughness with window size spinner (3-51, odd only)
  - [x] Macro-tilt with sigma parameter (0-100 px)
  - [x] Curvature checkbox
  - [x] Angular deviation with blur sigma (0-50 px)
  - [x] All controls sync to analysis_options via .sync_from_ui()
- [x] Tab 5 (Heatmaps): Display normal map metrics with diverging/sequential colormaps
  - [x] Support for $\Delta V$, $\Delta \alpha$, $\Delta |H|$, $\theta$ metric selectors
  - [x] Diverging colormaps (RdBu_r, coolwarm) for signed metrics
  - [x] Sequential colormaps (viridis) for $\theta$
  - [x] Physical interpretation labels
- [x] Image Cards (Tab 1): Add Invert Y checkbox
  - [x] Add Invert Y checkbox to image card UI when Normal Maps mode is active
  - [x] Wire checkbox to image_data_colour.invert_y attribute (per image)
  - [x] Hidden in Color Images mode

## Phase 3: Workflow Integration (NEXT)
- [ ] Wire Tab 4 metric selections to normal_analysis.py functions
- [ ] Add normal map metric computation to analysis thread
- [ ] Generate and display normal map heatmaps in Tab 5
- [ ] Update summary statistics for normal map metrics
- [ ] Test full workflow COLOR_IMAGES → NORMAL_MAPS → analysis

## Phase 4: Testing & Validation (NEXT)
- [ ] Integration tests for before/after normal map workflows
- [ ] Manual UI testing of mode switching and tab transitions
- [ ] Verify colormap display and export functionality
- [ ] Test Y-inversion on sample normal maps

## Phase 5: Advanced Features (Future)
- [ ] High-resolution detail pass for per-pixel roughness maps
- [ ] Automated normal map validation and quality checks (n_z > threshold)
- [ ] Relief compression/expansion analysis over regions
- [ ] Integration with paper thickness estimation from stereo-photogrammetry
- [ ] Export metrics in scientific formats (NetCDF for topographic data)
- [ ] Per-region quantitative metrics (whole image, paper mask, ink mask, ink edge)

## Implementation Notes

### Completed Core Math
- **Normal Map Loading**: Unpacks RGB [0, 1] to unit vectors, optionally flips Y for DirectX
- **Roughness ($\Delta V$)**: Spherical variance $V = 1 - \|\bar{n}\|$ over local window
  - Compute-then-average preserves fiber texture that would be lost by averaging normals first
- **Macro-Tilt ($\Delta \alpha$)**: Angle from vertical, computed on smoothed normal field
  - Vector-average-then-compute (low-frequency metric)
- **Mean Curvature ($\Delta |H|$)**: Computed from surface slopes $p = -n_x/n_z$, $q = -n_y/n_z$
  - $H = -0.5(\partial p/\partial y + \partial q/\partial x)$
  - Compute-then-average to preserve high-frequency detail
- **Angular Deviation ($\theta$)**: Per-pixel angle between normal pairs
  - $\theta = \arccos(\bar{n}_{before} \cdot \bar{n}_{after})$ (degrees)

### Critical Design Decisions
1. **Compute-Then-Average for High-Frequency Metrics**: Roughness and curvature computed per-scan
   first, then averaged across scans. This prevents sub-pixel scan jitter from artificially smoothing
   the measurement, which would hide real paper-fiber texture changes.
2. **Vector-Average-Then-Compute for Low-Frequency Metrics**: Macro-tilt and angular deviation
   computed on averaged normal fields, since local mean orientation matters more than per-scan variance.
3. **Diverging Colormaps for Signed Metrics**: Use RdBu_r or coolwarm centered at 0 for $\Delta V$,
   $\Delta \alpha$, $\Delta |H|$ to clearly show increase/decrease with physical labels.
4. **Sequential Colormaps for Unsigned Metrics**: Use viridis or inferno for $\theta$ since angles
   are always positive [0°, 180°].

### UI Architecture
- **Tab 1 (Load images)**: Mode radio button at top of left panel, Invert Y per image card
- **Tab 2 (Mask)**: Mask generation disabled in Normal Maps mode
- **Tab 4 (Analysis)**: Metric selector replaces color space selector in Normal Maps mode
- **Tab 5 (Heatmaps)**: Metric + region combo selector for Normal Maps mode

