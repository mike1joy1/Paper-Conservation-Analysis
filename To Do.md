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
  - [x] ~~"Use mask" checkbox disabled in Normal Maps mode~~ Changed in Phase 3: "Use mask" stays enabled,
        because import/export are only enabled while it is ticked (disabled + unticked made import impossible)
  - [x] All mask generation controls disabled (now enforced in `_set_mask_controls_enabled` / `_set_mask_mode`,
        which previously re-enabled them)
  - [x] Informative message displayed (and restored to the threshold label when switching back)
  - [x] Mask import enabled
- [x] Tab 4 (Analysis options): Replace color space selector with normal map metrics selection
  - [x] Roughness with window size spinner (3-51, odd only)
  - [x] Macro-tilt with sigma parameter (0-100 px)
  - [x] Curvature checkbox
  - [x] Angular deviation with blur sigma (0-50 px)
  - [x] All controls sync to analysis_options via .sync_from_ui()
- [x] Tab 5 (Heatmaps): Display normal map metrics with diverging/sequential colormaps
  - [x] Support for $\Delta V$, $\Delta \alpha$, $\Delta |H|$, $\theta$ metric selectors
        (Phase 3: the separate combo box was removed; the existing heatmap button row now shows a
        "Surface:" group, so there is one selector rather than two unsynchronised ones)
  - [x] Diverging colormaps (RdBu_r, coolwarm) for signed metrics
  - [x] Sequential colormaps (viridis) for $\theta$
  - [x] Physical interpretation labels (shown in each heatmap button's tooltip)
- [x] Image Cards (Tab 1): Add Invert Y checkbox
  - [x] Add Invert Y checkbox to image card UI when Normal Maps mode is active
        (Phase 3 fix: cards uploaded *after* switching mode now get it too)
  - [x] Wire checkbox to image_data_colour.invert_y attribute (per image)
        (Phase 3 fix: the setting is kept on the card and applied at load, so ticking it before
        loading is no longer lost; changing it after analysis marks the analysis out of date)
  - [x] Hidden in Color Images mode

## Phase 3: Workflow Integration (COMPLETED ✓)
- [x] Wire Tab 4 metric selections to normal_analysis.py functions
  - [x] New `normal_workflow.py` module (`analyse_normal_maps`) mirrors `workflow.image_analysis`
  - [x] Metric checkboxes, roughness window, macro-tilt sigma and θ pre-blur sigma all reach the maths
  - [x] Normal map metrics moved into their own "Normal map metrics" settings group (they drive both the
        mean report and the heatmaps, so they must not be greyed out when Mean comparison is off)
  - [x] Colour-only settings and colour heatmap checkboxes hidden in Normal Maps mode; note shown instead
  - [x] Roughness window kept odd (typed even values move up by one)
  - [x] `analysis_options.to_dict()` is mode-aware: report/CSV options and the "out of date" check
        include the normal map settings (and the analysis mode)
  - [x] Analyse warns if no normal map metric is selected
- [x] Add normal map metric computation to analysis thread
  - [x] `AnalysisThread` branches on `analysis_mode`; progress task count is exact (`normal_task_count`)
  - [x] Scans processed one at a time (per-region stats + running sums) to limit memory
  - [x] Masks: per-image or combined masks, as in colour mode; heatmaps use the combined masks
  - [x] Invert Y applied per image when normals are unpacked (`normals_from_rgb`)
- [x] Generate and display normal map heatmaps in Tab 5
  - [x] $\Delta V$ and $\Delta |H|$: compute-then-average per group, then after − before
  - [x] $\Delta \alpha$ and $\theta$: vector-average each group's normals, then compute
  - [x] Diverging palettes added ("Blue-Red (diverging)", "Coolwarm (diverging)"); recommended palette
        selected automatically when a surface heatmap is chosen
  - [x] Default scale follows the data (99th percentile of |value|), symmetric about 0 for signed metrics
  - [x] Per-metric decimal places (the viewer previously rounded everything to 2 dp, so a ΔV of 0.002
        showed as 0.00) for scale editors, statistics, cursor readout and points
  - [x] Points show Before / After / Change for ΔV, Δα, Δ|H|; points CSV export works for surface heatmaps
  - [x] Heatmap PNG export works for surface heatmaps
- [x] Update summary statistics for normal map metrics
  - [x] Report: per region (Paper/Ink or Whole image) Before/After/Change mean and SD for V, α, |H|,
        with ± = half the range of replicate scans (same convention as colour mode)
  - [x] Plain-language summary (e.g. "Smoothed", "Flattened", "Relief crushed"), or
        "Within replicate variation" when |change| ≤ uncertainty
  - [x] $\theta$: mean, SD, median and 95th percentile per region; reported as unavailable if the images
        have different resolutions
  - [x] Single-image (no after) report supported
  - [x] CSV export uses surface columns (V, α, |H|, θ with SD and ±) in Normal Maps mode
- [x] Test full workflow COLOR_IMAGES → NORMAL_MAPS → analysis
  - [x] 29 new tests in `tests/test_normal_workflow.py` (maths fixes, workflow, thread, UI wiring, CSV)
  - [x] Scripted offscreen run of the real UI with `N_B.png`/`N_A.jpg`: upload, load, imported masks
        (paper/ink + combined), analysis, heatmaps, points, PNG export, then back to Color Images mode
  - [x] Bugs found in Phase 1 code and fixed:
    - [x] Mean curvature used the mixed derivatives ($\partial p/\partial y + \partial q/\partial x$), which is
          0 for a sphere; now $H = -\tfrac{1}{2}\nabla\cdot(n_x, n_y)$ with the image-row direction handled
    - [x] `compute_angular_deviation` with pre-blur blurred arrays of zeros instead of the inputs
    - [x] `load_image` checked the dtype after casting to float, so 16-bit images were divided by 255
          and clipped (affects colour mode too)
    - [x] `test_spherical_bump_nonzero_curvature` built DirectX-convention normals; corrected to OpenGL

## Phase 4: Testing & Validation (NEXT)
- [x] Integration tests for before/after normal map workflows (done in Phase 3, see above)
- [ ] Human manual UI testing of mode switching, tab transitions and layout (only scripted offscreen runs so far) *Agentic AI should not proceed until this has been manually marked as completed*
- [ ] Human manual heatmap verification *Agentic AI should not proceed until this has been manually marked as completed*
- [ ] Verify colormap display and export functionality
  - [ ] Heatmap PNG export uses the *current* palette for every metric; decide whether surface metrics
        should each export with their recommended palette
- [ ] Test Y-inversion on sample normal maps (unit-tested synthetically; check with a real DirectX map)
- [ ] Check the decimal places / units read well on real scans (V 5 dp, |H| 4 dp in 1/px, α and θ 2 dp)
- [ ] Consider an uncertainty for $\theta$ (e.g. pairwise before/after angles, or before-vs-before baseline)
- [ ] Pre-existing: 47 tests in `test_load_ui.py`/`test_heatmaps.py` fail because they use removed UI
      attributes (`image_key_labels`, `image_mode_buttons`, `results_tab`, ...); update or retire them
- [ ] Pre-existing: adding very large images (e.g. the 8352×5662 `B1.png`) takes ~100 s to create previews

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
- **Mean Curvature ($\Delta |H|$)**: For $z(x, y)$ with slopes $p = \partial z/\partial x = -n_x/n_z$,
  $q = \partial z/\partial y = -n_y/n_z$, the exact mean curvature is
  $H = \tfrac{1}{2}\nabla\cdot\big(\nabla z/\sqrt{1+|\nabla z|^2}\big) = -\tfrac{1}{2}(\partial n_x/\partial x + \partial n_y/\partial y)$
  (units 1/pixel; a sphere of radius $R$ px gives $|H| = 1/R$)
  - Normals are in OpenGL convention (+Y up) but array rows run down, so $\partial/\partial y = -\partial/\partial\text{row}$
  - $|H|$ is computed per scan, then averaged (compute-then-average to preserve high-frequency detail)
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
- **Tab 2 (Mask)**: Mask generation disabled in Normal Maps mode; Use mask, import, export and remove stay available
- **Tab 4 (Analysis)**: "Normal map metrics" group replaces the colour space/scale settings in Normal Maps mode
- **Tab 5 (Heatmaps)**: Surface heatmaps in the shared heatmap button row; region radios as in colour mode

### Code Map (Phase 3)
- `src/paperdiff/normal_analysis.py`: per-pixel maths (`normals_from_rgb`, roughness, tilt, curvature, θ)
- `src/paperdiff/normal_workflow.py`: report, CSV rows and heatmaps (`analyse_normal_maps`, `normal_task_count`)
- `src/paperdiff/heatmaps.py`: `NORMAL_MAP_HEATMAP_METRICS` (labels, palettes, decimals, bounds, wording)
- `main.py`: `AnalysisThread._run_normal_maps`, Tab 4 mode UI, heatmap viewer decimals/palette/defaults

