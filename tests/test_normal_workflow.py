"""Phase 3 tests: Normal Maps mode wired from the Analysis tab through to the report and heatmaps."""

import csv
import time

import numpy as np
import pytest
from PIL import Image
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

import main
from paperdiff.heatmaps import NORMAL_MAP_HEATMAP_METRICS, heatmap_decimals
from paperdiff.image_state import AnalysisMode, analysis_options, image_data_colour
from paperdiff.loading import load_image
from paperdiff.normal_analysis import (
    compute_angular_deviation,
    compute_mean_curvature,
    load_normal_map,
    normals_from_rgb,
)
from paperdiff.normal_workflow import (
    NORMAL_REPORT_HEADING,
    NORMAL_TABLE_COLUMNS,
    analyse_normal_maps,
    describe_normal_change,
    enabled_normal_metrics,
    normal_task_count,
)

LABELS = {key: meta["label"] for key, meta in NORMAL_MAP_HEATMAP_METRICS.items()}


def tilted_rgb(angle_deg, shape=(24, 32), axis="y"):
    """RGB encoding of a plane tilted by angle_deg (towards +Y, or +X)."""
    t = np.radians(angle_deg)
    n = (0.0, np.sin(t), np.cos(t)) if axis == "y" else (np.sin(t), 0.0, np.cos(t))
    return np.broadcast_to((np.asarray(n) + 1.0) / 2.0, (*shape, 3)).astype(np.float32).copy()


def normal_image(key, rgb, invert_y=False):
    image = image_data_colour(key)
    image.pixels["rgb"] = np.asarray(rgb, dtype=np.float32)
    image.pixels["lab"] = np.zeros_like(image.pixels["rgb"])
    image.invert_y = invert_y
    image._reset_masks_to_full()
    return image


def normal_options(**values):
    op = analysis_options()
    op.analysis_mode = AnalysisMode.NORMAL_MAPS
    op.use_masks = False
    op.macro_tilt_sigma = 2.0
    for name, value in values.items():
        setattr(op, name, value)
    return op


def parse(text):
    """Return (value, uncertainty or None) from a formatted report value."""
    value, _, rest = text.strip().partition("(±")
    return float(value), (float(rest.rstrip(")")) if rest else None)


# --- Corrections to the Phase 1 maths ---------------------------------------------------------

def test_mean_curvature_of_a_sphere_cap_is_one_over_radius():
    radius, size = 200.0, 101
    centre = size // 2
    rows, cols = np.mgrid[0:size, 0:size].astype(float)
    x, y = cols - centre, -(rows - centre)  # OpenGL: +Y points to the top of the image
    z = np.sqrt(radius**2 - x**2 - y**2)
    normals = (np.stack([x, y, z], axis=-1) / radius).astype(np.float32)
    curvature = compute_mean_curvature(normals)
    assert np.abs(curvature[centre, centre]) == pytest.approx(1 / radius, rel=1e-3)
    assert np.abs(curvature[centre - 20, centre + 10]) == pytest.approx(1 / radius, rel=1e-2)


def test_mean_curvature_is_consistent_for_directx_maps_after_invert_y():
    radius, size = 150.0, 61
    centre = size // 2
    rows, cols = np.mgrid[0:size, 0:size].astype(float)
    x, y = cols - centre, -(rows - centre)
    z = np.sqrt(radius**2 - x**2 - y**2)
    opengl = (np.stack([x, y, z], axis=-1) / radius + 1) / 2
    directx = opengl.copy()
    directx[..., 1] = 1 - directx[..., 1]
    h_gl = compute_mean_curvature(normals_from_rgb(opengl))
    h_dx = compute_mean_curvature(normals_from_rgb(directx, invert_y=True))
    assert np.allclose(h_gl, h_dx, atol=1e-6)
    # Without Invert Y the Y term has the wrong sign and the dome's curvature cancels out.
    assert abs(compute_mean_curvature(normals_from_rgb(directx))[centre, centre]) < 1e-4


def test_angular_deviation_pre_blur_uses_the_input_normals():
    before = normals_from_rgb(tilted_rgb(0))
    after = normals_from_rgb(tilted_rgb(20))
    blurred = compute_angular_deviation(before, after, pre_blur_sigma=2.0)
    assert np.allclose(blurred, 20.0, atol=1e-3)
    assert np.allclose(compute_angular_deviation(before, before, pre_blur_sigma=2.0), 0.0, atol=1e-3)


def test_load_image_scales_16_bit_images_by_their_full_range(tmp_path):
    path = tmp_path / "sixteen.tif"
    values = np.array([[[0, 32768, 65535]]], dtype=np.uint16)
    import tifffile
    tifffile.imwrite(path, values, photometric="rgb")
    loaded = load_image(path)
    assert loaded[0, 0] == pytest.approx([0.0, 32768 / 65535, 1.0], abs=1e-6)


def test_normals_from_rgb_matches_load_normal_map(tmp_path):
    rgb = (tilted_rgb(15, shape=(4, 5)) * 255).round().astype(np.uint8)
    path = tmp_path / "normal.png"
    Image.fromarray(rgb).save(path)
    for invert in (False, True):
        expected = normals_from_rgb(rgb / 255.0, invert_y=invert)
        assert np.allclose(load_normal_map(str(path), invert_y=invert), expected, atol=1e-6)


# --- Workflow ---------------------------------------------------------------------------------

def test_flattening_is_reported_with_tilt_change_angle_and_summary():
    before = [normal_image("b1", tilted_rgb(20)), normal_image("b2", tilted_rgb(22))]
    after = [normal_image("a1", tilted_rgb(5))]
    op = normal_options(angular_deviation_enabled=True)
    report = analyse_normal_maps(before, after, op)["report"][NORMAL_REPORT_HEADING]
    region = report["Whole image"]
    tilt_name = NORMAL_MAP_HEATMAP_METRICS["macro_tilt"]["name"]
    before_tilt, before_pm = parse(region["Before"]["Mean"][tilt_name])
    assert before_tilt == pytest.approx(21.0, abs=0.01)
    assert before_pm == pytest.approx(1.0, abs=0.01)  # half the range of the two replicates
    change, change_pm = parse(region["Change"]["Mean"][tilt_name])
    assert change == pytest.approx(-16.0, abs=0.01)
    assert change_pm == pytest.approx(1.0, abs=0.01)
    assert region["Change"]["Summary"][tilt_name] == "Flattened"
    theta = region["Change"][NORMAL_MAP_HEATMAP_METRICS["angular_deviation"]["name"]]
    assert parse(theta["Mean"])[0] == pytest.approx(16.0, abs=0.05)  # mean before normals are at 21°
    # Flat planes have no texture or relief.
    roughness = parse(region["Change"]["Mean"][NORMAL_MAP_HEATMAP_METRICS["roughness"]["name"]])[0]
    assert roughness == pytest.approx(0.0, abs=1e-5)


def test_change_within_replicate_variation_is_described_as_such():
    assert describe_normal_change("macro_tilt", 0.5, 1.0) == "Within replicate variation"
    assert describe_normal_change("macro_tilt", 2.0, 1.0) == "More cockled"
    assert describe_normal_change("macro_tilt", -2.0, 1.0) == "Flattened"
    assert describe_normal_change("roughness", -0.01, None) == "Smoothed"
    assert describe_normal_change("mean_curvature", 0.01, None) == "Relief increased"


def test_selected_metrics_and_settings_control_the_calculation():
    rng = np.random.default_rng(1)
    textured = np.clip(0.5 + rng.normal(0, 0.05, (30, 30, 3)), 0, 1)
    textured[..., 2] = 1.0
    before = [normal_image("b", textured)]
    after = [normal_image("a", tilted_rgb(0, shape=(30, 30)))]
    op = normal_options(macro_tilt_enabled=False, curvature_enabled=False, per_pixel_comparison=True)
    output = analyse_normal_maps(before, after, op)
    assert list(output["heatmaps"]) == [LABELS["roughness"]]
    names = output["report"][NORMAL_REPORT_HEADING]["Whole image"]["Before"]["Mean"]
    assert list(names) == [NORMAL_MAP_HEATMAP_METRICS["roughness"]["name"]]
    # A larger window averages more varied normals, so the measured roughness rises.
    small = parse(names[NORMAL_MAP_HEATMAP_METRICS["roughness"]["name"]])[0]
    op.roughness_window_size = 15
    large_names = analyse_normal_maps(before, after, op)["report"][NORMAL_REPORT_HEADING]["Whole image"]["Before"]["Mean"]
    assert parse(large_names[NORMAL_MAP_HEATMAP_METRICS["roughness"]["name"]])[0] > small
    assert "window 15 px" in analyse_normal_maps(before, after, op)["report"][NORMAL_REPORT_HEADING]["(Settings"]


def test_heatmaps_follow_aggregation_rules_and_provide_before_after_channels():
    before = [normal_image("b1", tilted_rgb(10)), normal_image("b2", tilted_rgb(30))]
    after = [normal_image("a1", tilted_rgb(0))]
    op = normal_options(angular_deviation_enabled=True, per_pixel_comparison=True)
    output = analyse_normal_maps(before, after, op)
    assert list(output["heatmaps"]) == list(LABELS.values())
    # Macro-tilt and θ use the vector-averaged before field (unit mean of 10° and 30° normals is at 20°).
    assert np.allclose(output["heatmaps"][LABELS["macro_tilt"]], -20.0, atol=0.01)
    assert np.allclose(output["heatmaps"][LABELS["angular_deviation"]], 20.0, atol=0.01)
    before_tilt, after_tilt = output["channels"][LABELS["macro_tilt"]]
    assert np.allclose(before_tilt, 20.0, atol=0.01) and np.allclose(after_tilt, 0.0, atol=0.01)
    assert LABELS["angular_deviation"] not in output["channels"]
    for label in (LABELS["roughness"], LABELS["mean_curvature"]):
        before_map, after_map = output["channels"][label]
        assert np.allclose(output["heatmaps"][label], after_map - before_map)


def test_invert_y_flips_the_tilt_direction_seen_by_angular_deviation():
    before = [normal_image("b", tilted_rgb(10))]
    after_same = [normal_image("a", tilted_rgb(10))]
    after_flipped = [normal_image("a", tilted_rgb(10), invert_y=True)]
    op = normal_options(angular_deviation_enabled=True, per_pixel_comparison=True)
    theta = LABELS["angular_deviation"]
    assert np.allclose(analyse_normal_maps(before, after_same, op)["heatmaps"][theta], 0.0, atol=1e-3)
    assert np.allclose(analyse_normal_maps(before, after_flipped, op)["heatmaps"][theta], 20.0, atol=0.01)


def test_masks_split_the_report_into_paper_and_ink_regions():
    rgb = tilted_rgb(0)
    rgb[:, 16:] = tilted_rgb(30)[:, 16:]  # the right half (the "ink") is tilted
    before, after = normal_image("b", rgb), normal_image("a", tilted_rgb(0))
    paper = np.zeros(rgb.shape[:2], dtype=bool)
    paper[:, :12] = True
    ink = np.zeros_like(paper)
    ink[:, 20:] = True
    for image in (before, after):
        image.set_mask("paper", paper)
        image.set_mask("ink", ink)
    op = normal_options(use_masks=True, intersection_mask=False, macro_tilt_sigma=0.0)
    report = analyse_normal_maps([before], [after], op)["report"][NORMAL_REPORT_HEADING]
    tilt = NORMAL_MAP_HEATMAP_METRICS["macro_tilt"]["name"]
    assert set(report) >= {"Paper", "Ink"}
    assert parse(report["Paper"]["Change"]["Mean"][tilt])[0] == pytest.approx(0.0, abs=0.01)
    assert parse(report["Ink"]["Change"]["Mean"][tilt])[0] == pytest.approx(-30.0, abs=0.01)


def test_single_image_report_and_angular_deviation_needs_matching_resolutions():
    op = normal_options(angular_deviation_enabled=True)
    single = analyse_normal_maps([normal_image("b", tilted_rgb(10))], [], op)["report"][NORMAL_REPORT_HEADING]
    assert list(single["Whole image"]) == ["Image"]
    mixed = analyse_normal_maps(
        [normal_image("b", tilted_rgb(10))], [normal_image("a", tilted_rgb(10, shape=(10, 10)))], op
    )["report"][NORMAL_REPORT_HEADING]
    assert "same resolution" in mixed["Whole image"]["Change"][NORMAL_MAP_HEATMAP_METRICS["angular_deviation"]["name"]]


@pytest.mark.parametrize("mean, per_pixel, angular, after_count", [
    (True, False, False, 1), (True, True, True, 2), (False, True, False, 1), (False, False, True, 1),
    (True, True, True, 0),
])
def test_task_count_matches_reported_progress(mean, per_pixel, angular, after_count):
    before = [normal_image("b1", tilted_rgb(10)), normal_image("b2", tilted_rgb(12))]
    after = [normal_image(f"a{i}", tilted_rgb(0)) for i in range(after_count)]
    op = normal_options(mean_comparison=mean, per_pixel_comparison=per_pixel,
                        angular_deviation_enabled=angular, show_image_data=True)
    steps = []
    analyse_normal_maps(before, after, op, progress=steps.append)
    assert len(steps) == normal_task_count(before, after, op)


def test_table_rows_have_values_uncertainties_and_change():
    before = [normal_image("b1", tilted_rgb(20)), normal_image("b2", tilted_rgb(22))]
    after = [normal_image("a1", tilted_rgb(5))]
    op = normal_options(angular_deviation_enabled=True)
    rows = analyse_normal_maps(before, after, op)["table"]
    # Same layout as the colour table, which also gives a group average row for a single after image.
    assert [row["Image"] for row in rows] == ["Before 1", "Before 2", "Before avg", "After 1", "After avg", "Change"]
    assert all(set(row) == set(NORMAL_TABLE_COLUMNS) for row in rows)
    change = rows[-1]
    assert float(change["α (°)"]) == pytest.approx(-16.0, abs=0.01)
    assert float(change["α (°)+-"]) == pytest.approx(1.0, abs=0.01)
    assert float(change["θ (°)"]) == pytest.approx(16.0, abs=0.05)


def test_options_dictionary_reports_the_normal_map_settings_in_normal_mode():
    op = normal_options()
    details = op.to_dict()
    assert details["analysis_mode"] == "normal_maps"
    assert "roughness_window_size" in details and "rgb_comparison" not in details
    op.analysis_mode = AnalysisMode.COLOR_IMAGES
    assert "rgb_comparison" in op.to_dict() and "roughness_window_size" not in op.to_dict()


def test_enabled_metrics_follow_options():
    op = normal_options(roughness_enabled=False, angular_deviation_enabled=True)
    assert enabled_normal_metrics(op) == ("macro_tilt", "mean_curvature", "angular_deviation")


# --- Analysis thread and UI -------------------------------------------------------------------

@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    QApplication.instance() or QApplication([])
    window = main.MainWindow()
    yield window
    window.close()


def test_analysis_thread_runs_normal_maps_with_combined_mask_heatmaps():
    before = normal_image("b", tilted_rgb(20))
    after = normal_image("a", tilted_rgb(0))
    paper = np.ones((24, 32), dtype=bool)
    paper[:, :4] = False
    before.set_mask("paper", paper)
    before.set_mask("ink", ~paper)
    after.set_mask("paper", paper)
    after.set_mask("ink", ~paper)
    op = normal_options(use_masks=True, intersection_mask=True, per_pixel_comparison=True,
                        angular_deviation_enabled=True)
    thread = main.AnalysisThread([before], [after], op)
    thread.run()
    assert thread.error is None
    assert thread.current_task == thread.total_tasks
    assert list(thread.heatmaps) == list(LABELS.values())
    assert np.array_equal(thread.heatmap_masks[0], paper)
    stats = thread.heatmap_statistics["paper"][(LABELS["macro_tilt"], False)]
    assert stats[0] == pytest.approx(-20.0, abs=0.01)
    assert thread.table_columns is NORMAL_TABLE_COLUMNS
    assert NORMAL_REPORT_HEADING in thread.result


def test_mode_switch_shows_normal_settings_and_restores_colour_settings(window):
    group = window.analysis_settings_group
    window.normal_maps_radio.setChecked(True)
    assert window.normal_metrics_group.isVisibleTo(group)
    assert not window.mean_options_container.isVisibleTo(group)
    assert not window.colour_heatmap_container.isVisibleTo(group)
    assert window.normal_heatmap_note.isVisibleTo(group)
    window.color_images_radio.setChecked(True)
    assert not window.normal_metrics_group.isVisibleTo(group)
    assert window.mean_options_container.isVisibleTo(group)
    assert window.colour_heatmap_container.isVisibleTo(group)
    assert window.mask_threshold_label.text().startswith("Luminance threshold")


def test_roughness_window_stays_odd(window):
    window.roughness_window_spinbox.setValue(10)
    assert window.roughness_window_spinbox.value() == 11
    assert window.analysis_options.roughness_window_size == 11


def test_normal_mode_allows_mask_import_but_not_generation(window):
    window.normal_maps_radio.setChecked(True)
    window._set_tab_content_enabled(window.mask_tab, True)  # as after loading images
    assert window.use_mask_checkbox.isEnabled()
    window.use_mask_checkbox.setChecked(True)
    assert window.auto_import_masks_button.isEnabled()
    assert window.export_all_masks_button.isEnabled()
    assert not window.generate_all_masks_button.isEnabled()
    assert not window.luminance_radio.isEnabled()
    assert not window.mask_threshold_slider.isEnabled()
    window.color_images_radio.setChecked(True)  # switching mode unloads the images
    window._set_tab_content_enabled(window.mask_tab, True)
    assert window.use_mask_checkbox.isChecked()
    assert window.generate_all_masks_button.isEnabled()
    assert window.luminance_radio.isEnabled()


def test_cards_added_in_normal_mode_show_and_keep_invert_y(window, tmp_path):
    window.normal_maps_radio.setChecked(True)
    path = tmp_path / "normal.png"
    Image.fromarray((tilted_rgb(10) * 255).astype(np.uint8)).save(path)
    window._add_image_card(str(path))
    image_id = next(iter(window.loaded_images))
    card = window.load_image_cards[image_id]
    assert card.invert_y_checkbox.isVisibleTo(card)
    card.invert_y_checkbox.setChecked(True)  # before the image is loaded
    card.before_checkbox.setChecked(True)
    window._load_selected_images()
    deadline = time.monotonic() + 20
    while window._loading_thread is not None and time.monotonic() < deadline:
        QTest.qWait(10)
    assert window.images[image_id].invert_y is True


def run_ui_analysis(window, monkeypatch, before, after):
    window.normal_maps_radio.setChecked(True)
    window.images = {"b": before, "a": after}
    window.loaded_images = {key: {"path": "", "is_before": key == "b", "is_after": key == "a"} for key in "ba"}
    monkeypatch.setattr(window, "_before_ids", lambda: ["b"])
    monkeypatch.setattr(window, "_after_ids", lambda: ["a"])
    monkeypatch.setattr(window, "_active_image_keys", lambda: ["b", "a"])
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    window._set_tab_content_enabled(window.analysis_options_tab, True)  # as after loading images
    window.analysis_options.use_masks = False
    window._refresh_analysis_options_state()
    window.angular_deviation_enabled_checkbox.setChecked(True)
    window.per_pixel_comparison_checkbox.setChecked(True)
    window.analyze_button.setEnabled(True)
    window.analyze_images()
    deadline = time.monotonic() + 20
    while window._analysis_thread is not None and time.monotonic() < deadline:
        QTest.qWait(10)
    assert window._analysis_thread is None


def test_ui_analysis_shows_surface_heatmaps_with_recommended_palettes(window, monkeypatch):
    run_ui_analysis(window, monkeypatch, normal_image("b", tilted_rgb(20)), normal_image("a", tilted_rgb(0)))
    assert NORMAL_REPORT_HEADING in window.report.toPlainText()
    assert list(window.heatmap_buttons) == list(LABELS.values())
    assert window.tab_widget.isTabEnabled(window.tab_widget.indexOf(window.image_results_tab))
    for key, label in LABELS.items():
        window._select_heatmap(label)
        meta = NORMAL_MAP_HEATMAP_METRICS[key]
        assert window.heatmap_palette.currentText() == meta["palette"]
        low, high = window._heatmap_scale_values["low"], window._heatmap_scale_values["high"]
        assert (low == -high) if meta["signed"] else (low == 0)
        assert high > 0
    window._select_heatmap(LABELS["macro_tilt"])
    assert window.heatmap_preview.statistics_label.text() == "Avg -20.00  SD 0.00"
    window._place_heatmap_point(5, 5)
    assert window._heatmap_points[0]["value_label"].text().splitlines() == [
        "Before 20.00  SD 0.00", "After 0.00  SD 0.00", "Change -20.00  SD 0.00",
    ]


def test_heatmap_scale_uses_metric_decimals(window, monkeypatch):
    rng = np.random.default_rng(3)
    textured = np.clip(0.5 + rng.normal(0, 0.02, (24, 32, 3)), 0, 1)
    textured[..., 2] = 1.0
    run_ui_analysis(window, monkeypatch, normal_image("b", textured), normal_image("a", tilted_rgb(0)))
    window._select_heatmap(LABELS["roughness"])
    decimals = heatmap_decimals(LABELS["roughness"])
    editor = window._heatmap_scale_controls["high"][1]
    assert len(editor.text().split(".")[1]) == decimals
    assert window._heatmap_scale_values["high"] > 0  # small roughness changes are not rounded away


def test_invert_y_change_marks_analysis_out_of_date(window, monkeypatch):
    before, after = normal_image("b", tilted_rgb(20)), normal_image("a", tilted_rgb(0))
    run_ui_analysis(window, monkeypatch, before, after)
    revision = window._input_revision
    window._on_invert_y_toggled("a", True)
    assert window._input_revision == revision + 1
    assert window.images["a"].invert_y is True
    assert window._analysis_input_revision != window._input_revision


def test_csv_export_uses_surface_columns(window, monkeypatch, tmp_path):
    run_ui_analysis(window, monkeypatch, normal_image("b", tilted_rgb(20)), normal_image("a", tilted_rgb(0)))
    target = tmp_path / "surface.csv"

    def accept(dialog):
        dialog.findChild(main.QLineEdit).setText(str(target))
        dialog.findChild(main.QDialogButtonBox).button(main.QDialogButtonBox.Save).click()
        return QDialog.Accepted

    monkeypatch.setattr(QDialog, "exec", accept)
    window._export_analysis_csv()
    with open(target, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    assert rows[0][:4] == ["Image", "Image filename", "Mask", "Mask filename"]
    assert "α (°)" in rows[0] and "θ (°)" in rows[0] and "R" not in rows[0]
    change = dict(zip(rows[0], rows[-1]))
    assert float(change["α (°)"]) == pytest.approx(-20.0, abs=0.01)
