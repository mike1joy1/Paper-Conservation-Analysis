import time

import numpy as np
import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

import main
from paperdiff.heatmaps import HEATMAP_METRICS, calculate_heatmaps, render_heatmap
from paperdiff.image_state import analysis_options, image_data_colour
from paperdiff.workflow import delta_e_dict, rgb_distance_dict


def image(key, rgb, lab):
    result = image_data_colour(key)
    result.pixels["rgb"] = np.asarray(rgb, dtype=np.float32)
    result.pixels["lab"] = np.asarray(lab, dtype=np.float32)
    result._reset_masks_to_full()
    return result


def test_heatmaps_compare_per_pixel_averages_and_report_formulas():
    before = [
        image("b1", [[[0.1, 0.4, 0.8]]], [[[20, -10, 5]]]),
        image("b2", [[[0.3, 0.2, 0.6]]], [[[40, 10, 15]]]),
    ]
    after = [
        image("a1", [[[0.6, 0.1, 0.2]]], [[[50, -5, 0]]]),
        image("a2", [[[0.4, 0.3, 0.4]]], [[[30, -15, 10]]]),
    ]
    options = analysis_options()
    options.srgb_scale = 100
    options.ceilab_l_scale = 50
    options.ceilab_ab_scale = 64
    result = calculate_heatmaps(before, after, options)
    rgb_before = np.array([0.2, 0.3, 0.7])
    rgb_after = np.array([0.5, 0.2, 0.3])
    lab_before = np.array([30, 0, 10])
    lab_after = np.array([40, -10, 5])
    assert tuple(result) == HEATMAP_METRICS
    for metric, expected in rgb_distance_dict(rgb_before, rgb_after).items():
        assert result[metric][0, 0] == pytest.approx(expected)
    for metric, expected in delta_e_dict(lab_before, lab_after).items():
        assert result[metric][0, 0] == pytest.approx(expected)
    for metric, expected in zip(("R", "G", "B", "L*", "a*", "b*"), (30, -10, -40, 5, -5, -2.5)):
        assert result[metric][0, 0] == pytest.approx(expected)


def test_selected_metrics_shapes_and_mask_rendering():
    options = analysis_options()
    options.heatmap_metrics = ("R",)
    before = image("b", [[[0.5, 0, 0], [0.5, 0, 0]]], [[[0, 0, 0], [0, 0, 0]]])
    after = image("a", [[[0, 0, 0], [1, 0, 0]]], [[[0, 0, 0], [0, 0, 0]]])
    result = calculate_heatmaps([before], [after], options)
    assert list(result) == ["R"]
    assert np.allclose(result["R"], [[-127.5, 127.5]])
    rendered = render_heatmap(result["R"], -127.5, 127.5, [0, 0, 0], [1, 1, 1], [[True, False]])
    assert np.allclose(rendered, [[[0, 0, 0], [0.5, 0.5, 0.5]]])
    with pytest.raises(ValueError, match="start"):
        render_heatmap(result["R"], 1, 1, [0, 0, 0], [1, 1, 1])
    after.pixels["rgb"] = np.zeros((2, 2, 3))
    with pytest.raises(ValueError, match="same resolution"):
        calculate_heatmaps([before], [after], options)


def test_worker_and_viewer_use_combined_masks_and_signed_changes(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = main.MainWindow()
    window.tab_widget.setTabEnabled(window.tab_widget.indexOf(window.image_results_tab), True)
    before = image("b", [[[0.8, 0, 0], [0.2, 0, 0], [0.5, 0, 0]]],
                   [[[0, 0, 0], [0, 0, 0], [0, 0, 0]]])
    after = image("a", [[[0.2, 0, 0], [0.8, 0, 0], [0.5, 0, 0]]],
                  [[[0, 0, 0], [0, 0, 0], [0, 0, 0]]])
    before.set_mask("paper", [[True, False, True]])
    before.set_mask("ink", [[False, True, True]])
    after.set_mask("paper", [[True, False, False]])
    after.set_mask("ink", [[False, True, False]])
    options = analysis_options()
    options.per_pixel_comparison = True
    options.heatmap_metrics = ("R", "ΔE76")
    thread = main.AnalysisThread([before], [after], options)
    thread.run()
    assert thread.error is None
    assert thread.current_task == thread.total_tasks
    assert np.array_equal(thread.heatmap_masks[0], [[True, False, False]])
    assert np.array_equal(thread.heatmap_masks[1], [[False, True, False]])
    window._set_heatmap_results(thread.heatmaps, thread.heatmap_masks)
    window._select_heatmap("R")
    assert window.heatmap_absolute_checkbox.isEnabled()
    assert window._heatmap_scale_values["low"] < 0 < window._heatmap_scale_values["high"]
    window.heatmap_palette.setCurrentText("Greyscale")
    window.heatmap_region_buttons["paper"].setChecked(True)
    pixels = window.heatmap_preview._base_pixmap.toImage()
    assert pixels.pixelColor(0, 0).red() == 0
    assert pixels.pixelColor(1, 0).red() == 0
    window.heatmap_absolute_checkbox.setChecked(True)
    assert window._heatmap_scale_values["low"] == 0
    assert window._heatmap_scale_values["high"] == pytest.approx(25.5)
    assert window.heatmap_preview._base_pixmap.toImage().pixelColor(0, 0).red() == 255
    window._select_heatmap("ΔE76")
    assert not window.heatmap_absolute_checkbox.isEnabled()
    window._set_heatmap_scale_value("low", 1)
    window._set_heatmap_scale_value("high", 0)
    assert window.heatmap_preview.text() == "Invalid heatmap scale."
    window.close()


def test_per_pixel_requires_matching_resolutions_and_a_selected_metric(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = main.MainWindow()
    before = image("b", [[[0, 0, 0]]], [[[0, 0, 0]]])
    after = image("a", [[[0, 0, 0], [0, 0, 0]]], [[[0, 0, 0], [0, 0, 0]]])
    window.images = {"b": before, "a": after}
    monkeypatch.setattr(window, "_before_ids", lambda: ["b"])
    monkeypatch.setattr(window, "_after_ids", lambda: ["a"])
    monkeypatch.setattr(window, "_active_image_keys", lambda: ["b", "a"])
    window.tab_widget.setTabEnabled(window.tab_widget.indexOf(window.analysis_options_tab), True)
    window.analysis_options.use_masks = False
    window._refresh_analysis_options_state()
    assert not window.per_pixel_comparison_checkbox.isEnabled()
    after.pixels["rgb"] = after.pixels["rgb"][:, :1]
    after.pixels["lab"] = after.pixels["lab"][:, :1]
    window._refresh_analysis_options_state()
    assert window.per_pixel_comparison_checkbox.isEnabled()
    window.per_pixel_comparison_checkbox.setChecked(True)
    for checkbox in window.heatmap_metric_checkboxes.values():
        checkbox.setChecked(False)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args))
    window.analyze_button.setEnabled(True)
    window.analyze_images()
    assert window._analysis_thread is None
    assert "Select at least one" in warnings[0][2]
    window.close()


def test_analysis_ui_runs_selected_heatmaps_and_replaces_old_results(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = main.MainWindow()
    before = image("b", [[[0.8, 0, 0]]], [[[20, 0, 0]]])
    after = image("a", [[[0.2, 0, 0]]], [[[30, 0, 0]]])
    window.images = {"b": before, "a": after}
    monkeypatch.setattr(window, "_before_ids", lambda: ["b"])
    monkeypatch.setattr(window, "_after_ids", lambda: ["a"])
    monkeypatch.setattr(window, "_active_image_keys", lambda: ["b", "a"])
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args)))
    window.tab_widget.setTabEnabled(window.tab_widget.indexOf(window.analysis_options_tab), True)
    window.analysis_options.use_masks = False
    window._refresh_analysis_options_state()
    window.per_pixel_comparison_checkbox.setChecked(True)
    for metric, checkbox in window.heatmap_metric_checkboxes.items():
        checkbox.setChecked(metric == "R")
    assert window.analysis_options.heatmap_metrics == ("R",)
    window.analyze_button.setEnabled(True)
    window.analyze_images()
    deadline = time.monotonic() + 10
    while window._analysis_thread is not None and time.monotonic() < deadline:
        QTest.qWait(10)
    assert window._analysis_thread is None
    assert list(window.heatmaps) == ["R"]
    assert window.heatmaps["R"][0, 0] == pytest.approx(-153)
    assert window.tab_widget.isTabEnabled(window.tab_widget.indexOf(window.image_results_tab))

    def cancel_heatmaps(*args, **kwargs):
        main.QThread.currentThread().cancel_requested.set()
        raise main.AnalysisCancelled()

    monkeypatch.setattr(main, "calculate_heatmaps", cancel_heatmaps)
    window.analyze_images()
    deadline = time.monotonic() + 10
    while window._analysis_thread is not None and time.monotonic() < deadline:
        QTest.qWait(10)
    assert window._analysis_thread is None
    assert window.analysis_progress_label.text() == "Analysis cancelled."
    assert list(window.heatmaps) == ["R"]

    window.per_pixel_comparison_checkbox.setChecked(False)
    window.analyze_images()
    deadline = time.monotonic() + 10
    while window._analysis_thread is not None and time.monotonic() < deadline:
        QTest.qWait(10)
    assert window._analysis_thread is None
    assert window.heatmaps == {}
    window.close()
