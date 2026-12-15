"""Desktop app for paper conservation analysis.

The workflow is intentionally simple: the images are assumed to have been aligned
and cropped before they reach this application, and the app focuses on the
scientific comparison and report generation.
"""

import csv
import math
import os
import re
import sys
import tempfile
import traceback
from copy import copy
from datetime import datetime
from pathlib import Path
from threading import Event

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt

# Add the source tree to the import path so the app can import the package.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def get_icon_path():
    """Get the path to the application icon, handling both development and bundled exe modes."""
    # First try the bundled location (when running as frozen exe)
    if getattr(sys, 'frozen', False):
        # Running as bundled executable
        base_path = Path(sys.executable).parent
        icon_path = base_path / "paperca_icon.ico"
        if icon_path.exists():
            return icon_path
    
    # Fall back to development location
    icon_path = PROJECT_ROOT / "paperca_icon.ico"
    if icon_path.exists():
        return icon_path
    
    return None


def get_bundled_path(*parts):
    """Get the path to a bundled data file (PyInstaller unpacks data files to sys._MEIPASS)."""
    base_path = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT))
    return base_path.joinpath(*parts)


def get_help_path():
    return get_bundled_path("docs", "help.md")


def get_readme_path():
    return get_bundled_path("README.md")


HELP_ONLINE_URL = "https://github.com/mike1joy1/Paper-Conservation-Analysis/blob/main/docs/help.md"
README_ONLINE_URL = "https://github.com/mike1joy1/Paper-Conservation-Analysis/blob/main/README.md"
HELP_LINK_COLOUR = "#3e87e4"  # Matches GitHub's link colour.
# GitHub uses the system UI font, which is Segoe UI on Windows; the others are fallbacks.
HELP_FONT_FAMILIES = ["Segoe UI", "Helvetica Neue", "Arial"]
HELP_FONT_SIZE = 12  # Body text, in points; headings scale from it.
HELP_DEFAULT_TITLE = "Paper Conservation Analysis - Help"  # Used if help.md has no # heading.
README_DEFAULT_TITLE = "Paper Conservation Analysis - About"  # Used if README.md has no # heading.
HELP_SECTION_GAP = 24  # Pixels left above a heading when jumping to it.

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QSize, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import (
    QColor, QDesktopServices, QFont, QIcon, QImage, QLinearGradient, QPainter, QPen, QPixmap, QFontDatabase,
    QTextBlockFormat, QTextCursor, QTextFrameFormat, QTextLength, QTextTable,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QColorDialog,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSlider,
    QSpacerItem,
    QSpinBox,
    QSplitter,
    QStyle,
    QStyleOptionTab,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QTextBrowser,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    QScrollArea,
)

from paperdiff.image_state import AnalysisMode, analysis_options, image_data_colour, mask_to_colour_image
from paperdiff.heatmaps import (
    CHANNEL_METRICS, HEATMAP_METRICS, HEATMAP_PALETTES, NORMAL_MAP_HEATMAP_METRICS,
    calculate_heatmaps, heatmap_decimals, heatmap_value_bounds, normal_heatmap_metadata, render_display_heatmap,
)
from paperdiff.loading import load_image
from paperdiff.normal_workflow import (
    NORMAL_TABLE_COLUMNS, analyse_normal_maps, enabled_normal_metrics, normal_task_count,
)
from paperdiff.stats import verdict_for_region
from paperdiff.workflow import (
    TABLE_COLUMNS, IMAGE_DATA_COLUMNS, analysis_table, image_data_table,
    describe_region_change, heatmap_display_statistics, image_analysis,
)


# Each status specifies a colour and whether its circle is filled.
TAB_STATUS_STYLES: dict[str, tuple[str, bool]] = {
    "unavailable": ("#808080", False),
    "incomplete":  ("#d47716", False),
    "skipped":     ("#2e9e44", False),
    "complete":    ("#2e9e44", True),
    "in_progress": ("#287ac2", True),
    "out_of_date": ("#d47716", True),
}

TAB_STATUS_STYLES_GRAY: dict[str, tuple[str, bool]] = {
    "unavailable": ("#808080A0", False),
    "incomplete":  ("#d47716A0", False),
    "skipped":     ("#2e9e44A0", False),
    "complete":    ("#2e9e44A0", True),
    "in_progress": ("#287ac2A0", True),
    "out_of_date": ("#d47716A0", True),
}

def _csv_cell(value):
    text = str(value)
    stripped = text.lstrip()
    if text.startswith(("\t", "\r", "\n")) or (
        stripped.startswith(("=", "+", "-", "@"))
        and not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", stripped)
    ):
        return "'" + text
    return text


def _as_bool_mask(mask):
    """Convert 2D or 3-channel mask arrays to a 2D bool mask."""
    if mask is None:
        return None
    array = np.asarray(mask, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., 0]
    return array.astype(bool)


def _intersection_masks(images, check_cancelled=None):
    """Intersect the paper and ink masks across the supplied images."""
    mask_papers = []
    mask_inks = []
    for key in images:
        if check_cancelled is not None:
            check_cancelled()
        image_data = images[key]
        if image_data.pixels.get("rgb") is None:
            return None, None

        paper_mask = _as_bool_mask(image_data.masks.get("paper"))
        ink_mask = _as_bool_mask(image_data.masks.get("ink"))
        h, w = image_data.get_pixels("rgb").shape[:2]
        if paper_mask is None:
            paper_mask = np.ones((h, w), dtype=bool)
        if ink_mask is None:
            ink_mask = np.ones((h, w), dtype=bool)
        mask_papers.append(paper_mask)
        mask_inks.append(ink_mask)

    if check_cancelled is not None:
        check_cancelled()
    paper_intersection = np.logical_and.reduce(mask_papers)
    if check_cancelled is not None:
        check_cancelled()
    ink_intersection = np.logical_and.reduce(mask_inks)
    paper_intersection = np.repeat(paper_intersection[..., np.newaxis], 3, axis=-1)
    if check_cancelled is not None:
        check_cancelled()
    ink_intersection = np.repeat(ink_intersection[..., np.newaxis], 3, axis=-1)
    return paper_intersection, ink_intersection


class AnalysisCancelled(Exception):
    """Signal a requested cancellation from an analysis checkpoint."""


class ImageLoadingCancelled(Exception):
    """Signal a requested cancellation from an image-loading checkpoint."""


class ImageLoadingThread(QThread):
    """Load a complete image set without accessing UI widgets."""

    progress = Signal(int, int, str, str)

    def __init__(self, paths, reference_colours, parent=None):
        """Snapshot paths and initialise loading results and cancellation state."""
        super().__init__(parent)
        self.paths = paths.copy()
        self.reference_colours = reference_colours
        self.cancel_requested = Event()
        self.images = {}
        self.previews = {}
        self.error = None
        self.current_key = ""
        self.current_task = 0
        self.total_tasks = len(self.paths) * 5

    def _start_task(self, description):
        """Report the next loading step for the current image."""
        self._check_cancelled()
        self.current_task += 1
        self.progress.emit(self.current_task, self.total_tasks, self.current_key, description)

    def _check_cancelled(self):
        """Stop the loading worker at a cooperative cancellation checkpoint."""
        if self.cancel_requested.is_set():
            raise ImageLoadingCancelled()

    def run(self):
        """Prepare each image and preview, recording failures for the UI thread."""
        try:
            for key, path in self.paths.items():
                self._check_cancelled()
                self.current_key = key
                self._start_task("Loading image")
                image_data = image_data_colour(key)
                image_data.reference_colours = self.reference_colours[key]
                image_data.load_from_path(path, check_cancelled=self._check_cancelled, progress=self._start_task)
                self._check_cancelled()
                self._start_task("Preparing preview")
                rgb = np.ascontiguousarray((np.clip(image_data.get_pixels("rgb"), 0.0, 1.0) * 255.0).astype(np.uint8))
                self._check_cancelled()
                h, w, channels = rgb.shape
                self.previews[key] = QImage(rgb.data, w, h, w * channels, QImage.Format.Format_RGB888).copy()
                self.images[key] = image_data
            self._check_cancelled()
        except ImageLoadingCancelled:
            self.images.clear()
            self.previews.clear()
        except Exception:
            self.error = traceback.format_exc()


def make_preview_qimage(file_path):
    """Read an image file and return a thumbnail QImage (safe to create off the UI thread)."""
    with Image.open(file_path) as image:
        image.thumbnail((468, 352))
        rgb = image.convert("RGB")
        return QImage(rgb.tobytes(), rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888).copy()


class ImageUploadThread(QThread):
    """Read the thumbnails of uploaded image files without accessing UI widgets."""

    progress = Signal(int, int, str, str)

    def __init__(self, paths, parent=None):
        """Snapshot the paths and initialise results and cancellation state."""
        super().__init__(parent)
        self.paths = list(paths)
        self.cancel_requested = Event()
        self.previews = []
        self.errors = []
        self.error = None

    def run(self):
        """Prepare a preview per file; unreadable files are recorded and skipped."""
        total = len(self.paths)
        for index, path in enumerate(self.paths, start=1):
            if self.cancel_requested.is_set():
                break
            self.progress.emit(index, total, path, "Adding images")
            try:
                self.previews.append((path, make_preview_qimage(path)))
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                self.errors.append(f"{Path(path).name}: {exc}")


class AnalysisThread(QThread):
    """Run the analysis without accessing UI widgets."""

    progress = Signal(int, int, str)

    def __init__(self, before_images, after_images, options, parent=None):
        """Snapshot analysis options and initialise worker progress and results."""
        super().__init__(parent)
        self.before_images = list(before_images)
        self.after_images = list(after_images)
        images = self.before_images + self.after_images
        self.images = dict(enumerate(images))
        self.options = copy(options)
        self.result = None
        self.table_rows = []
        self.image_rows = []
        self.heatmaps = {}
        self.heatmap_masks = None
        self.heatmap_channels = {}
        self.heatmap_statistics = {}
        self.error = None
        self.cancel_requested = Event()
        self.use_intersection = len(images) > 1 and self.options.use_masks and self.options.intersection_mask
        self.normal_maps = self.options.analysis_mode == AnalysisMode.NORMAL_MAPS
        self.table_columns = NORMAL_TABLE_COLUMNS if self.normal_maps else TABLE_COLUMNS
        if self.normal_maps:
            self.total_tasks = int(self.use_intersection) + normal_task_count(
                self.before_images, self.after_images, self.options
            )
            # The heatmap statistics step runs only when the workflow produced heatmaps (see run).
            self.total_tasks += int(self._normal_heatmaps_expected())
            self.current_task = 0
            return
        colour_tasks = 1 + (len(images) * (1 + int(self.options.use_masks)) if self.options.mean_comparison else 0)
        self.total_tasks = (
            2 + int(self.options.show_image_data) + int(self.use_intersection)
            + colour_tasks * (int(self.options.rgb_comparison) + int(self.options.lab_comparison))
        )
        if self.options.per_pixel_comparison:
            metrics = set(self.options.heatmap_metrics)
            self.total_tasks += len(metrics) + int(bool(metrics & set(HEATMAP_METRICS[:2] + HEATMAP_METRICS[6:9])))
            self.total_tasks += int(bool(metrics & set(HEATMAP_METRICS[2:6] + HEATMAP_METRICS[9:12])))
            self.total_tasks += 1
        self.current_task = 0

    def _start_task(self, description):
        """Advance the task counter and report the current analysis stage."""
        self._check_cancelled()
        self.current_task += 1
        self.progress.emit(self.current_task, self.total_tasks, description)

    def _check_cancelled(self):
        """Stop the analysis worker at a cooperative cancellation checkpoint."""
        if self.cancel_requested.is_set():
            raise AnalysisCancelled()

    def _normal_heatmaps_expected(self):
        """Whether the normal map workflow will produce heatmaps for these images and options."""
        shapes = {image.get_pixels("rgb").shape for image in self.before_images + self.after_images}
        return bool(
            self.options.per_pixel_comparison and self.after_images and len(shapes) == 1
            and enabled_normal_metrics(self.options)
        )

    def _heatmap_masks_for_result(self):
        """Use the combined masks for heatmaps when masks are in use and at least one image has a mask."""
        if self.options.use_masks and any(any(image.masks_exists.values()) for image in self.images.values()):
            return (_as_bool_mask(self.options.int_paper_mask), _as_bool_mask(self.options.int_ink_mask))
        return None

    def _run_normal_maps(self):
        """Run the Normal Maps mode analysis (report, table and surface heatmaps)."""
        output = analyse_normal_maps(
            self.before_images, self.after_images, self.options,
            progress=self._start_task, check_cancelled=self._check_cancelled,
        )
        self.result = output["report"]
        self.table_rows = output["table"]
        self.image_rows = image_data_table(self.before_images, self.after_images, self.options)
        if output["heatmaps"]:
            self.heatmaps = output["heatmaps"]
            self.heatmap_channels = output["channels"]
            self.heatmap_masks = self._heatmap_masks_for_result()
            self._start_task("Summarising heatmap statistics")
            self.heatmap_statistics = heatmap_display_statistics(
                self.heatmaps, self.heatmap_masks, check_cancelled=self._check_cancelled,
            )

    def run(self):
        """Compute optional combined masks and run the analysis."""
        try:
            self._check_cancelled()
            if self.use_intersection:
                self._start_task("Calculating combined mask")
                self.options.int_paper_mask, self.options.int_ink_mask = _intersection_masks(
                    self.images, check_cancelled=self._check_cancelled
                )
            if self.normal_maps:
                self._run_normal_maps()
                self._check_cancelled()
                return
            self.result = image_analysis(
                self.before_images, self.after_images, self.options,
                progress=self._start_task, check_cancelled=self._check_cancelled
            )
            self.table_rows = analysis_table(
                self.before_images, self.after_images, self.options, check_cancelled=self._check_cancelled
            )
            self.image_rows = image_data_table(self.before_images, self.after_images, self.options)
            if self.options.per_pixel_comparison:
                self.heatmaps = calculate_heatmaps(
                    self.before_images, self.after_images, self.options,
                    progress=self._start_task, check_cancelled=self._check_cancelled,
                    channel_values=self.heatmap_channels,
                )
                self.heatmap_masks = self._heatmap_masks_for_result()
                self._start_task("Summarising heatmap statistics")
                self.heatmap_statistics = heatmap_display_statistics(
                    self.heatmaps, self.heatmap_masks, check_cancelled=self._check_cancelled,
                )
            self._check_cancelled()
        except AnalysisCancelled:
            self.result = None
            self.heatmaps = {}
        except Exception:
            self.error = traceback.format_exc()


class MaskBatchThread(QThread):
    """Generate or import masks for several images without accessing UI widgets."""

    item_done = Signal(int, int, str, str, str)

    def __init__(self, action, keys, images, paths=None, settings=None, parent=None):
        """Snapshot the images and settings used for the batch."""
        super().__init__(parent)
        self.action = action
        self.keys = list(keys)
        self.images = images
        self.paths = dict(paths or {})
        self.settings = dict(settings or {})
        self.cancel_requested = Event()

    def run(self):
        """Process each image in turn, reporting a status of ok, missing or error."""
        total = len(self.keys)
        for index, key in enumerate(self.keys, start=1):
            if self.cancel_requested.is_set():
                break
            status, detail = "ok", ""
            try:
                if self.action == "generate":
                    paper_mask, ink_mask, _border = self.images[key].generate_masks(**self.settings)
                    if paper_mask is None or ink_mask is None:
                        status = "skipped"
                else:
                    path = self.paths.get(key)
                    if not path:
                        status, detail = "error", "no export path is set"
                    else:
                        self.images[key].import_mask(path)
            except FileNotFoundError:
                status = "missing"
            except Exception as exc:
                status, detail = "error", str(exc)
            self.item_done.emit(index, total, key, status, detail)


class HeatmapExportThread(QThread):
    """Render and save heatmaps without blocking the interface."""

    progress = Signal(int, int, str)

    def __init__(self, jobs, heatmaps, masks, palette, mask_mode, mask_colour, parent=None):
        super().__init__(parent)
        self.jobs = jobs
        self.heatmaps = heatmaps
        self.masks = masks
        self.palette = palette
        self.mask_mode = mask_mode
        self.mask_colour = mask_colour
        self.cancel_requested = Event()
        self.saved = 0
        self.error = None

    def run(self):
        nearest_by_region = {}
        path = None
        try:
            for metric, region, path, low, high, absolute in self.jobs:
                if self.cancel_requested.is_set():
                    break
                self.progress.emit(self.saved, len(self.jobs), f"Exporting {metric} ({region})")
                values = self.heatmaps[metric]
                if absolute:
                    values = np.abs(values)
                mask = None
                if self.masks is not None:
                    paper, ink = self.masks
                    mask = paper | ink if region == "both" else (paper if region == "paper" else ink)
                nearest = None
                if self.mask_mode == "Closest point" and mask is not None and np.any(mask) and not np.all(mask):
                    if region not in nearest_by_region:
                        nearest_by_region[region] = distance_transform_edt(
                            ~mask, return_distances=False, return_indices=True)
                    nearest = nearest_by_region[region]
                image = render_display_heatmap(
                    values, low, high, self.palette, mask, self.mask_mode, self.mask_colour, nearest)
                if self.cancel_requested.is_set():
                    break
                rgb = (np.clip(image, 0.0, 1.0) * 255.0).astype("uint8")
                temporary_path = None
                try:
                    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as temporary:
                        temporary_path = Path(temporary.name)
                        Image.fromarray(rgb).save(temporary, format="PNG")
                    os.replace(temporary_path, path)
                finally:
                    if temporary_path is not None:
                        temporary_path.unlink(missing_ok=True)
                self.saved += 1
                self.progress.emit(self.saved, len(self.jobs), f"Exporting {metric} ({region})")
        except Exception:
            self.error = f"Unable to export {path}:\n{traceback.format_exc()}"


class ZoomableLabel(QLabel):
    """A QLabel that keeps a base pixmap and allows zooming via the mouse wheel."""

    clicked = Signal()

    FREE_PAN_VISIBLE_MARGIN = 64

    def __init__(self, text="", minimum_fit_ratio=1.0, free_pan=False):
        """Initialise the preview image, viewport, zoom, and pan state."""
        super().__init__(text)
        self._free_pan = free_pan
        self._base_pixmap = QPixmap()
        self._zoom_factor = 1.0
        self._auto_fit_zoom = True
        self._minimum_fit_ratio = minimum_fit_ratio
        self._fixed_viewport = QSize(320, 240)
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._panning = False
        self._pan_start_x = 0.0
        self._pan_start_y = 0.0
        self._pan_start_pos_x = 0.0
        self._pan_start_pos_y = 0.0
        self.setMinimumSize(120, 80)

    def sizeHint(self):
        """Suggest the configured viewport size to the layout."""
        return self._fixed_viewport if self._fixed_viewport.isValid() else QSize(320, 240)

    def minimumSizeHint(self):
        """Return the smallest suggested preview size."""
        return QSize(120, 80)

    def _clamp_pan(self, viewport: QSize, scaled_width: int, scaled_height: int, pan_x: float | None = None, pan_y: float | None = None):
        """Keep the image centred or within the viewport edges; in free-pan mode only keep part of it visible."""
        if pan_x is None:
            pan_x = self._pan_x
        if pan_y is None:
            pan_y = self._pan_y

        if self._free_pan:
            margin_x = min(self.FREE_PAN_VISIBLE_MARGIN, scaled_width, viewport.width())
            margin_y = min(self.FREE_PAN_VISIBLE_MARGIN, scaled_height, viewport.height())
            pan_x = min(viewport.width() - margin_x, max(margin_x - scaled_width, pan_x))
            pan_y = min(viewport.height() - margin_y, max(margin_y - scaled_height, pan_y))
            return pan_x, pan_y

        if scaled_width <= viewport.width():
            pan_x = (viewport.width() - scaled_width) / 2.0
        else:
            pan_x = min(0.0, max(viewport.width() - scaled_width, pan_x))

        if scaled_height <= viewport.height():
            pan_y = (viewport.height() - scaled_height) / 2.0
        else:
            pan_y = min(0.0, max(viewport.height() - scaled_height, pan_y))

        return pan_x, pan_y

    def resizeEvent(self, event):
        """Update the viewport and redraw the image after resizing."""
        super().resizeEvent(event)
        self._fixed_viewport = self.size()
        if self._base_pixmap is not None and not self._base_pixmap.isNull():
            if self._auto_fit_zoom:
                self._apply_fit_zoom()
            self._refresh_zoomed_pixmap()

    def setPixmap(self, pixmap, preserve_zoom: bool = False):
        """Set the source image, optionally retaining its current zoom and pan."""
        self._base_pixmap = pixmap if pixmap is not None else QPixmap()
        if preserve_zoom:
            self._auto_fit_zoom = False
            self._refresh_zoomed_pixmap()
            return

        self._auto_fit_zoom = True
        self._apply_fit_zoom()
        self._refresh_zoomed_pixmap()

    def setFixedViewport(self, width: int, height: int):
        """Set the viewport dimensions and fit the image to them."""
        self._fixed_viewport = QSize(width, height)
        self._apply_fit_zoom()
        self._refresh_zoomed_pixmap()

    def _fit_zoom_for_viewport(self, viewport: QSize | None = None) -> float:
        """Return the maximum zoom-out value that keeps the entire image inside the current viewport."""
        if self._base_pixmap is None or self._base_pixmap.isNull():
            return 1.0

        if viewport is None:
            viewport = self._fixed_viewport if self._fixed_viewport.width() > 0 and self._fixed_viewport.height() > 0 else self.size()
        if viewport.width() <= 0 or viewport.height() <= 0:
            return 1.0

        source_size = self._base_pixmap.size()
        if source_size.width() <= 0 or source_size.height() <= 0:
            return 1.0

        fit_factor = min(viewport.width() / source_size.width(), viewport.height() / source_size.height())
        return max(0.05, min(12.0, fit_factor))

    def _apply_fit_zoom(self):
        """Default to the maximum zoom-out state so the whole image stays visible and centred."""
        fit_zoom = self._fit_zoom_for_viewport()
        self._zoom_factor = max(0.05, min(12.0, fit_zoom))
        self._pan_x = 0.0
        self._pan_y = 0.0
        if self._free_pan and self._base_pixmap is not None and not self._base_pixmap.isNull():
            viewport = self._fixed_viewport if self._fixed_viewport.width() > 0 and self._fixed_viewport.height() > 0 else self.size()
            self._pan_x = (viewport.width() - self._base_pixmap.width() * self._zoom_factor) / 2.0
            self._pan_y = (viewport.height() - self._base_pixmap.height() * self._zoom_factor) / 2.0

    def _render_centered_pixmap(self, source_pixmap: QPixmap, viewport: QSize) -> QPixmap:
        """Paint the image inside the viewport and keep the current pan/zoom anchored."""
        canvas = QPixmap(viewport)
        canvas.fill(self.palette().color(self.backgroundRole()))

        if source_pixmap.isNull() or viewport.width() <= 0 or viewport.height() <= 0:
            return canvas

        scaled_width = max(1, int(source_pixmap.width() * self._zoom_factor))
        scaled_height = max(1, int(source_pixmap.height() * self._zoom_factor))
        self._pan_x, self._pan_y = self._clamp_pan(viewport, scaled_width, scaled_height)
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        if scaled_width * scaled_height <= 16_000_000:
            scaled = source_pixmap.scaled(QSize(scaled_width, scaled_height), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            painter.drawPixmap(int(round(self._pan_x)), int(round(self._pan_y)), scaled)
        else:
            # Scaling the whole image at high zoom can exhaust memory and freeze the app, so draw only the visible part.
            left = max(0.0, -self._pan_x)
            top = max(0.0, -self._pan_y)
            right = min(float(scaled_width), viewport.width() - self._pan_x)
            bottom = min(float(scaled_height), viewport.height() - self._pan_y)
            if right > left and bottom > top:
                target = QRectF(self._pan_x + left, self._pan_y + top, right - left, bottom - top)
                zoom_x = scaled_width / source_pixmap.width()
                zoom_y = scaled_height / source_pixmap.height()
                source = QRectF(left / zoom_x, top / zoom_y, (right - left) / zoom_x, (bottom - top) / zoom_y)
                painter.drawPixmap(target, source_pixmap, source)
        painter.end()
        return canvas

    def _refresh_zoomed_pixmap(self):
        """Render the source pixmap at the current zoom and pan."""
        if self._base_pixmap is None or self._base_pixmap.isNull():
            super().setPixmap(QPixmap())
            return

        viewport = self._fixed_viewport if self._fixed_viewport.width() > 0 and self._fixed_viewport.height() > 0 else self.size()
        if viewport.width() <= 0 or viewport.height() <= 0:
            viewport = self._base_pixmap.size()

        minimum_zoom = self._fit_zoom_for_viewport(viewport) * self._minimum_fit_ratio
        self._zoom_factor = max(minimum_zoom, min(12.0, self._zoom_factor))
        self._pan_x, self._pan_y = self._clamp_pan(viewport, max(1, int(self._base_pixmap.width() * self._zoom_factor)), max(1, int(self._base_pixmap.height() * self._zoom_factor)))
        super().setPixmap(self._render_centered_pixmap(self._base_pixmap, viewport))

    def wheelEvent(self, event):
        """Zoom around the mouse cursor while keeping the image in bounds."""
        if self._base_pixmap is None or self._base_pixmap.isNull():
            return

        self._auto_fit_zoom = False
        viewport = self.size()
        if viewport.width() <= 0 or viewport.height() <= 0:
            return

        old_zoom = self._zoom_factor
        delta = event.angleDelta().y()
        minimum_zoom = self._fit_zoom_for_viewport() * self._minimum_fit_ratio
        if delta > 0:
            new_zoom = min(12.0, max(minimum_zoom, old_zoom * 1.15))
        elif delta < 0:
            new_zoom = max(minimum_zoom, old_zoom * 0.85)
        else:
            return

        old_scaled_width = max(1, int(self._base_pixmap.width() * old_zoom))
        old_scaled_height = max(1, int(self._base_pixmap.height() * old_zoom))

        cursor_x = event.position().x()
        cursor_y = event.position().y()

        anchor_x = cursor_x - self._pan_x
        anchor_y = cursor_y - self._pan_y
        anchor_u = anchor_x / old_scaled_width
        anchor_v = anchor_y / old_scaled_height
        if not self._free_pan:
            anchor_u = max(0.0, min(1.0, anchor_u))
            anchor_v = max(0.0, min(1.0, anchor_v))

        new_scaled_width = max(1, int(self._base_pixmap.width() * new_zoom))
        new_scaled_height = max(1, int(self._base_pixmap.height() * new_zoom))
        new_pan_x = cursor_x - (anchor_u * new_scaled_width)
        new_pan_y = cursor_y - (anchor_v * new_scaled_height)

        self._zoom_factor = new_zoom
        self._pan_x, self._pan_y = self._clamp_pan(viewport, new_scaled_width, new_scaled_height, new_pan_x, new_pan_y)
        self._refresh_zoomed_pixmap()
        event.accept()

    def mousePressEvent(self, event):
        """Start panning on middle or right mouse button, emit click on left button."""
        if event.button() == Qt.MiddleButton or event.button() == Qt.RightButton:
            if self._base_pixmap is not None and not self._base_pixmap.isNull():
                self._panning = True
                self._pan_start_x = self._pan_x
                self._pan_start_y = self._pan_y
                self._pan_start_pos_x = event.position().x()
                self._pan_start_pos_y = event.position().y()
                event.accept()
                return
        
        self.clicked.emit()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        """Pan the image while dragging with middle or right mouse button."""
        if self._panning:
            delta_x = event.position().x() - self._pan_start_pos_x
            delta_y = event.position().y() - self._pan_start_pos_y
            
            new_pan_x = self._pan_start_x + delta_x
            new_pan_y = self._pan_start_y + delta_y
            
            viewport = self.size()
            scaled_width = max(1, int(self._base_pixmap.width() * self._zoom_factor))
            scaled_height = max(1, int(self._base_pixmap.height() * self._zoom_factor))
            
            self._pan_x, self._pan_y = self._clamp_pan(viewport, scaled_width, scaled_height, new_pan_x, new_pan_y)
            self._refresh_zoomed_pixmap()
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        """Stop panning when releasing middle or right mouse button."""
        if event.button() == Qt.MiddleButton or event.button() == Qt.RightButton:
            if self._panning:
                self._panning = False
                event.accept()
                return
        
        super().mouseReleaseEvent(event)

    def clear(self):
        """Clear the source image and reset zoom and pan."""
        self._base_pixmap = QPixmap()
        self._zoom_factor = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._panning = False
        super().clear()


class HeatmapPreview(ZoomableLabel):
    """A zoomable heatmap with statistics fixed over the viewport."""

    point_placed = Signal(int, int)
    cursor_moved = Signal(object)
    point_selected = Signal(int)
    point_moved = Signal(int, int, int)
    delete_requested = Signal(int)

    def __init__(self):
        super().__init__("No per-pixel heatmaps available.", minimum_fit_ratio=0.05, free_pan=True)
        self.statistics_label = QLabel()
        self.statistics_label.setTextFormat(Qt.PlainText)
        self.statistics_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.statistics_label.setStyleSheet(
            "background: rgba(0, 0, 0, 190); color: white; border: none; padding: 2px 6px;"
        )
        self.statistics_label.setToolTip(
            "Average and standard deviation of the displayed heatmap over the selected region."
        )
        self.statistics_label.hide()
        self.lock_symbol = ClickableSymbol()
        self.lock_symbol.setText("🔓")
        self.lock_symbol.setStyleSheet("background: transparent; border: none;")
        symbol_font = QFont(QApplication.font())
        symbol_font.setPointSizeF(self._overlay_point_size() * 1.3)
        self.lock_symbol.setFont(symbol_font)
        self.lock_notice = QLabel("Unlock display to view changes...")
        self.lock_notice.setAttribute(Qt.WA_TransparentForMouseEvents)
        notice_font = QFont(QApplication.font())
        notice_font.setPointSizeF(self._overlay_point_size())
        notice_font.setItalic(True)
        self.lock_notice.setFont(notice_font)
        self.lock_notice.setStyleSheet("background: transparent; border: none; color: #a0a0a0;")
        self.lock_notice.hide()
        lock_row = QHBoxLayout()
        lock_row.addWidget(self.lock_symbol)
        lock_row.addWidget(self.lock_notice)
        lock_row.addStretch()
        overlay = QVBoxLayout(self)
        overlay.setContentsMargins(8, 8, 8, 8)
        overlay.addLayout(lock_row)
        overlay.addStretch()
        self.cursor_label = QLabel()
        self.cursor_label.setTextFormat(Qt.PlainText)
        self.cursor_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.cursor_label.setStyleSheet(
            "background: rgba(0, 0, 0, 190); color: white; border: none; padding: 2px 6px;"
        )
        self.cursor_label.hide()
        bottom_row = QHBoxLayout()
        bottom_row.addWidget(self.cursor_label, alignment=Qt.AlignLeft | Qt.AlignBottom)
        bottom_row.addStretch()
        bottom_row.addWidget(self.statistics_label, alignment=Qt.AlignRight | Qt.AlignBottom)
        overlay.addLayout(bottom_row)
        self.points = []
        self.placing = False
        self.placing_radius = 10
        self._hover_position = None
        self.selected = None
        self._drag_index = None
        self._drag_offset = (0, 0)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMouseTracking(True)

    def set_points(self, points, selected=None):
        """Set the (x, y, radius) points, in image pixels, drawn over the heatmap."""
        self.points = list(points)
        self.selected = selected
        self.update()

    def set_placing(self, placing):
        """Make the next left click place a point instead of acting as a normal click."""
        self.placing = placing
        self.setCursor(Qt.CrossCursor if placing else Qt.ArrowCursor)
        self.update()

    def set_placing_radius(self, radius):
        """Set the radius of the circle previewed under the cursor while placing a point."""
        self.placing_radius = radius
        self.update()

    def _image_scale(self):
        """Return the on-screen size of one image pixel, matching how the image is drawn."""
        width, height = self._base_pixmap.width(), self._base_pixmap.height()
        return max(1, int(width * self._zoom_factor)) / width, max(1, int(height * self._zoom_factor)) / height

    def _image_position(self, position):
        """Return the image pixel under a widget position, or None when outside the image."""
        if self._base_pixmap.isNull():
            return None
        scale_x, scale_y = self._image_scale()
        x = math.floor((position.x() - self._pan_x) / scale_x)
        y = math.floor((position.y() - self._pan_y) / scale_y)
        if 0 <= x < self._base_pixmap.width() and 0 <= y < self._base_pixmap.height():
            return x, y
        return None

    def _point_at(self, position):
        """Return the index of the point under a widget position (nearest centre wins), or None."""
        scale_x, scale_y = self._image_scale()
        best, best_distance = None, None
        for index, (x, y, radius) in enumerate(self.points):
            dx = position.x() - (self._pan_x + (x + 0.5) * scale_x)
            dy = position.y() - (self._pan_y + (y + 0.5) * scale_y)
            distance = math.hypot(dx, dy)
            if distance <= max(8.0, radius * scale_x) and (best is None or distance < best_distance):
                best, best_distance = index, distance
        return best

    def _clamped_image_position(self, position):
        """Return the image pixel nearest a widget position, clamped to the image."""
        scale_x, scale_y = self._image_scale()
        x = math.floor((position.x() - self._pan_x) / scale_x)
        y = math.floor((position.y() - self._pan_y) / scale_y)
        return (
            min(max(x, 0), self._base_pixmap.width() - 1),
            min(max(y, 0), self._base_pixmap.height() - 1),
        )

    def mousePressEvent(self, event):
        if self.placing and event.button() == Qt.LeftButton:
            position = self._image_position(event.position())
            if position is not None:
                self.point_placed.emit(*position)
            event.accept()
            return
        if event.button() == Qt.LeftButton and not self._base_pixmap.isNull():
            self.setFocus()
            index = self._point_at(event.position())
            self.point_selected.emit(-1 if index is None else index)
            if index is not None:
                px, py = self._clamped_image_position(event.position())
                self._drag_index = index
                self._drag_offset = (self.points[index][0] - px, self.points[index][1] - py)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self._drag_index is not None:
            px, py = self._clamped_image_position(event.position())
            x = min(max(px + self._drag_offset[0], 0), self._base_pixmap.width() - 1)
            y = min(max(py + self._drag_offset[1], 0), self._base_pixmap.height() - 1)
            self.point_moved.emit(self._drag_index, x, y)
        self._hover_position = self._image_position(event.position())
        self.cursor_moved.emit(self._hover_position)
        if self.placing:
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._drag_index is not None:
            self._drag_index = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.selected is not None:
            self.delete_requested.emit(self.selected)
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        super().wheelEvent(event)
        self._hover_position = self._image_position(event.position())
        self.cursor_moved.emit(self._hover_position)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self._hover_position = None
        self.cursor_moved.emit(None)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._base_pixmap.isNull():
            return
        preview = []
        if self.placing and self._hover_position is not None:
            preview.append((*self._hover_position, self.placing_radius))
        if not self.points and not preview:
            return
        scale_x, scale_y = self._image_scale()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(Qt.NoBrush)
        for index, (x, y, radius) in enumerate([*self.points, *preview], start=1):
            is_preview = index > len(self.points)
            centre = QPointF(self._pan_x + (x + 0.5) * scale_x, self._pan_y + (y + 0.5) * scale_y)
            is_selected = not is_preview and index - 1 == self.selected
            outline = ((Qt.black, 4), (QColor("#ffb000"), 2)) if is_selected else ((Qt.black, 3), (Qt.white, 1))
            for colour, width in outline:
                painter.setPen(QPen(colour, width, Qt.DashLine if is_preview else Qt.SolidLine))
                if radius > 0:
                    painter.drawEllipse(centre, (radius + 0.5) * scale_x, (radius + 0.5) * scale_y)
                if not is_preview:
                    painter.drawLine(centre + QPointF(-4, 0), centre + QPointF(4, 0))
                    painter.drawLine(centre + QPointF(0, -4), centre + QPointF(0, 4))
            if not is_preview:
                painter.setPen(Qt.black)
                painter.drawText(centre + QPointF(7, -5), str(index))
                painter.setPen(Qt.white)
                painter.drawText(centre + QPointF(6, -6), str(index))
        painter.end()

    @staticmethod
    def _overlay_point_size():
        """Return a positive point size; the application font may be pixel-sized (point size -1)."""
        size = QApplication.font().pointSizeF()
        return size if size > 0 else 9.0

    def clear(self):
        self.statistics_label.hide()
        self.cursor_label.hide()
        super().clear()


class ClickableLabel(ZoomableLabel):
    """A zoomable label that emits a click signal so the alignment viewer can cycle images."""

    def __init__(self, text=""):
        super().__init__(text, minimum_fit_ratio=0.05, free_pan=True)


class CardGridArea(QScrollArea):
    """Vertically scrolling area that lays fixed-size cards out in as many columns as fit."""

    SPACING = 10
    MARGIN = 10
    files_dropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cards = []
        self._placeholder = None
        self._drop_overlay = None
        self.accepted_suffixes = None
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setFrameShape(QFrame.NoFrame)
        # Transparent via autofill rather than stylesheets, which would restyle the cards' native controls.
        self.viewport().setAutoFillBackground(False)
        self._container = QWidget()
        self._container.setAutoFillBackground(False)
        self._grid = QGridLayout(self._container)
        self._grid.setSpacing(self.SPACING)
        self._grid.setContentsMargins(self.MARGIN, self.MARGIN, self.MARGIN, self.MARGIN)
        self._grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.setWidget(self._container)
        self._container.setAutoFillBackground(False)

    def enable_file_drops(self, suffixes):
        """Accept dropped files with the given suffixes and report them through files_dropped."""
        self.accepted_suffixes = {suffix.lower() for suffix in suffixes}
        self.setAcceptDrops(True)

    def set_placeholder(self, symbol, text):
        """Show a centred symbol and hint while the area has no cards."""
        if self._placeholder is None:
            self._placeholder = QLabel(self.viewport())
            self._placeholder.setAlignment(Qt.AlignCenter)
            self._placeholder.setAttribute(Qt.WA_TransparentForMouseEvents)
            self._placeholder.setStyleSheet("background: transparent; border: none;")
        self._placeholder.setText(
            f"<div style='font-size: 56px; color: gray;'>{symbol}</div>"
            f"<div style='font-size: 15px; color: gray;'>{text}</div>"
        )
        self._update_placeholder()

    def _update_placeholder(self):
        """Keep the placeholder sized to the viewport and visible only when there are no cards."""
        if self._placeholder is not None:
            self._placeholder.setGeometry(self.viewport().rect())
            self._placeholder.setVisible(not self._cards)

    def _set_drop_highlight(self, active):
        """Outline and tint the whole area while a supported drag hovers over it."""
        if self._drop_overlay is None:
            self._drop_overlay = QFrame(self.viewport())
            self._drop_overlay.setObjectName("dropOverlay")
            self._drop_overlay.setAttribute(Qt.WA_TransparentForMouseEvents)
            highlight = self.palette().highlight().color()
            self._drop_overlay.setStyleSheet(
                f"#dropOverlay {{ background: rgba({highlight.red()}, {highlight.green()}, {highlight.blue()}, 40);"
                f" border: 2px dashed {highlight.name()}; border-radius: 6px; }}"
            )
        self._drop_overlay.setGeometry(self.viewport().rect())
        self._drop_overlay.setVisible(active)
        if active:
            self._drop_overlay.raise_()

    def _dropped_paths(self, event):
        """Return the local files in a drag event that have an accepted suffix."""
        if self.accepted_suffixes is None or not event.mimeData().hasUrls():
            return []
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        return [path for path in paths if Path(path).suffix.lower() in self.accepted_suffixes]

    def dragEnterEvent(self, event):
        """Accept drags that carry at least one supported image file."""
        if self._dropped_paths(event):
            event.acceptProposedAction()
            self._set_drop_highlight(True)
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        """Keep accepting a supported drag while it moves over the area."""
        if self._dropped_paths(event):
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        """Remove the highlight when the drag leaves the area."""
        self._set_drop_highlight(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        """Report the dropped image files."""
        self._set_drop_highlight(False)
        paths = self._dropped_paths(event)
        if paths:
            event.acceptProposedAction()
            self.files_dropped.emit(paths)

    def add_card(self, card):
        """Append a card and re-flow the grid."""
        self._cards.append(card)
        card.setParent(self._container)
        card.show()
        self._reflow()
        self._update_placeholder()

    def remove_card(self, card):
        """Remove a card and re-flow the grid."""
        if card in self._cards:
            self._cards.remove(card)
            self._grid.removeWidget(card)
            card.deleteLater()
            self._reflow()
            self._update_placeholder()

    def cards(self):
        """Return the cards in grid order."""
        return list(self._cards)

    def set_order(self, cards):
        """Arrange the existing cards in the given order."""
        if list(cards) != self._cards:
            self._cards = list(cards)
            self._reflow()

    def move_card(self, card, step):
        """Move a card one place earlier (-1) or later (+1); return whether it moved."""
        index = self._cards.index(card)
        target = index + step
        if not 0 <= target < len(self._cards):
            return False
        self._cards[index], self._cards[target] = self._cards[target], self._cards[index]
        self._reflow()
        return True

    def _reflow(self):
        if not self._cards:
            return
        card_width = self._cards[0].width()
        available = self.viewport().width() - 2 * self.MARGIN
        columns = max(1, (available + self.SPACING) // (card_width + self.SPACING))
        for card in self._cards:
            self._grid.removeWidget(card)
        for index, card in enumerate(self._cards):
            self._grid.addWidget(card, index // columns, index % columns)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reflow()
        self._update_placeholder()
        if self._drop_overlay is not None and self._drop_overlay.isVisible():
            self._drop_overlay.setGeometry(self.viewport().rect())


class ImageCardWidget(QFrame):
    """A reusable image card widget with before/after selection checkboxes and removal button.
    
    For load tab: displays an image with before/after classification.
    For mask tab: displays masks and generation/import controls.
    """
    
    removed = Signal(str)  # emits the image_id when remove button is clicked
    before_toggled = Signal(str, bool)  # emits (image_id, is_before)
    after_toggled = Signal(str, bool)  # emits (image_id, is_after)
    load_requested = Signal(str)  # emits the image_id when its load button is clicked
    move_requested = Signal(str, int)  # emits (image_id, -1 for left / +1 for right)
    
    PREVIEW_WIDTH = 234
    PREVIEW_HEIGHT = 176  # 4:3
    CARD_WIDTH_COLOR = 250
    CARD_HEIGHT_COLOR = 350
    CARD_WIDTH_NORMAL = 250
    CARD_HEIGHT_NORMAL = 400  # Bigger to accommodate Invert Y checkbox

    def __init__(self, image_id: str, pixmap=None, parent=None, filename: str = "", details: str = ""):
        """Initialize the card with an ID and optional preview pixmap.
        
        Args:
            image_id: Unique identifier for this image
            pixmap: QPixmap to display (optional for first setup)
            parent: Parent widget
        """
        super().__init__(parent)
        self.image_id = image_id
        self.setObjectName("imageCard")
        self._loaded = False
        # Painted manually (no stylesheet) so child checkboxes and buttons keep the native app styling.
        self._is_normal_maps_mode = False
        self._update_card_size()
        self._main_layout = None
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        self._main_layout = layout
        
        header = QHBoxLayout()
        self.filename_label = QLabel(filename)
        self.filename_label.setStyleSheet("font-weight: bold; font-size: 13px; border: none; background: transparent;")
        self.filename_label.setToolTip(filename)
        self.filename_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.filename_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        header.addWidget(self.filename_label, 1)
        self.remove_button = QPushButton("✕")
        self.remove_button.setFlat(True)
        self.remove_button.setFixedSize(20, 20)
        self.remove_button.setCursor(Qt.PointingHandCursor)
        self.remove_button.setStyleSheet(
            "QPushButton { border: none; background: transparent; font-size: 14px; font-weight: bold; }"
            "QPushButton:hover { color: #c0392b; }"
        )
        self.remove_button.setToolTip("Remove this image")
        self.remove_button.clicked.connect(self._on_remove_clicked)
        header.addWidget(self.remove_button)
        layout.addLayout(header)
        
        # Image preview (4:3, image fully contained)
        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setFixedSize(self.PREVIEW_WIDTH, self.PREVIEW_HEIGHT)
        self.preview_label.setStyleSheet("border: 1px solid #888; background: #262626;")
        self.set_pixmap(pixmap)
        layout.addWidget(self.preview_label)

        path_text, _, info_text = details.partition("\n")
        details_box = QVBoxLayout()
        details_box.setSpacing(4)
        details_box.setContentsMargins(0, 0, 0, 0)
        self.details_label = QLabel(path_text)
        self.info_label = QLabel(info_text)
        for label in (self.details_label, self.info_label):
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            label.setStyleSheet("font-size: 11px; border: none; background: transparent;")
            label.setToolTip(details)
            details_box.addWidget(label)
        details_box.addStretch(1)
        layout.addLayout(details_box, 1)
        
        # Before/After checkboxes and per-card load button
        checkbox_layout = QHBoxLayout()
        self.before_checkbox = QCheckBox("Before")
        self.before_checkbox.setToolTip("Mark this as a before image")
        self.before_checkbox.toggled.connect(lambda checked: self.before_toggled.emit(self.image_id, checked))
        checkbox_layout.addWidget(self.before_checkbox)
        
        self.after_checkbox = QCheckBox("After")
        self.after_checkbox.setToolTip("Mark this as an after image")
        self.after_checkbox.toggled.connect(lambda checked: self.after_toggled.emit(self.image_id, checked))
        checkbox_layout.addWidget(self.after_checkbox)

        checkbox_layout.addStretch(1)
        self.load_button = QPushButton("Load")
        self.load_button.setToolTip("Load this image for analysis (tick Before or After first).")
        self.load_button.setEnabled(False)
        self.load_button.clicked.connect(lambda: self.load_requested.emit(self.image_id))
        checkbox_layout.addWidget(self.load_button)
        layout.addLayout(checkbox_layout)

        # Invert Y checkbox (for Normal Maps mode) - BEFORE arrow buttons
        self.invert_y_checkbox = QCheckBox("Invert Y (DirectX)")
        self.invert_y_checkbox.setToolTip("Check for DirectX convention (+Y down); uncheck for OpenGL (+Y up)")
        self.invert_y_checkbox.setChecked(False)
        self.invert_y_checkbox.setVisible(False)
        layout.addWidget(self.invert_y_checkbox)

        arrow_layout = QHBoxLayout()
        self.left_button = QPushButton("◀")
        self.left_button.setToolTip("Move this image earlier in the order")
        self.left_button.clicked.connect(lambda: self.move_requested.emit(self.image_id, -1))
        self.right_button = QPushButton("▶")
        self.right_button.setToolTip("Move this image later in the order")
        self.right_button.clicked.connect(lambda: self.move_requested.emit(self.image_id, 1))
        for button in (self.left_button, self.right_button):
            button.setFixedWidth(40)
        arrow_layout.addWidget(self.left_button)
        arrow_layout.addStretch(1)
        arrow_layout.addWidget(self.right_button)
        layout.addLayout(arrow_layout)
        
        # Ticking one box unticks the other; both may be unticked.
        self.before_checkbox.toggled.connect(lambda checked: checked and self.after_checkbox.setChecked(False))
        self.after_checkbox.toggled.connect(lambda checked: checked and self.before_checkbox.setChecked(False))
        self.before_checkbox.toggled.connect(lambda _checked: self.update())
        self.after_checkbox.toggled.connect(lambda _checked: self.update())

    def _update_card_size(self):
        """Update card size based on analysis mode."""
        if self._is_normal_maps_mode:
            self.setFixedSize(self.CARD_WIDTH_NORMAL, self.CARD_HEIGHT_NORMAL)
        else:
            self.setFixedSize(self.CARD_WIDTH_COLOR, self.CARD_HEIGHT_COLOR)

    def set_normal_maps_mode(self, is_normal_maps: bool):
        """Update card size and invert Y checkbox visibility for Normal Maps mode."""
        self._is_normal_maps_mode = is_normal_maps
        self._update_card_size()
        if hasattr(self, 'invert_y_checkbox'):
            self.invert_y_checkbox.setVisible(is_normal_maps)

    def set_loaded(self, loaded: bool):
        """Show a green border while the image is loaded for analysis."""
        self._loaded = loaded
        self.update()


    def paintEvent(self, event):
        """Draw the card background and border."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        palette = self.palette()

        def blend(amount):
            """Mix the window colour towards the text colour so card colours follow light/dark themes."""
            base, text = palette.window().color(), palette.windowText().color()
            return QColor(
                *(int(b + (t - b) * amount) for b, t in zip(base.getRgb()[:3], text.getRgb()[:3]))
            )

        selected = self.before_checkbox.isChecked() or self.after_checkbox.isChecked()
        width = 2 if self._loaded else 1
        if self._loaded:
            colour = QColor("#2e9e44")
        elif selected:
            colour = blend(0.6)
        else:
            colour = blend(0.25)
        pen = QPen(colour)
        pen.setWidth(width)
        painter.setPen(pen)
        painter.setBrush(palette.window().color() if selected or self._loaded else blend(0.07))
        half = width / 2
        painter.drawRoundedRect(QRectF(half, half, self.width() - width, self.height() - width), 6, 6)
    
    def set_pixmap(self, pixmap):
        """Update the displayed image, scaled to fit entirely inside the 4:3 box."""
        if pixmap and not pixmap.isNull():
            inner = QSize(self.PREVIEW_WIDTH - 2, self.PREVIEW_HEIGHT - 2)
            self.preview_label.setPixmap(pixmap.scaled(inner, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def set_before(self, checked: bool, block_signals=False):
        """Set the before checkbox state."""
        with self._block_signals_context(self.before_checkbox) if block_signals else self._no_op_context():
            self.before_checkbox.setChecked(checked)
    
    def set_after(self, checked: bool, block_signals=False):
        """Set the after checkbox state."""
        with self._block_signals_context(self.after_checkbox) if block_signals else self._no_op_context():
            self.after_checkbox.setChecked(checked)
    
    def is_before(self) -> bool:
        """Check if marked as before."""
        return self.before_checkbox.isChecked()
    
    def is_after(self) -> bool:
        """Check if marked as after."""
        return self.after_checkbox.isChecked()
    
    def _on_remove_clicked(self):
        """Emit removal signal."""
        self.removed.emit(self.image_id)
    
    @staticmethod
    def _block_signals_context(widget):
        """Context manager to temporarily block signals."""
        class SignalBlocker:
            def __enter__(self):
                widget.blockSignals(True)
                return self
            def __exit__(self, *args):
                widget.blockSignals(False)
        return SignalBlocker()
    
    @staticmethod
    def _no_op_context():
        """No-op context manager."""
        class NoOp:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
        return NoOp()


class TabStatusIndicator(QWidget):
    """Draw a tab status as a filled or outlined circle."""

    def __init__(self):
        super().__init__()
        self._state = "unavailable"
        self._greyed = False
        self.setFixedSize(14, 14)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def set_status(self, state, description, greyed=False):
        self.setAccessibleName(description)
        if (self._state, self._greyed) != (state, greyed):
            self._state = state
            self._greyed = greyed
            self.update()

    def paintEvent(self, event):
        colour_name, filled = (TAB_STATUS_STYLES_GRAY if self._greyed else TAB_STATUS_STYLES)[self._state]
        colour = QColor(colour_name[:7])
        if len(colour_name) == 9:
            colour.setAlpha(int(colour_name[7:], 16))
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(colour)
        pen.setWidthF(1.5)
        painter.setPen(pen)
        if filled:
            painter.setBrush(colour)
        else:
            painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QRectF(2, 2, 10, 10))


class AnalysisTabBar(QTabBar):
    def initStyleOption(self, option: QStyleOptionTab, tab_index: int):
        """Suppress hover styling for disabled tabs."""
        super().initStyleOption(option, tab_index)
        if not self.isTabEnabled(tab_index):
            option.state &= ~QStyle.StateFlag.State_MouseOver


class ClickableSymbol(QLabel):
    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self.clicked.emit()
            event.accept()
        else:
            super().keyPressEvent(event)


class PreviewSelectorScrollArea(QScrollArea):
    """Scroll the preview selector horizontally using a mouse wheel or trackpad."""

    def __init__(self):
        super().__init__()
        self._wheel_remainder = 0.0

    def wheelEvent(self, event):
        scrollbar = self.horizontalScrollBar()
        if scrollbar.maximum() == scrollbar.minimum():
            super().wheelEvent(event)
            return
        pixel_delta = event.pixelDelta()
        angle_delta = event.angleDelta()
        if not pixel_delta.isNull():
            delta = pixel_delta.x() or pixel_delta.y()
        else:
            delta = (angle_delta.x() or angle_delta.y()) * scrollbar.singleStep() * 3 / 120
        if not delta:
            super().wheelEvent(event)
            return
        self._wheel_remainder += delta
        whole_pixels = int(self._wheel_remainder)
        self._wheel_remainder -= whole_pixels
        scrollbar.setValue(scrollbar.value() - whole_pixels)
        event.accept()


class HelpWindow(QWidget):
    """A separate window that shows a bundled Markdown file: the help guide (docs/help.md) or the README."""

    def __init__(self, parent=None, path_getter=get_help_path, online_url=HELP_ONLINE_URL,
                 default_title=HELP_DEFAULT_TITLE):
        super().__init__(parent, Qt.Window)
        self._path_getter = path_getter
        self._online_url = online_url
        self._default_title = default_title
        self.setWindowTitle(default_title)  # Replaced by the file's first # heading when it loads.
        self.resize(924, 645)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 8)
        layout.setSpacing(8)

        self.browser = QTextBrowser()
        self.browser.setFrameShape(QFrame.NoFrame)
        # Links are handled here so "#heading" links scroll within the guide and web links open in the browser.
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(self._open_link)
        self.browser.document().setDocumentMargin(24)
        help_font = QFont()
        help_font.setFamilies(HELP_FONT_FAMILIES)
        help_font.setPointSize(HELP_FONT_SIZE)
        self.browser.document().setDefaultFont(help_font)
        self.browser.verticalScrollBar().valueChanged.connect(self._highlight_current_section)

        # Contents pane: main sections, with their sub-sections indented beneath them.
        self.contents = QTreeWidget()
        self.contents.setHeaderHidden(True)
        self.contents.setRootIsDecorated(False)
        self.contents.setItemsExpandable(False)
        self.contents.setIndentation(14)
        self.contents.setFrameShape(QFrame.NoFrame)
        self.contents.setFocusPolicy(Qt.NoFocus)
        contents_font = QFont()
        contents_font.setFamilies(HELP_FONT_FAMILIES)
        contents_font.setPointSize(HELP_FONT_SIZE - 2)
        self.contents.setFont(contents_font)
        self.contents.setStyleSheet(
            "QTreeWidget { background: palette(window); padding: 16px 6px; }"
            "QTreeWidget::item { padding: 3px 4px; }"
            # No expand/collapse arrows: every level always shows, with indentation alone showing the nesting.
            "QTreeWidget::branch { image: none; border-image: none; }"
        )
        self.contents.itemClicked.connect(self._contents_clicked)
        self._sections = []  # (heading block, contents item), in document order
        self._clicked_item = None

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.contents)
        splitter.addWidget(self.browser)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([220, 704])
        splitter.setCollapsible(1, False)
        layout.addWidget(splitter, 1)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(12, 0, 12, 0)
        online_button = QPushButton("View online")
        online_button.setToolTip("Open the latest version of this page on GitHub.")
        online_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self._online_url)))
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)
        buttons.addStretch(1)
        buttons.addWidget(online_button)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)

    def load(self):
        """(Re)read the file, so edits show the next time the window is opened."""
        path = self._path_getter()
        try:
            text = path.read_text(encoding="utf-8")
            missing = ""
        except OSError:
            text = f"# {self._default_title}\n\nThe file could not be found at `{path}`.\n\nSee {self._online_url}"
            missing = " not found"
        try:
            name = path.relative_to(get_bundled_path()).as_posix()
        except ValueError:
            name = path.name
        self._file_name = name + missing  # Shown in brackets in the window title.
        document = self.browser.document()
        # Relative image paths in the Markdown (e.g. images/mask.png) are resolved from the docs folder.
        document.setBaseUrl(QUrl.fromLocalFile(str(path.parent) + "/"))
        scroll = self.browser.verticalScrollBar().value()
        self.browser.setMarkdown(text)
        self._add_heading_anchors()
        self._add_spacing()
        self._build_contents()
        self._update_title()
        self.browser.verticalScrollBar().setValue(scroll)
        self._highlight_current_section()

    @staticmethod
    def heading_slug(text):
        """Make a GitHub-style anchor name, so the same "#links" work in the app and on GitHub."""
        slug = re.sub(r"[^\w\- ]", "", text.strip().lower())
        return slug.replace(" ", "-")

    def _add_heading_anchors(self):
        """Give each heading an anchor name; Qt's Markdown reader does not create them."""
        document = self.browser.document()
        block = document.begin()
        seen = {}
        while block.isValid():
            if block.blockFormat().headingLevel() > 0 and block.text().strip():
                slug = self.heading_slug(block.text())
                # Like GitHub, repeated headings get -1, -2, ... appended.
                count = seen.get(slug, 0)
                seen[slug] = count + 1
                if count:
                    slug = f"{slug}-{count}"
                cursor = QTextCursor(block)
                cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
                char_format = cursor.charFormat()
                char_format.setAnchor(True)
                char_format.setAnchorNames([slug])
                cursor.mergeCharFormat(char_format)
            block = block.next()

    def _update_title(self):
        """Title the window with the file's first top-level (#) heading, followed by the file name in brackets."""
        title = self._default_title
        block = self.browser.document().begin()
        while block.isValid():
            if block.blockFormat().headingLevel() == 1 and block.text().strip():
                title = block.text().strip()
                break
            block = block.next()
        self.setWindowTitle(f"{title} ({self._file_name})")

    def _build_contents(self):
        """List the title (#), main (##) and sub (###) headings in the contents pane.

        Each heading is indented one step per level below #, nested under the nearest higher-level heading
        above it. # and ## headings are bold, and # titles a little larger.
        """
        self.contents.clear()
        self._sections = []
        self._clicked_item = None
        parents = {}  # heading level -> the most recent item at that level
        block = self.browser.document().begin()
        while block.isValid():
            level = block.blockFormat().headingLevel()
            if level in (1, 2, 3) and block.text().strip():
                anchors = block.begin().fragment().charFormat().anchorNames() if not block.begin().atEnd() else []
                parent = next((parents[higher] for higher in range(level - 1, 0, -1) if higher in parents), None)
                item = QTreeWidgetItem(parent if parent is not None else self.contents, [block.text()])
                if level <= 2:
                    font = item.font(0)
                    font.setBold(True)
                    if level == 1:
                        font.setPointSize(font.pointSize() + 1)
                    item.setFont(0, font)
                parents[level] = item
                for lower in [key for key in parents if key > level]:
                    del parents[lower]  # A new heading ends the sections below it.
                item.setData(0, Qt.UserRole, anchors[0] if anchors else "")
                item.setToolTip(0, block.text())
                self._sections.append((block, item))
            block = block.next()
        self.contents.expandAll()

    def _contents_clicked(self, item):
        anchor = item.data(0, Qt.UserRole)
        if anchor:
            # Sections near the end cannot scroll to the top, so the clicked entry stays highlighted there.
            self._clicked_item = item
            self.scroll_to_section(anchor)
            self._set_current_item(item)

    def _highlight_current_section(self):
        """Highlight the last heading at or above the top of the view."""
        if not self._sections:
            return
        scroll_bar = self.browser.verticalScrollBar()
        if self._clicked_item is not None and scroll_bar.value() >= scroll_bar.maximum():
            self._set_current_item(self._clicked_item)
            return
        self._clicked_item = None
        layout = self.browser.document().documentLayout()
        threshold = self.browser.verticalScrollBar().value() + HELP_SECTION_GAP + 2
        current = None
        for block, item in self._sections:
            if layout.blockBoundingRect(block).top() > threshold:
                break
            current = item
        self._set_current_item(current)

    def _set_current_item(self, item):
        blocked = self.contents.blockSignals(True)
        if item is None:
            self.contents.clearSelection()
            self.contents.setCurrentItem(None)
        else:
            self.contents.setCurrentItem(item)
            self.contents.scrollToItem(item)
        self.contents.blockSignals(blocked)

    def _add_spacing(self):
        """Space the guide out so its sections stand apart; Qt's Markdown layout is otherwise very compact."""
        document = self.browser.document()
        palette = self.browser.palette()
        base, text = palette.base().color(), palette.text().color()

        def shade(amount):
            return QColor(*(round(a * (1 - amount) + b * amount) for a, b in zip(base.getRgb()[:3], text.getRgb()[:3])))

        link_colour = QColor(HELP_LINK_COLOUR)
        block = document.begin()
        while block.isValid():
            level = block.blockFormat().headingLevel()
            block_format = QTextBlockFormat()
            if level == 1:
                block_format.setBottomMargin(14)
            elif level == 2:
                # Each main section starts well clear of the section before it.
                block_format.setTopMargin(34)
                block_format.setBottomMargin(12)
            elif level >= 3:
                block_format.setTopMargin(22)
                block_format.setBottomMargin(8)
            elif block.textList() is not None:
                block_format.setBottomMargin(4)
            elif block.text().strip() and not QTextCursor(block).currentTable():
                block_format.setBottomMargin(10)
            if level or block.text().strip():
                QTextCursor(block).mergeBlockFormat(block_format)
            fragment_iter = block.begin()
            while not fragment_iter.atEnd():
                fragment = fragment_iter.fragment()
                if fragment.isValid() and fragment.charFormat().anchorHref():
                    cursor = QTextCursor(document)
                    cursor.setPosition(fragment.position())
                    cursor.setPosition(fragment.position() + fragment.length(), QTextCursor.KeepAnchor)
                    link_format = fragment.charFormat()
                    link_format.setForeground(link_colour)
                    link_format.setFontUnderline(True)
                    cursor.mergeCharFormat(link_format)
                fragment_iter += 1
            block = block.next()

        for frame in document.rootFrame().childFrames():
            if isinstance(frame, QTextTable):
                table_format = frame.format()
                table_format.setCellPadding(6)
                table_format.setCellSpacing(0)
                table_format.setBorderCollapse(True)
                table_format.setBorder(1)
                table_format.setBorderBrush(shade(0.25))
                table_format.setTopMargin(4)
                table_format.setBottomMargin(14)
                table_format.setWidth(QTextLength(QTextLength.PercentageLength, 100))
                frame.setFormat(table_format)
                rule = shade(0.18)
                for row in range(frame.rows()):
                    for column in range(frame.columns()):
                        cell = frame.cellAt(row, column)
                        cell_format = cell.format().toTableCellFormat()
                        # A line under each row.
                        cell_format.setBottomBorder(1)
                        cell_format.setBottomBorderBrush(rule)
                        cell_format.setBottomBorderStyle(QTextFrameFormat.BorderStyle_Solid)
                        cell.setFormat(cell_format)

    def scroll_to_section(self, anchor):
        """Scroll to a heading, leaving a gap above it rather than putting it hard against the top."""
        self.browser.scrollToAnchor(anchor)
        scroll_bar = self.browser.verticalScrollBar()
        if scroll_bar.value() < scroll_bar.maximum():  # At the end of the guide there is nothing more to adjust.
            scroll_bar.setValue(max(0, scroll_bar.value() - HELP_SECTION_GAP))

    def _open_link(self, url):
        if url.scheme() in ("", "file") and url.hasFragment() and not url.path().strip("/"):
            self.scroll_to_section(url.fragment())
        elif url.scheme() in ("http", "https", "mailto"):
            QDesktopServices.openUrl(url)


class MainWindow(QMainWindow):
    """The main window containing the analysis workflow."""

    def __init__(self):
        """Build the workflow tabs and initialise application state."""
        super().__init__()
        self.setWindowTitle("Paper Conservation Analysis")
        
        # Set window icon with transparency support
        icon_path = get_icon_path()
        if icon_path:
            icon = QIcon(str(icon_path))
            self.setWindowIcon(icon)
        
        self.setMinimumSize(0, 0)
        self.resize(1200, 800)

        # The scientific workflow assumes the images are already aligned and cropped
        # before they are opened in this app.
        self.images = {}  # {image_id: image_data_colour} for the loaded images only
        self.analysis_options = analysis_options()
        self.analysis_mode = AnalysisMode.COLOR_IMAGES  # Current analysis mode
        self.current_alignment_view = None
        self.alignment_display_mode = "original"
        self.mask_overlay_colour = QColor("blue")
        self.mask_mode = "luminance"
        self._loading_thread = None
        self._close_after_loading = False
        self._mask_batch = None
        self._mask_thread = None
        self._close_after_mask_batch = False
        self._analysis_thread = None
        self._close_after_analysis = False
        self._heatmap_export_thread = None
        self._close_after_heatmap_export = False
        self._analysis_result = None
        self._analysis_table = []
        self._analysis_image_rows = []
        self._analysis_time = None
        self._progress_thread = None
        self._progress_cancel = None
        self._alignment_tab_visited = False
        self._alignment_reviewed = False
        self._analysis_snapshot = None
        self._mask_revision = 0
        self._analysis_mask_revision = 0
        # Bumped when an analysis input that is not an option changes (e.g. a loaded image's Invert Y).
        self._input_revision = 0
        self._analysis_input_revision = 0
        self._analysis_started_input_revision = 0
        self._analysis_table_columns = TABLE_COLUMNS
        self.heatmaps = {}
        self.heatmap_channels = {}
        self.heatmap_masks = None
        self.current_heatmap = None
        self._heatmap_options = copy(self.analysis_options)
        
        # New dynamic image selection model
        self.loaded_images = {}  # {image_id: {"path": str, "pixmap": QPixmap, "is_before": bool, "is_after": bool}}
        self.load_image_cards = {}  # {image_id: ImageCardWidget}
        self._pending_ids = []
        self.mask_image_cards = {}  # {image_id: mask card widget}
        self.next_image_id = 0  # Counter for generating unique IDs

        self.tab_widget = QTabWidget()
        original_tab_bar = self.tab_widget.tabBar()
        tab_bar = AnalysisTabBar()
        tab_bar.setObjectName(original_tab_bar.objectName())
        tab_bar.setDrawBase(original_tab_bar.drawBase())
        self.tab_widget.setTabBar(tab_bar)
        self.tab_widget.setStyleSheet(
            "QTabBar::tab:disabled { color: #808080; }"
        )

        self.help_window = None
        self.readme_window = None

        # Create central widget with tab widget and unified progress bar at bottom
        central_widget = QWidget()
        central_layout = QVBoxLayout(central_widget)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.tab_widget, 1)
        
        # Add unified progress bar and status at the bottom
        bottom_widget = QWidget()
        bottom_layout = QHBoxLayout(bottom_widget)
        bottom_layout.setContentsMargins(5, 3, 5, 3)
        bottom_layout.setSpacing(10)
        self.loaded_count_label = QLabel("Before: 0 | After: 0")
        bottom_layout.addWidget(self.loaded_count_label)
        bottom_layout.addStretch(1)
        
        self.unified_progress_label = QLabel("")
        self.unified_progress_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.unified_progress_label.setMinimumWidth(300)
        bottom_layout.addWidget(self.unified_progress_label)
        
        self.unified_progress_bar = QProgressBar()
        self.unified_progress_bar.setRange(0, 100)
        self.unified_progress_bar.setValue(0)
        self.unified_progress_bar.setFixedWidth(250)
        bottom_layout.addWidget(self.unified_progress_bar)
        self.unified_progress_bar.hide()

        self.cancel_progress_button = QPushButton("✕")
        self.cancel_progress_button.setToolTip("Cancel the current process")
        self.cancel_progress_button.setFlat(True)
        self.cancel_progress_button.setFixedSize(24, 24)
        self.cancel_progress_button.setStyleSheet(
            "QPushButton { border: none; background: transparent; color: #b3261e; "
            "font-size: 16px; font-weight: bold; }"
            "QPushButton:hover:enabled { color: #c83d34; }"
            "QPushButton:disabled { color: #808080; }"
        )
        self.cancel_progress_button.clicked.connect(self._cancel_progress)
        self.cancel_progress_button.setEnabled(False)
        bottom_layout.addWidget(self.cancel_progress_button)
        self.cancel_progress_button.hide()

        bottom_widget.setFixedHeight(30)
        central_layout.addWidget(bottom_widget)
        self.setCentralWidget(central_widget)

        self.load_tab = self._create_load_tab()
        self.mask_tab = self._create_mask_tab()
        self.check_alignment_tab = self._create_check_alignment_tab()
        self.analysis_options_tab = self._create_analysis_options_tab()
        self.image_results_tab = self._create_image_results_tab()

        self.tab_widget.addTab(self.load_tab, "Load images")
        self.tab_widget.addTab(self.mask_tab, "Mask")
        self.tab_widget.addTab(self.check_alignment_tab, "Align")
        self.tab_widget.addTab(self.analysis_options_tab, "Analysis")
        self.tab_widget.addTab(self.image_results_tab, "Heatmap")
        self._tab_status_indicators = {}
        for index in range(self.tab_widget.count()):
            indicator = TabStatusIndicator()
            self.tab_widget.tabBar().setTabButton(index, QTabBar.LeftSide, indicator)
            self._tab_status_indicators[self.tab_widget.widget(index)] = indicator
        self.tab_widget.currentChanged.connect(self._on_tab_changed)

        self._base_tab_tooltips = dict((
            (self.load_tab, "Select, preview, and load images."),
            (self.mask_tab, "Generate paper and ink masks."),
            (self.check_alignment_tab, "Inspect image alignment."),
            (self.analysis_options_tab, "Configure and run analysis, and view the data report."),
            (self.image_results_tab, "View per-pixel comparison heatmaps."),
        ))
        for tab, tooltip in self._base_tab_tooltips.items():
            self.tab_widget.setTabToolTip(self.tab_widget.indexOf(tab), tooltip)

        for index in range(1, self.tab_widget.count()):
            self._set_tab_content_enabled(self.tab_widget.widget(index), False)

        self._base_control_tooltips = {
            widget: widget.toolTip()
            for tab in self._base_tab_tooltips
            for widget in tab.findChildren(QWidget)
            if widget.toolTip()
        }
        for checkbox in self.analysis_settings_group.findChildren(QCheckBox):
            checkbox.toggled.connect(self._refresh_tab_statuses)
        for line_edit in self.analysis_settings_group.findChildren(QLineEdit):
            line_edit.editingFinished.connect(self._refresh_tab_statuses)
        for slider in self.analysis_settings_group.findChildren(QSlider):
            slider.valueChanged.connect(self._refresh_tab_statuses)
        self.alignment_checkbox.toggled.connect(self._refresh_tab_statuses)
        self._refresh_disabled_tooltips()
        self._refresh_preview_box_sizes()

    def _make_help_button(self):
        """Create the Help button shown at the right of each tab's action bar."""
        button = QToolButton()
        button.setObjectName("helpButton")
        button.setText("Help")
        button.setAutoRaise(True)
        button.setCursor(Qt.PointingHandCursor)
        # Never take keyboard focus: Qt would otherwise move focus here when switching tabs.
        button.setFocusPolicy(Qt.NoFocus)
        button.setToolTip("Help for this tab")
        button.setAccessibleName("Help")
        button.setProperty("docSymbol", True)  # Styled by _action_bar_style, reapplied on light/dark theme changes.
        button.clicked.connect(lambda: self._show_help(self._help_section_for_tab(self.tab_widget.currentWidget())))
        return button

    def _make_readme_button(self):
        """Create the About button, beside the Help button, that opens the README."""
        button = QToolButton()
        button.setObjectName("readmeButton")
        button.setText("About")
        button.setAutoRaise(True)
        button.setCursor(Qt.PointingHandCursor)
        button.setFocusPolicy(Qt.NoFocus)  # As for the Help button.
        button.setToolTip("About this app (README)")
        button.setAccessibleName("About")
        button.setProperty("docSymbol", True)
        button.clicked.connect(self._show_readme)
        return button

    def _help_section_for_tab(self, tab):
        """The docs/help.md heading anchor that describes a tab (anchors follow GitHub's heading style)."""
        return {
            self.load_tab: "1-load-images",
            self.mask_tab: "2-mask",
            self.check_alignment_tab: "3-align",
            self.analysis_options_tab: "4-analysis",
            self.image_results_tab: "5-heatmap",
        }.get(tab)

    def _show_help(self, section=None):
        """Open the help guide at a section, or bring it to the front if it is already open."""
        if self.help_window is None:
            self.help_window = self._make_document_window(get_help_path, HELP_ONLINE_URL, HELP_DEFAULT_TITLE)
        self._open_document_window(self.help_window)
        if section:
            # Wait until the window has its final size, so the heading lands at the top of the view.
            QTimer.singleShot(0, lambda: self.help_window.scroll_to_section(section))

    def _show_readme(self):
        """Open the README, or bring it to the front if it is already open."""
        if self.readme_window is None:
            self.readme_window = self._make_document_window(get_readme_path, README_ONLINE_URL, README_DEFAULT_TITLE)
        self._open_document_window(self.readme_window)

    def _make_document_window(self, path_getter, online_url, default_title):
        window = HelpWindow(self, path_getter, online_url, default_title)
        icon_path = get_icon_path()
        if icon_path:
            window.setWindowIcon(QIcon(str(icon_path)))
        return window

    @staticmethod
    def _open_document_window(window):
        window.load()
        window.show()
        window.raise_()
        window.activateWindow()
        # Headings only have positions once the window is shown, so set the contents highlight then.
        QTimer.singleShot(0, window._highlight_current_section)

    def _begin_progress(self, thread, cancel, text):
        """Display and enable cancellation for the most recently started process."""
        self._progress_thread = thread
        self._progress_cancel = cancel
        self.unified_progress_bar.setValue(0)
        self.unified_progress_label.setText(text)
        self.cancel_progress_button.setEnabled(True)
        self.unified_progress_bar.show()
        self.cancel_progress_button.show()

    def _cancel_progress(self):
        """Request cancellation of the process currently displayed."""
        if self._progress_cancel is not None:
            self.cancel_progress_button.setEnabled(False)
            self._progress_cancel()

    def _finish_progress(self, thread):
        """Hide progress controls when the displayed process has finished."""
        if self._progress_thread is thread:
            self._progress_cancel = None
            self.cancel_progress_button.setEnabled(False)
            self.cancel_progress_button.hide()
            self.unified_progress_bar.hide()

    def _set_tab_content_enabled(self, tab, enabled, suspended=False):
        """Enable a tab's contents without disabling its navigation header or its settings scroll bars.

        A suspended tab is only disabled while a task runs, so its status is shown greyed rather than unavailable.
        """
        suspended = suspended and not enabled and self._tab_content_enabled(tab)
        tab.setProperty("contentEnabled", enabled)
        tab.setProperty("contentSuspended", suspended)
        self._apply_content_enabled(tab, enabled)
        if enabled and tab is self.check_alignment_tab and self.tab_widget.currentWidget() is tab:
            self._on_tab_changed(self.tab_widget.currentIndex())

    @staticmethod
    def _tab_content_enabled(tab):
        return tab.property("contentEnabled") is not False

    def _apply_content_enabled(self, widget, enabled):
        """Disable the widgets under a tab, leaving each settings scroll area itself live so it can still scroll."""
        for child in widget.children():
            if not isinstance(child, QWidget):
                continue
            if child.property("docSymbol"):
                continue  # Help and README are available on every tab, even before images are loaded.
            if child.objectName() == "workflowActionBar":
                self._apply_content_enabled(child, enabled)
            elif child.objectName() == "settingsScrollArea":
                child.widget().setEnabled(enabled)
            elif child.findChild(QScrollArea, "settingsScrollArea") is not None:
                self._apply_content_enabled(child, enabled)
            else:
                child.setEnabled(enabled)

    def _disabled_tab_reason(self, tab):
        """Describe why a workflow tab is unavailable."""
        if self._loading_thread is not None:
            return "image loading is in progress"
        if self._analysis_thread is not None:
            return "analysis is in progress"
        if tab is self.image_results_tab and self._tab_content_enabled(self.mask_tab):
            return "analysis must be completed first"
        return "images must be loaded first"

    def _disabled_control_reason(self, widget):
        """Describe the current prerequisite for a disabled control."""
        if hasattr(self, 'auto_align_button') and widget is self.auto_align_button:
            return "automatic alignment is not yet available"
        if hasattr(self, "export_csv_button") and widget is self.export_csv_button:
            return "run analysis to create a report"
        if hasattr(self, "export_points_button") and widget is self.export_points_button:
            return "add a point on the heatmap first" if self.heatmaps else "run per-pixel analysis first"
        if hasattr(self, "export_heatmaps_button") and widget is self.export_heatmaps_button:
            return "heatmap export is in progress" if self._heatmap_export_thread else "run per-pixel analysis first"
        if self._loading_thread is not None:
            return "image loading is in progress"
        if self._analysis_thread is not None:
            return "analysis is in progress"

        # Check for alignment and card widgets (old system compatibility)
        for tab in self._base_tab_tooltips:
            if tab.isAncestorOf(widget) and not self._tab_content_enabled(tab):
                return self._disabled_tab_reason(tab)

        if hasattr(self, 'load_images_button') and widget is self.load_images_button:
            return "select at least one image first"
        
        if hasattr(self, 'alignment_checkbox') and widget is self.alignment_checkbox:
            if len(self._active_image_keys()) < 2:
                return "comparison requires at least two images"
            return "images must have the same resolution"
        
        if hasattr(self, 'intersection_mask_checkbox') and widget is self.intersection_mask_checkbox:
            if len(self._active_image_keys()) < 2:
                return "comparison requires at least two images"
            if not self._images_have_identical_resolution():
                return "images must have the same resolution"
            return "enable Use masks in Analysis first"
        
        if hasattr(self, 'per_pixel_comparison_checkbox') and widget is self.per_pixel_comparison_checkbox:
            if not self._after_ids():
                return "comparison requires at least one after image"
            if not self._images_have_identical_resolution():
                return "images must have the same resolution"
            return "enable Combined mask or turn off Use masks"

        if hasattr(self, 'heatmap_group_checkboxes') and widget in self.heatmap_group_checkboxes.values():
            return "enable Per-pixel comparison first"
        
        if (self.analysis_mode == AnalysisMode.NORMAL_MAPS and self.mask_tab.isAncestorOf(widget)
                and self.use_mask_checkbox.isChecked() and widget not in self._mask_file_widgets()):
            return "mask generation is unavailable for normal maps; import masks instead"

        if (self.mask_tab.isAncestorOf(widget) or (hasattr(self, 'use_masks_checkbox') and widget is self.use_masks_checkbox)) and hasattr(self, 'use_mask_checkbox') and not self.use_mask_checkbox.isChecked():
            return "enable Use mask on the Mask tab first"
        
        if hasattr(self, 'mask_threshold_slider') and widget is self.mask_threshold_slider:
            return "select Luminance mask generation"
        
        if hasattr(self, 'reference_weight_slider') and widget in (
            self.reference_weight_slider,
            self.change_all_paper_button if hasattr(self, 'change_all_paper_button') else None,
            self.change_all_ink_button if hasattr(self, 'change_all_ink_button') else None,
        ):
            if widget is not None:
                return "select Reference colour mask generation"
        
        if hasattr(self, 'paper_colour_buttons'):
            if widget in self.paper_colour_buttons.values() or widget in self.ink_colour_buttons.values():
                return "select Reference colour mask generation"
        
        if hasattr(self, 'heatmap_grid_slider_x') and widget in (self.heatmap_grid_slider_x if hasattr(self, 'heatmap_grid_slider_x') else None, 
                                                                    self.heatmap_grid_slider_y if hasattr(self, 'heatmap_grid_slider_y') else None):
            if widget is not None:
                return "enable Per-pixel comparison first"
        
        return "unavailable"

    def _refresh_tab_statuses(self, *_args):
        """Describe workflow progress without implying that alignment was verified."""
        if not hasattr(self, "_base_tab_tooltips"):
            return

        selected = {
            image_id for image_id, data in self.loaded_images.items()
            if data["is_before"] or data["is_after"]
        }
        keys = self._active_image_keys()
        stale = self._analysis_snapshot is not None and (
            self._analysis_snapshot != self.analysis_options.to_dict()
            or self._analysis_input_revision != self._input_revision
            or (self._analysis_snapshot["use_masks"]
                and self._analysis_mask_revision != self._mask_revision)
        )

        statuses = {}
        suspended = {tab: bool(tab.property("contentSuspended")) for tab in self._base_tab_tooltips}
        if self._loading_thread is not None:
            statuses[self.load_tab] = ("in_progress", "In progress: adding or loading images")
        elif not self._tab_content_enabled(self.load_tab) and not suspended[self.load_tab]:
            statuses[self.load_tab] = ("unavailable", "Unavailable: " + self._disabled_tab_reason(self.load_tab))
        elif self._before_ids() and selected.issubset(self.images):
            statuses[self.load_tab] = ("complete", "Complete: selected images are loaded")
        else:
            statuses[self.load_tab] = ("incomplete", "Incomplete: load a before image and any other selected images")

        for tab in (self.mask_tab, self.check_alignment_tab, self.analysis_options_tab, self.image_results_tab):
            if tab is self.mask_tab and self._mask_thread is not None:
                statuses[tab] = ("in_progress", "In progress: processing masks")
            elif tab is self.analysis_options_tab and self._analysis_thread is not None:
                statuses[tab] = ("in_progress", "In progress: running analysis")
            elif (tab is self.image_results_tab and self._analysis_thread is not None
                  and self._analysis_thread.options.per_pixel_comparison):
                statuses[tab] = ("in_progress", "In progress: generating heatmaps")
            elif not self._tab_content_enabled(tab) and not suspended[tab]:
                statuses[tab] = ("unavailable", "Unavailable: " + self._disabled_tab_reason(tab))
            elif tab is self.mask_tab:
                if not self.use_mask_checkbox.isChecked():
                    statuses[tab] = ("skipped", "Skipped: masks are not enabled")
                elif all(
                    self.images[key].masks_exists.get("paper") and self.images[key].masks_exists.get("ink")
                    for key in keys
                ):
                    statuses[tab] = ("complete", "Complete: paper and ink masks are prepared for all loaded images")
                else:
                    statuses[tab] = ("incomplete", "Incomplete: prepare masks for all loaded images")
            elif tab is self.check_alignment_tab:
                if len(keys) < 2:
                    statuses[tab] = ("skipped", "Skipped: alignment comparison needs at least two images")
                elif self._alignment_reviewed:
                    statuses[tab] = ("complete", "Viewed: alignment has not been automatically verified")
                else:
                    statuses[tab] = ("incomplete", "Incomplete: view the alignment preview")
            elif tab is self.analysis_options_tab:
                if self._analysis_snapshot is None:
                    statuses[tab] = ("incomplete", "Incomplete: analysis has not been run")
                elif stale:
                    statuses[tab] = ("out_of_date", "Out of date: run analysis again after changes")
                else:
                    statuses[tab] = ("complete", "Complete: analysis has been run")
            elif stale:
                statuses[tab] = ("out_of_date", "Out of date: run analysis again after changes")
            elif self.heatmaps:
                statuses[tab] = ("complete", "Complete: heatmaps are available")
            else:
                statuses[tab] = ("skipped", "Skipped: no per-pixel heatmaps were produced")

        for tab, (state, status) in statuses.items():
            index = self.tab_widget.indexOf(tab)
            greyed = suspended[tab] and not state == "in_progress"
            self._tab_status_indicators[tab].set_status(state, status, greyed)
            self.tab_widget.setTabToolTip(index, f"{self._base_tab_tooltips[tab]} Status: {status}.")

    def _refresh_disabled_tooltips(self):
        """Append or remove disabled-state explanations on controls and tabs."""
        if not hasattr(self, "_base_control_tooltips"):
            return
        self._refresh_tab_statuses()
        for widget, tooltip in self._base_control_tooltips.items():
            if not widget.isEnabled():
                tooltip = f"{tooltip} ({self._disabled_control_reason(widget)})"
            widget.setToolTip(tooltip)

    def resizeEvent(self, event):
        """Resize preview boxes when the main window changes size."""
        super().resizeEvent(event)
        self._refresh_preview_box_sizes()

    def closeEvent(self, event):
        """Defer closing until any loading or analysis worker has finished."""
        if self._loading_thread is not None:
            self._close_after_loading = True
            if self._progress_thread is self._loading_thread:
                self.unified_progress_label.setText("Loading is finishing; the window will close when it is done.")
            event.ignore()
            return
        if self._analysis_thread is not None:
            self._close_after_analysis = True
            if self._progress_thread is self._analysis_thread:
                self.unified_progress_label.setText("Analysis is finishing; the window will close when it is done.")
            event.ignore()
            return
        if self._mask_thread is not None:
            self._close_after_mask_batch = True
            self._mask_thread.cancel_requested.set()
            if self._progress_thread is self._mask_thread:
                self.unified_progress_label.setText("Mask processing is finishing; the window will close when it is done.")
            self.mask_progress_label.setText("Mask processing is finishing; the window will close when it is done.")
            event.ignore()
            return
        if self._heatmap_export_thread is not None:
            self._close_after_heatmap_export = True
            self._heatmap_export_thread.cancel_requested.set()
            if self._progress_thread is self._heatmap_export_thread:
                self.unified_progress_label.setText("Heatmap export is finishing; the window will close when it is done.")
            event.ignore()
            return
        super().closeEvent(event)

    def _refresh_preview_box_sizes(self):
        """Keep the mask preview cards and the alignment viewer scaled by the current window size, without forcing fixed internal viewport dimensions."""
        available_width = max(240, self.width() - 180)
        thumb_width = max(180, min(360, int(available_width / 3)))
        available_height = max(180, self.height() - 300)
        thumb_height = max(90, min(int(thumb_width * 0.55), available_height))

        if hasattr(self, "alignment_preview"):
            self.alignment_preview.setMinimumSize(200, 120)

        if hasattr(self, "mask_original_labels"):
            for label in self.mask_original_labels.values():
                if not label._base_pixmap.isNull():
                    label._apply_fit_zoom()
                    label._refresh_zoomed_pixmap()

    def _preview_from_array(self, label: QLabel, image):
        """Convert an image array into a Qt pixmap for display in the app."""
        array = np.asarray(image, dtype=np.float32)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=-1)
        if array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)

        if array.size == 0:
            label.setText("No image")
            label.setPixmap(QPixmap())
            return

        # Most image loaders in this project provide values in the 0..1 range.
        array = np.clip(array, 0.0, 1.0)
        rgb = (array * 255.0).astype("uint8")
        rgb = np.ascontiguousarray(rgb)
        h, w, ch = rgb.shape
        qimage = QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage.copy())

        if isinstance(label, ZoomableLabel):
            label.setPixmap(pixmap, preserve_zoom=True)
            return

        viewport = label.size()
        if viewport.width() <= 0 or viewport.height() <= 0:
            label.setPixmap(pixmap)
            return

        fit_pixmap = QPixmap(viewport)
        fit_pixmap.fill(label.palette().color(label.backgroundRole()))
        scaled = pixmap.scaled(viewport, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        offset_x = max(0, (viewport.width() - scaled.width()) // 2)
        offset_y = max(0, (viewport.height() - scaled.height()) // 2)
        painter = QPainter(fit_pixmap)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawPixmap(offset_x, offset_y, scaled)
        painter.end()
        label.setPixmap(fit_pixmap)

    def _display_mask_preview(self, label: QLabel, mask_array=None, border_mask=None, paper_mask=None, ink_mask=None):
        """Render paper, ink, overlapping, and excluded mask pixels."""
        if paper_mask is not None and ink_mask is not None:
            rendered = mask_to_colour_image(paper_mask, ink_mask)
            h, w = rendered.shape[:2]
        else:
            if mask_array is None:
                label.setText("No mask")
                label.setPixmap(QPixmap())
                return

            mask = _as_bool_mask(mask_array)
            if border_mask is None:
                border_mask = mask ^ binary_erosion(mask, iterations=1)
            else:
                border_mask = _as_bool_mask(border_mask)

            h, w = mask.shape
            rendered = np.zeros((h, w, 3), dtype=np.uint8)
            rendered[mask] = [255, 255, 255]
            rendered[border_mask] = [255, 0, 0]

        qimage = QImage(rendered.data, w, h, w * 3, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage.copy())

        if isinstance(label, ZoomableLabel):
            label.setPixmap(pixmap, preserve_zoom=True)
            return

        viewport = label.size()
        if viewport.width() <= 0 or viewport.height() <= 0:
            label.setPixmap(pixmap)
            return

        fit_pixmap = QPixmap(viewport)
        fit_pixmap.fill(label.palette().color(label.backgroundRole()))
        scaled = pixmap.scaled(viewport, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        offset_x = max(0, (viewport.width() - scaled.width()) // 2)
        offset_y = max(0, (viewport.height() - scaled.height()) // 2)
        painter = QPainter(fit_pixmap)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawPixmap(offset_x, offset_y, scaled)
        painter.end()
        label.setPixmap(fit_pixmap)

    def _format_file_size(self, size_bytes: int) -> str:
        """Convert byte counts into a readable value suitable for display in the UI."""
        units = ["B", "KB", "MB", "GB"]
        value = float(size_bytes)
        unit_index = 0
        while value >= 1024 and unit_index < len(units) - 1:
            value /= 1024.0
            unit_index += 1

        if unit_index == 0:
            return f"{int(value)} {units[unit_index]}"
        return f"{value:.1f} {units[unit_index]}"

    def _image_file_details(self, path: str) -> str:
        """Return a short metadata summary for an image file."""
        if not path:
            return "No image details"

        try:
            file_path = Path(path)
            file_size = file_path.stat().st_size
            with Image.open(file_path) as image:
                width, height = image.size
                bits = getattr(image, "bits", None)
                if bits is None:
                    bits = {"1": 1, "I": 32, "F": 32}.get(image.mode, 16 if image.mode.startswith("I;16") else 8)
                format_name = (image.format or file_path.suffix.lstrip(".") or "unknown").lower()
                return f"{width} × {height}px • {bits}-bit • {format_name} • {self._format_file_size(file_size)}"
        except Exception:
            suffix = Path(path).suffix.lstrip(".").lower() or "unknown"
            size = Path(path).stat().st_size if Path(path).exists() else 0
            return f"Unknown size • {suffix} • {self._format_file_size(size)}"

    def _set_preview_text(self, label: QLabel, text: str):
        """Replace a preview pixmap with text."""
        label.setText(text)
        label.setPixmap(QPixmap())

    def _contrast_text_colour(self, colour: QColor) -> str:
        """Return black or white based on the luminance of a QColor."""
        red, green, blue = colour.getRgb()[:3]
        luminance = (0.2126 * red + 0.7152 * green + 0.0722 * blue) / 255.0
        return "#000000" if luminance > 0.55 else "#ffffff"

    def _apply_button_colour(self, button: QPushButton, colour: QColor):
        """Set a button background colour while keeping the text readable."""
        button.setStyleSheet(
            f"background-color: {colour.name()}; color: {self._contrast_text_colour(colour)}; "
            "border: 1px solid #555;"
        )

    def _update_overlay_button_style(self):
        """Display the current overlay colour on the check-alignment button."""
        if hasattr(self, "overlay_button"):
            self._apply_button_colour(self.overlay_button, self.mask_overlay_colour)
            self.overlay_button.setText(f" Mask overlay colour: {self.mask_overlay_colour.name()} ")

    def _ensure_image_loaded_for_key(self, key: str):
        """Check that the image was explicitly loaded for analysis."""
        image_data = self.images.get(key)
        return image_data is not None and image_data.pixels.get("rgb") is not None

    def _flagged_ids(self, flag: str, other: str):
        """Return the loaded image ids with `flag` set (and `other` clear), in grid order."""
        return [
            image_id for image_id in self._ordered_ids(self.images)
            if self.loaded_images.get(image_id, {}).get(flag) and not self.loaded_images[image_id].get(other)
        ]

    def _before_ids(self):
        """Return the loaded before images in load-tab order."""
        return [
            image_id for image_id in self._ordered_ids(self.images)
            if self.loaded_images.get(image_id, {}).get("is_before")
        ]

    def _after_ids(self):
        """Return the loaded after images in load-tab order."""
        return self._flagged_ids("is_after", "is_before")

    def _active_image_keys(self):
        """Return every loaded image: all before images, then all after images."""
        return self._before_ids() + self._after_ids()

    def _image_label(self, key):
        """Describe an image as, for example, "Before 2 (name.png)"."""
        image_data = self.images.get(key)
        name = Path(image_data.file_path).name if image_data is not None else str(key)
        for kind, ids in (("Before", self._before_ids()), ("After", self._after_ids())):
            if key in ids:
                return f"{kind} {ids.index(key) + 1} ({name})"
        return name

    def _apply_image_mode_ui(self):
        """Update the analysis text and options after the set of loaded images has changed."""
        comparison = bool(self._after_ids())
        mean_single_text = (
            "Mean surface statistics" if self.analysis_mode == AnalysisMode.NORMAL_MAPS else "Mean colour statistics"
        )
        for widget, single_text, comparison_text in (
            (self.rgb_comparison_checkbox, "sRGB analysis", "sRGB comparison"),
            (self.lab_comparison_checkbox, "CEILAB analysis", "CEILAB comparison"),
            (self.mean_comparison_checkbox, mean_single_text, "Mean comparison"),
        ):
            widget.setText(comparison_text if comparison else single_text)
        self._update_alignment_mode_availability()
        self._refresh_disabled_tooltips()

    def _invalidate_analysis(self):
        """Disable everything downstream of image loading until a complete set is loaded."""
        self.analyze_button.setEnabled(False)
        self.report.clear()
        self._analysis_result = None
        self._set_heatmap_results({}, None)
        for tab in (self.mask_tab, self.check_alignment_tab, self.analysis_options_tab, self.image_results_tab):
            self._set_tab_content_enabled(tab, False)
        self._refresh_disabled_tooltips()

    def _refresh_card_loaded_state(self):
        """Show the green border on cards whose images are currently loaded."""
        for image_id, card in self.load_image_cards.items():
            card.set_loaded(image_id in self.images)

    def _ordered_ids(self, image_ids):
        """Return the given image ids in the order their cards appear in the grid."""
        wanted = set(image_ids)
        return [card.image_id for card in self.image_cards_area.cards() if card.image_id in wanted]

    def _discard_image(self, image_id):
        """Drop one loaded image and its mask card; the other images keep their data."""
        self.images.pop(image_id, None)
        self._remove_mask_card(image_id)

    def _publish_loaded_state(self):
        """Refresh every tab from the loaded images; the downstream tabs unlock once a before image is loaded."""
        self._alignment_reviewed = False
        self._analysis_snapshot = None
        for image_id in list(self.images):
            data = self.loaded_images.get(image_id)
            if data is None or not (data["is_before"] or data["is_after"]):
                self._discard_image(image_id)
        self._refresh_card_loaded_state()
        self._update_load_tab_state()
        if self._loading_thread is not None:
            return
        self._update_reference_colour_buttons()
        self._sync_mask_cards()
        self._rebuild_alignment_buttons()
        self.report.clear()
        self._analysis_result = None
        self._set_heatmap_results({}, None)
        for tab in (self.image_results_tab,):
            self._set_tab_content_enabled(tab, False)
        if not self._images_ready():
            self._invalidate_analysis()
            self._display_alignment_image()
            return
        self._apply_image_mode_ui()
        self._update_mask_file_controls()
        self._update_alignment_mode_availability()
        self._display_alignment_image()
        self.status_label.setText("Images loaded. Run the analysis to create a report.")
        self.analyze_button.setEnabled(True)
        for tab in (self.mask_tab, self.check_alignment_tab, self.analysis_options_tab):
            self._set_tab_content_enabled(tab, True)
        self._refresh_disabled_tooltips()

    def _unload_card(self, image_id):
        """Unload an image (for example when it is removed or unticked); the others keep their data."""
        if image_id in self.images:
            self._discard_image(image_id)
            self._publish_loaded_state()

    def _unload_all_images(self):
        """Unload all loaded images (for example when switching analysis modes)."""
        # Get list of image IDs currently loaded
        loaded_ids = list(self.images.keys())
        for image_id in loaded_ids:
            self._discard_image(image_id)
        # Update UI state
        self._publish_loaded_state()

    def _on_card_move_requested(self, image_id, step):
        """Move a card left or right in the grid and re-order the loaded images to match, without reloading."""
        if self._loading_thread is not None or not self.image_cards_area.move_card(self.load_image_cards[image_id], step):
            return
        self._publish_loaded_state()

    def _on_card_load_requested(self, image_id):
        """Load one image, keeping any other images that are already loaded."""
        if self._loading_thread is not None or image_id in self.images:
            return
        self._start_loading([image_id], f"Loading {Path(self.loaded_images[image_id]['path']).name}...")

    def _load_selected_images(self):
        """Start loading every ticked before/after image that is not already loaded."""
        if self._loading_thread is not None:
            return

        ordered = self._ordered_ids(self.loaded_images)
        selected = [i for i in ordered if self.loaded_images[i]["is_before"] or self.loaded_images[i]["is_after"]]
        if not any(self.loaded_images[i]["is_before"] for i in selected):
            QMessageBox.warning(self, "Invalid selection", "Select at least one before image before loading.")
            return
        pending = [i for i in selected if i not in self.images]
        if not pending:
            QMessageBox.information(self, "Load images", "All selected images are already loaded.")
            return
        self._start_loading(pending, "Loading images...")

    def _start_loading(self, image_ids, status_text):
        """Load the given images on a worker thread; they are published when loading finishes."""
        self._pending_ids = list(image_ids)
        paths = {image_id: self.loaded_images[image_id]["path"] for image_id in self._pending_ids}

        for index in range(1, self.tab_widget.count()):
            self._set_tab_content_enabled(self.tab_widget.widget(index), False, suspended=True)
        self._lock_load_controls()

        default_colours = image_data_colour("default").reference_colours
        reference_colours = {key: dict(default_colours) for key in paths}
        self._loading_thread = ImageLoadingThread(paths, reference_colours, self)
        self._begin_progress(self._loading_thread, self.cancel_loading, status_text)
        self._loading_thread.progress.connect(self._load_progress)
        self._loading_thread.finished.connect(self._load_finished)
        self._loading_thread.start()
        self._refresh_disabled_tooltips()

    def _lock_load_controls(self):
        """Grey out the load tab while a background task runs."""
        self.upload_button.setEnabled(False)
        self.remove_unselected_button.setEnabled(False)
        self.remove_unloaded_button.setEnabled(False)
        self.load_images_button.setEnabled(False)
        for card in self.load_image_cards.values():
            card.load_button.setEnabled(False)
            card.left_button.setEnabled(False)
            card.right_button.setEnabled(False)
            card.before_checkbox.setEnabled(False)
            card.after_checkbox.setEnabled(False)
            card.remove_button.setEnabled(False)

    def _file_name_for(self, image_id):
        """Return the file name of an uploaded image for status messages."""
        data = self.loaded_images.get(image_id)
        return Path(data["path"]).name if data else str(image_id)


    def cancel_loading(self):
        """Request cooperative cancellation of the current image load."""
        if self._loading_thread is None:
            return
        self._loading_thread.cancel_requested.set()
        if self._progress_thread is self._loading_thread:
            self.cancel_progress_button.setEnabled(False)
            self.unified_progress_label.setText("Cancelling image loading...")
        self._refresh_disabled_tooltips()

    @Slot(int, int, str, str)
    def _load_progress(self, current, total, key, description):
        """Display the current image and estimated midpoint progress."""
        if self._loading_thread is not None and self._loading_thread.cancel_requested.is_set():
            return
        suffix = " (closing when finished)" if self._close_after_loading else ""
        if self._progress_thread is self._loading_thread:
            self.unified_progress_bar.setValue(((2 * current - 1) * 100 + total) // (2 * total))
            self.unified_progress_label.setText(f"{description} ({current}/{total}).{suffix}")

    def _load_finished(self):
        """Publish successfully loaded images or restore controls after cancellation or failure."""
        thread = self._loading_thread
        self._loading_thread = None
        self.upload_button.setEnabled(True)
        self._update_load_tab_state()
        try:
            if thread.error is not None:
                if self._progress_thread is thread:
                    self.unified_progress_label.setText("Loading failed. Check the selected files and try again.")
                self._finish_progress(thread)
                QMessageBox.critical(
                    self, "Image loading failed", f"Unable to load {self._file_name_for(thread.current_key)}:\n{thread.error}"
                )
                self._restore_if_ready()
                return
            if thread.cancel_requested.is_set():
                if self._progress_thread is thread:
                    self.unified_progress_label.setText("Image loading cancelled.")
                self._restore_if_ready()
                return

            for image_id in self._pending_ids:
                data = self.loaded_images.get(image_id)
                image_data = thread.images.get(image_id)
                if image_data is None or data is None or not (data["is_before"] or data["is_after"]):
                    continue
                image_path = Path(image_data.file_path)
                image_data.invert_y = bool(data.get("invert_y", False))
                self.images[image_id] = image_data
                self._add_mask_card(
                    image_id,
                    QPixmap.fromImage(thread.previews[image_id]),
                    str(image_path.with_name(f"{image_path.stem}_mask.png")),
                )
            if self._progress_thread is thread:
                self.unified_progress_bar.setValue(100)
                self.unified_progress_label.setText("Image loading complete.")
            self._publish_loaded_state()
            if not self._images_ready():
                if self._progress_thread is thread:
                    self.unified_progress_label.setText("Image loaded. Load at least one before image to continue.")
                return
        finally:
            self._finish_progress(thread)
            self._refresh_disabled_tooltips()
            thread.deleteLater()
            if self._close_after_loading:
                self.close()

    def _images_ready(self):
        """Return whether at least one before image is loaded."""
        return any(self._ensure_image_loaded_for_key(key) for key in self._before_ids())

    def _restore_if_ready(self):
        """Re-enable downstream tabs after a failed or cancelled load if a before image is still loaded."""
        self._publish_loaded_state()

    def _split_tab(self, page):
        """Lay out a full-width action bar above settings and framed content."""
        page.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(0)
        action_bar = QFrame()
        action_bar.setObjectName("workflowActionBar")
        action_bar.setMinimumHeight(42)
        action_bar.setStyleSheet(self._action_bar_style())
        self._action_bars = getattr(self, "_action_bars", []) + [action_bar]
        bar_layout = QHBoxLayout(action_bar)
        bar_layout.setContentsMargins(9, 5, 9, 5)
        bar_layout.setSpacing(6)
        # The tab's own buttons go on the left; the help button stays at the right-hand end.
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)
        actions.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        bar_layout.addLayout(actions)
        bar_layout.addStretch(1)
        bar_layout.addWidget(self._make_readme_button())
        bar_layout.addWidget(self._make_help_button())
        page_layout.addWidget(action_bar)

        columns = QHBoxLayout()
        columns.setContentsMargins(9, 9, 9, 9)
        columns.setSpacing(9)
        page_layout.addLayout(columns, 1)
        settings = QWidget()
        settings.setFixedWidth(250)
        settings_layout = QVBoxLayout(settings)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setAlignment(Qt.AlignTop)
        content_frame = QFrame()
        content_frame.setObjectName("tabViewport")
        content_frame.setStyleSheet(
            "#tabViewport { background: palette(base); border: 1px solid palette(mid); border-radius: 6px; }"
        )
        content_layout = QVBoxLayout(content_frame)
        content_layout.setContentsMargins(10, 10, 10, 10)
        columns.addWidget(settings)
        columns.addWidget(content_frame, 1)
        self._tint_content_frame(content_layout)
        return settings_layout, actions, content_layout

    def changeEvent(self, event):
        """Re-resolve palette-dependent stylesheets when the system light/dark theme changes."""
        super().changeEvent(event)
        if event.type() in (QEvent.PaletteChange, QEvent.ApplicationPaletteChange, QEvent.ThemeChange):
            if not getattr(self, "_theme_refresh_pending", False):
                self._theme_refresh_pending = True
                QTimer.singleShot(100, self._refresh_theme)

    def _refresh_theme(self):
        try:
            self._apply_theme_refresh()
        finally:
            self._theme_refresh_pending = False

    def _apply_theme_refresh(self):
        for bar in getattr(self, "_action_bars", []):
            bar.setStyleSheet(self._action_bar_style())
        for frame in self.findChildren(QFrame, "tabViewport"):
            self._tint_content_frame(frame.layout())
        # Widgets under a stylesheet cache their palette, so re-apply every stylesheet.
        for widget in [self] + self.findChildren(QWidget):
            sheet = widget.styleSheet()
            if sheet:
                widget.setStyleSheet("")
                widget.setStyleSheet(sheet)
            widget.update()

    def _action_bar_style(self):
        palette = self.palette()
        button_colour = palette.button().color()
        highlight_colour = palette.highlight().color()
        window_colour = palette.window().color()
        text_colour = palette.windowText().color()

        def blend(base, overlay, amount):
            return QColor(*(
                round(a * (1 - amount) + b * amount)
                for a, b in zip(base.getRgb()[:3], overlay.getRgb()[:3])
            )).name()

        primary_background = blend(button_colour, highlight_colour, 0.4)
        primary_border = blend(button_colour, highlight_colour, 0.6)
        disabled_text = blend(window_colour, text_colour, 0.65)
        # The Help and About buttons are plain text with no button frame; they fade to grey on hover,
        # in light and dark themes.
        help_normal = text_colour.name()
        help_hover = blend(window_colour, text_colour, 0.5)
        help_pressed = blend(window_colour, text_colour, 0.3)
        return (
            "QFrame#workflowActionBar QToolButton[docSymbol=\"true\"] { font-weight: 600; padding: 2px 6px; "
            f"border: none; background: transparent; color: {help_normal}; }}"
            "QFrame#workflowActionBar QToolButton[docSymbol=\"true\"]:hover { "
            f"color: {help_hover}; }}"
            "QFrame#workflowActionBar QToolButton[docSymbol=\"true\"]:pressed { "
            f"color: {help_pressed}; }}"
            "QFrame#workflowActionBar { background: palette(alternate-base); "
            "border-bottom: 1px solid palette(mid); }"
            "QFrame#workflowActionBar QPushButton { background: palette(button); "
            "border: 1px solid palette(mid); border-radius: 4px; padding: 4px 12px; "
            "min-width: 110px; max-width: 110px; font-weight: 600; }"
            "QFrame#workflowActionBar QPushButton:hover:enabled { border-color: palette(highlight); }"
            "QFrame#workflowActionBar QPushButton:focus:enabled { border: 2px solid palette(highlight); }"
            "QFrame#workflowActionBar QPushButton:pressed:enabled { background: palette(midlight); }"
            "QFrame#workflowActionBar QPushButton[primaryAction=\"true\"]:enabled { "
            f"background: {primary_background}; color: palette(button-text); "
            f"border-color: {primary_border}; }}"
            "QFrame#workflowActionBar QPushButton[primaryAction=\"true\"]:hover:enabled, "
            "QFrame#workflowActionBar QPushButton[primaryAction=\"true\"]:focus:enabled { "
            "border-color: palette(highlight); }"
            "QFrame#workflowActionBar QPushButton[primaryAction=\"true\"]:pressed:enabled { "
            "background: palette(midlight); }"
            "QFrame#workflowActionBar QPushButton:disabled { "
            f"background: {window_colour.name()}; color: {disabled_text}; }}"
        )
        actions = QHBoxLayout(action_bar)
        actions.setContentsMargins(9, 5, 9, 5)
        actions.setSpacing(6)
        actions.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        page_layout.addWidget(action_bar)

        columns = QHBoxLayout()
        columns.setContentsMargins(9, 9, 9, 9)
        columns.setSpacing(9)
        page_layout.addLayout(columns, 1)
        settings = QWidget()
        settings.setFixedWidth(250)
        settings_layout = QVBoxLayout(settings)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setAlignment(Qt.AlignTop)
        content_frame = QFrame()
        content_frame.setObjectName("tabViewport")
        content_frame.setStyleSheet(
            "#tabViewport { background: palette(base); border: 1px solid palette(mid); border-radius: 6px; }"
        )
        content_layout = QVBoxLayout(content_frame)
        content_layout.setContentsMargins(10, 10, 10, 10)
        columns.addWidget(settings)
        columns.addWidget(content_frame, 1)
        self._tint_content_frame(content_layout)
        return settings_layout, actions, content_layout

    def _make_settings_scroll(self):
        """Create a transparent, scrollable column for a tab's settings groups."""
        scroll = QScrollArea()
        scroll.setObjectName("settingsScrollArea")
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        scroll.viewport().setAutoFillBackground(False)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        settings = QWidget()
        settings_layout = QVBoxLayout(settings)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(10)
        settings_layout.setAlignment(Qt.AlignTop)
        scroll.setWidget(settings)
        settings.setAutoFillBackground(False)
        return scroll, settings_layout

    def _button_row(self, *buttons):
        """Lay buttons out side by side in equal halves, keeping each half's width when its partner is hidden."""
        row = QGridLayout()
        row.setContentsMargins(0, 0, 0, 0)
        for column, button in enumerate(buttons):
            button.setMinimumWidth(0)
            button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            row.addWidget(button, 0, column)
            row.addItem(QSpacerItem(0, 0, QSizePolicy.Expanding, QSizePolicy.Minimum), 1, column)
            row.setColumnStretch(column, 1)
        return row

    def _make_card_title(self, text):
        """Create the bold title shown at the top of an image card."""
        title = QLabel(text)
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-weight: bold; font-size: 13px; border: none; background: transparent;")
        return title

    def _make_image_card(self):
        """Create a bordered box holding one image and its controls."""
        card = QFrame()
        card.setObjectName("imageCard")
        card.setStyleSheet(
            "#imageCard { background: palette(window); border: 1px solid palette(mid); border-radius: 6px; }"
        )
        return card

    def _create_load_tab(self):
        """Tab 1: select, preview, and load images with before/after classification."""
        page = QWidget()
        layout, actions, content = self._split_tab(page)

        # Left panel controls
        # Analysis mode selection (top)
        mode_group, mode_layout = self._make_settings_group("Analysis Mode")
        self.analysis_mode_buttons = {}
        self.color_images_radio = QRadioButton("Color Images")
        self.color_images_radio.setChecked(True)
        self.color_images_radio.setToolTip("Compare color information and luminance between scans")
        self.color_images_radio.toggled.connect(self._on_analysis_mode_changed)
        self.analysis_mode_buttons[AnalysisMode.COLOR_IMAGES] = self.color_images_radio
        mode_layout.addWidget(self.color_images_radio)
        
        self.normal_maps_radio = QRadioButton("Normal Maps")
        self.normal_maps_radio.setToolTip("Compare surface topography (roughness, tilt, curvature)")
        self.normal_maps_radio.toggled.connect(self._on_analysis_mode_changed)
        # self.normal_maps_radio.setEnabled(False) # uncomment to disable normal mode (not working yet, see 'To Do.md')
        self.analysis_mode_buttons[AnalysisMode.NORMAL_MAPS] = self.normal_maps_radio
        mode_layout.addWidget(self.normal_maps_radio)
        
        file_group, file_layout = self._make_settings_group("Load images")
        self._add_options_heading(file_layout, "Add / remove images")
        self.upload_button = QPushButton("Upload images")
        self.upload_button.setToolTip("Select one or more images to add them to the workspace.")
        self.upload_button.clicked.connect(self._on_upload_images_clicked)
        file_layout.addWidget(self.upload_button)

        self.remove_unselected_button = QPushButton("Clear unselected")
        self.remove_unselected_button.setToolTip("Remove all images that are not marked as before or after.")
        self.remove_unselected_button.setEnabled(False)
        self.remove_unselected_button.clicked.connect(self._remove_unselected_images)
        self.remove_unloaded_button = QPushButton("Clear unloaded")
        self.remove_unloaded_button.setToolTip("Remove all images that have not been loaded.")
        self.remove_unloaded_button.setEnabled(False)
        self.remove_unloaded_button.clicked.connect(self._remove_unloaded_images)
        file_layout.addLayout(self._button_row(self.remove_unselected_button, self.remove_unloaded_button))
        
        settings_scroll, settings_column = self._make_settings_scroll()
        settings_column.addWidget(mode_group)
        settings_column.addWidget(file_group)
        layout.addWidget(settings_scroll, 1)
        
        self.load_images_button = QPushButton("Load selected")
        self.load_images_button.setProperty("primaryAction", True)
        self.load_images_button.setToolTip("Load and prepare all selected before/after images for analysis.")
        self.load_images_button.setEnabled(False)
        self.load_images_button.clicked.connect(self._load_selected_images)

        actions.addWidget(self.load_images_button)

        # Right panel: scrollable area with wrapping image cards
        self.image_cards_area = CardGridArea()
        self.image_cards_area.enable_file_drops((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"))
        self.image_cards_area.files_dropped.connect(self._on_images_dropped)
        self.image_cards_area.set_placeholder(
            "\u2B06", "Drag and drop images here<br>or click <b>Upload images</b> to add them"
        )
        content.setContentsMargins(0, 0, 0, 0)
        content.addWidget(self.image_cards_area)

        return page
    
    def _on_analysis_mode_changed(self):
        """Handle analysis mode selection (Color Images vs Normal Maps)."""
        sender = self.sender()
        if not sender.isChecked():
            return
        
        # Update mode
        if sender is self.color_images_radio:
            new_mode = AnalysisMode.COLOR_IMAGES
        elif sender is self.normal_maps_radio:
            new_mode = AnalysisMode.NORMAL_MAPS
        else:
            return
        
        # Only process if mode actually changed
        if self.analysis_mode == new_mode:
            return
        
        self.analysis_mode = new_mode
        self.analysis_options.analysis_mode = new_mode
        
        # Reset downstream analysis when mode changes
        self._invalidate_analysis()
        
        # Update UI for the new mode
        self._refresh_disabled_tooltips()
        self._refresh_tab_statuses()
        self._refresh_mask_generation_ui()
        self._refresh_analysis_options_ui()
        self._refresh_image_card_ui()
    
    def _on_upload_images_clicked(self):
        """Open file dialog to select multiple images."""
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select images to upload",
            "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)",
        )
        if not paths:
            return
        self._start_upload(paths)

    def _on_images_dropped(self, paths):
        """Add dropped image files as cards, unless an image load is running."""
        if self._loading_thread is None:
            self._start_upload(paths)

    def _start_upload(self, paths):
        """Read the files' previews on a worker thread, reporting progress on the unified progress bar."""
        self._lock_load_controls()
        self._loading_thread = ImageUploadThread(paths, self)
        self._begin_progress(self._loading_thread, self.cancel_loading, f"Adding images (1/{len(paths)}).")
        self._loading_thread.progress.connect(self._load_progress)
        self._loading_thread.finished.connect(self._upload_finished)
        self._loading_thread.start()
        self._refresh_disabled_tooltips()

    def _upload_finished(self):
        """Add a card for each prepared preview and restore the controls."""
        thread = self._loading_thread
        self._loading_thread = None
        try:
            for path, qimage in thread.previews:
                self._add_image_card(path, qimage)
            self.upload_button.setEnabled(True)
            self._update_load_tab_state()
            if thread.errors:
                if self._progress_thread is thread:
                    self.unified_progress_label.setText("Some images could not be added.")
                self._finish_progress(thread)
                QMessageBox.critical(self, "Image preview failed", "Unable to load:\n" + "\n".join(thread.errors))
            elif thread.cancel_requested.is_set():
                if self._progress_thread is thread:
                    self.unified_progress_label.setText("Adding images cancelled.")
            else:
                count = len(thread.previews)
                if self._progress_thread is thread:
                    self.unified_progress_bar.setValue(100)
                    self.unified_progress_label.setText(f"Images added ({count}/{count}).")
        finally:
            self._finish_progress(thread)
            self._refresh_disabled_tooltips()
            thread.deleteLater()
            if self._close_after_loading:
                self.close()

    def _add_image_card(self, file_path: str, qimage=None):
        """Create and add an image card for the given file path."""
        try:
            if qimage is None:
                qimage = make_preview_qimage(file_path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Image preview failed", f"Unable to load image:\n{exc}")
            return
        pixmap = QPixmap.fromImage(qimage)
        # Generate unique image ID
        image_id = str(self.next_image_id)
        self.next_image_id += 1

        # Store image data
        self.loaded_images[image_id] = {
            "path": file_path,
            "pixmap": pixmap,
            "is_before": False,
            "is_after": False,
            "invert_y": False,
        }

        # Create and add card
        card = ImageCardWidget(
            image_id,
            pixmap,
            self,
            filename=Path(file_path).name,
            details=f"{file_path}\n{self._image_file_details(file_path)}",
        )
        card.removed.connect(self._on_image_card_removed)
        card.before_toggled.connect(self._on_image_before_toggled)
        card.load_requested.connect(self._on_card_load_requested)
        card.move_requested.connect(self._on_card_move_requested)
        card.after_toggled.connect(self._on_image_after_toggled)
        card.invert_y_checkbox.toggled.connect(lambda checked: self._on_invert_y_toggled(image_id, checked))
        card.set_normal_maps_mode(self.analysis_mode == AnalysisMode.NORMAL_MAPS)

        self.load_image_cards[image_id] = card
        self.image_cards_area.add_card(card)
    
    def _on_image_card_removed(self, image_id: str):
        """Remove an image card and its data."""
        self._unload_card(image_id)
        if image_id in self.load_image_cards:
            self.image_cards_area.remove_card(self.load_image_cards[image_id])
            del self.load_image_cards[image_id]
        
        if image_id in self.loaded_images:
            del self.loaded_images[image_id]
        
        self._update_load_tab_state()
    
    def _on_image_before_toggled(self, image_id: str, checked: bool):
        """Update the before flag for an image."""
        if image_id in self.loaded_images:
            self.loaded_images[image_id]["is_before"] = checked
            self._on_classification_changed(image_id)

    def _on_image_after_toggled(self, image_id: str, checked: bool):
        """Update the after flag for an image."""
        if image_id in self.loaded_images:
            self.loaded_images[image_id]["is_after"] = checked
            self._on_classification_changed(image_id)

    def _on_classification_changed(self, image_id: str):
        """Re-number a loaded image under its new classification, or unload it when it is neither before nor after."""
        if image_id in self.images:
            self._publish_loaded_state()
        else:
            self._update_load_tab_state()
    
    def _on_invert_y_toggled(self, image_id: str, checked: bool):
        """Remember an image's Invert Y (DirectX) setting; a loaded image's analysis becomes out of date."""
        if image_id in self.loaded_images:
            self.loaded_images[image_id]["invert_y"] = checked
        if image_id in self.images:
            self.images[image_id].invert_y = checked
            self._input_revision += 1
            self._refresh_tab_statuses()
    
    def _remove_unselected_images(self):
        """Remove every image card that is marked as neither before nor after."""
        if self._loading_thread is not None:
            return
        for image_id, data in list(self.loaded_images.items()):
            if not data["is_before"] and not data["is_after"]:
                self._on_image_card_removed(image_id)

    def _remove_unloaded_images(self):
        """Remove every image card whose image has not been loaded."""
        if self._loading_thread is not None:
            return
        for image_id in list(self.loaded_images):
            if image_id not in self.images:
                self._on_image_card_removed(image_id)

    def _update_load_tab_state(self):
        """Update the load tab UI based on current image selection."""
        # Count before and after images
        before_count = sum(1 for img in self.loaded_images.values() if img["is_before"])
        after_count = sum(1 for img in self.loaded_images.values() if img["is_after"])
        total_count = len(self.loaded_images)
        idle = self._loading_thread is None
        self.remove_unselected_button.setEnabled(
            idle and any(not d["is_before"] and not d["is_after"] for d in self.loaded_images.values())
        )
        self.remove_unloaded_button.setEnabled(idle and any(i not in self.images for i in self.loaded_images))
        # Loading needs at least one selected image
        can_load = before_count + after_count > 0
        self.load_images_button.setEnabled(can_load and idle)
        loaded_ids = set(self.images)
        for image_id, card in self.load_image_cards.items():
            data = self.loaded_images[image_id]
            card.load_button.setEnabled(idle and (data["is_before"] or data["is_after"]) and image_id not in loaded_ids)
            card.load_button.setText("Loaded" if image_id in loaded_ids else "Load")
            card.before_checkbox.setEnabled(idle)
            card.after_checkbox.setEnabled(idle)
            card.remove_button.setEnabled(idle)
        ordered_cards = self.image_cards_area.cards()
        for index, card in enumerate(ordered_cards):
            card.left_button.setEnabled(idle and index > 0)
            card.right_button.setEnabled(idle and index < len(ordered_cards) - 1)
        
        loaded_before = sum(1 for i in loaded_ids if self.loaded_images[i]["is_before"])
        loaded_after = sum(1 for i in loaded_ids if self.loaded_images[i]["is_after"])
        self.loaded_count_label.setText(f"Before: {loaded_before} | After: {loaded_after}")
        self._refresh_tab_statuses()

    def _get_intersection_masks_for_alignment(self):
        """Return the combined paper and ink masks across all loaded images."""
        return _intersection_masks({key: self.images[key] for key in self._active_image_keys()})

    def _display_alignment_image(self):
        """Show the selected image in the alignment check area."""
        key = self.current_alignment_view
        image_data = self.images.get(key)
        image = image_data.get_pixels("rgb") if image_data is not None and image_data.pixels.get("rgb") is not None else None
        if image is None:
            self.alignment_preview.clear()
            self.alignment_preview.setText("No image loaded")
            return

        mode = self.alignment_display_mode
        if mode == "original" or not self.use_mask_checkbox.isChecked():
            original = self.mask_original_labels.get(key)
            if original is not None:
                self.alignment_preview.setPixmap(original._base_pixmap, preserve_zoom=True)
            else:
                self._preview_from_array(self.alignment_preview, image)
            return

        if self.alignment_checkbox.isChecked():
            paper_mask, ink_mask = self._get_intersection_masks_for_alignment()
            if paper_mask is None or ink_mask is None:
                self._preview_from_array(self.alignment_preview, image)
                return
        else:
            paper_mask = image_data.masks.get("paper")
            ink_mask = image_data.masks.get("ink")
            if paper_mask is None or ink_mask is None:
                self._preview_from_array(self.alignment_preview, image)
                return

        if mode == "mask":
            self._display_mask_preview(
                self.alignment_preview,
                paper_mask=paper_mask,
                ink_mask=ink_mask,
            )
            return

        array = np.asarray(image, dtype=np.float32)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=-1)
        if array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)
        array = np.clip(array, 0.0, 1.0)

        paper_bool = _as_bool_mask(paper_mask)
        ink_bool = _as_bool_mask(ink_mask)
        overlay = np.array(self.mask_overlay_colour.getRgb()[:3], dtype=np.float32) / 255.0
        displayed = array.copy()

        if mode in {"paper_mask", "masked_paper"}:
            displayed[~paper_bool] = overlay
        elif mode in {"ink_mask", "masked_ink"}:
            displayed[~ink_bool] = overlay
        else:
            displayed[~paper_bool] = overlay

        rgb = (displayed * 255.0).astype("uint8")
        rgb = np.ascontiguousarray(rgb)
        h, w, ch = rgb.shape
        qimage = QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage.copy())
        self.alignment_preview.setPixmap(pixmap, preserve_zoom=True)

    def _cycle_alignment_image(self):
        """Advance the alignment preview to the next image."""
        order = self._active_image_keys()
        if not order:
            return
        current_index = order.index(self.current_alignment_view) if self.current_alignment_view in order else -1
        self.current_alignment_view = order[(current_index + 1) % len(order)]
        self._update_alignment_buttons()
        self._display_alignment_image()

    def _images_have_identical_resolution(self):
        """Check whether all loaded images have matching dimensions."""
        sizes = []
        for key in self._active_image_keys():
            image_data = self.images[key]
            image = image_data.pixels.get("rgb")
            if image is None:
                return False
            array = np.asarray(image)
            if array.ndim == 0:
                return False
            sizes.append(tuple(array.shape[:2]))
        return len(set(sizes)) == 1

    def _update_alignment_mode_availability(self):
        """Allow aligned mode only when the image resolutions match."""
        if not hasattr(self, "alignment_checkbox"):
            return

        available = len(self._active_image_keys()) > 1 and self._images_have_identical_resolution()
        self.alignment_checkbox.setEnabled(available)
        if not available:
            self.alignment_checkbox.setChecked(False)
        self._refresh_analysis_options_state()

    def _rebuild_alignment_buttons(self):
        """Create one button per loaded image, labelled with its before/after number and filename."""
        keys = self._active_image_keys()
        for button in self.alignment_buttons.values():
            self.alignment_button_row.removeWidget(button)
            button.deleteLater()
        self.alignment_buttons = {}
        if self.current_alignment_view not in keys:
            self.current_alignment_view = keys[0] if keys else None
        for key in keys:
            button = QPushButton(self._image_label(key))
            button.setToolTip("Show this image in the alignment preview.")
            button.setCheckable(True)
            button.clicked.connect(lambda checked, value=key: self._set_alignment_view(value))
            self.alignment_button_row.addWidget(button)
            self.alignment_buttons[key] = button
        self._update_alignment_buttons()

    def _update_alignment_buttons(self):
        """Mark the currently displayed image in the alignment selector."""
        for key, button in self.alignment_buttons.items():
            button.setChecked(key == self.current_alignment_view)

    def _reset_alignment_zoom(self):
        """Fit and centre the alignment preview image."""
        if hasattr(self, "alignment_preview") and self.alignment_preview._base_pixmap is not None and not self.alignment_preview._base_pixmap.isNull():
            self.alignment_preview._auto_fit_zoom = True
            self.alignment_preview._apply_fit_zoom()
            self.alignment_preview._refresh_zoomed_pixmap()

    def _on_tab_changed(self, index: int):
        """Fit the alignment image on the first visit to its tab."""
        if self.tab_widget.widget(index) is self.check_alignment_tab and self._tab_content_enabled(self.check_alignment_tab):
            if not self._alignment_tab_visited:
                self._alignment_tab_visited = True
                self._reset_alignment_zoom()
            if len(self._active_image_keys()) >= 2:
                self._alignment_reviewed = True
                self._refresh_tab_statuses()

    def _make_preview_selector_scroll(self, row, reference_button):
        """Create a transparent selector with room for its horizontal scrollbar."""
        container = QWidget()
        container.setObjectName("previewSelectorButtons")
        container.setStyleSheet("#previewSelectorButtons { background: transparent; }")
        container.setLayout(row)
        scroll = PreviewSelectorScrollArea()
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.setWidget(container)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)
        scroll.setFixedHeight(max(
            34, reference_button.sizeHint().height() + scroll.horizontalScrollBar().sizeHint().height()
        ))
        return scroll

    def _create_check_alignment_tab(self):
        """Create the tab for visually inspecting alignment between images."""
        page = QWidget()
        layout, actions, content = self._split_tab(page)

        self.auto_align_button = QPushButton("Auto-align")
        self.auto_align_button.setProperty("primaryAction", True)
        self.auto_align_button.setToolTip("Automatically align the loaded images.")
        self.auto_align_button.setEnabled(False)
        actions.addWidget(self.auto_align_button)

        self.alignment_checkbox = QCheckBox("Combined mask")
        self.alignment_checkbox.setToolTip(
            "Display the masks combined across all selected images (pixels included in every image's mask). "
            "Display only; all selected images must have the same resolution."
        )
        self.alignment_checkbox.setChecked(False)
        self.alignment_checkbox.setEnabled(False)
        self.analysis_options.images_aligned = self.alignment_checkbox.isChecked()
        self.alignment_checkbox.toggled.connect(
            lambda checked: (
                self.analysis_options.sync_from_ui(images_aligned=checked),
                self._display_alignment_image(),
            )
        )

        view_group, view_layout = self._make_settings_group("Alignment settings")
        self._add_options_heading(view_layout, "Image display")
        self.alignment_mode_group = QButtonGroup(page)
        self.original_radio = QRadioButton("Original")
        self.original_radio.setToolTip("Show the selected image without a mask overlay.")
        self.mask_radio = QRadioButton("Mask")
        self.mask_radio.setToolTip(
            "When masks are enabled, show paper in white, ink in black, both in grey, and excluded pixels in red."
        )
        self.masked_paper_radio = QRadioButton("Paper mask")
        self.masked_paper_radio.setToolTip("When masks are enabled, colour pixels outside the paper mask.")
        self.masked_ink_radio = QRadioButton("Ink mask")
        self.masked_ink_radio.setToolTip("When masks are enabled, colour pixels outside the ink mask.")
        self.original_radio.setChecked(True)
        self.alignment_mode_group.addButton(self.original_radio)
        self.alignment_mode_group.addButton(self.mask_radio)
        self.alignment_mode_group.addButton(self.masked_paper_radio)
        self.alignment_mode_group.addButton(self.masked_ink_radio)
        self.original_radio.toggled.connect(lambda checked: self._set_alignment_mode("original") if checked else None)
        self.mask_radio.toggled.connect(lambda checked: self._set_alignment_mode("mask") if checked else None)
        self.masked_paper_radio.toggled.connect(lambda checked: self._set_alignment_mode("paper_mask") if checked else None)
        self.masked_ink_radio.toggled.connect(lambda checked: self._set_alignment_mode("ink_mask") if checked else None)
        for radio in [self.original_radio, self.mask_radio, self.masked_paper_radio, self.masked_ink_radio]:
            view_layout.addWidget(radio)
        self.overlay_button = QPushButton(f"Mask overlay colour: {self.mask_overlay_colour.name()}")
        self.overlay_button.setToolTip("Choose the colour used for pixels outside the selected mask.")
        self.overlay_button.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.overlay_button.clicked.connect(self._choose_mask_overlay_colour)
        self._update_overlay_button_style()
        self._update_alignment_mode_availability()
        self._add_options_heading(view_layout, "Mask")
        view_layout.addWidget(self.alignment_checkbox)
        view_layout.addWidget(self.overlay_button)
        settings_scroll, settings_column = self._make_settings_scroll()
        settings_column.addWidget(view_group)
        layout.addWidget(settings_scroll, 1)

        self.alignment_buttons = {}
        self.alignment_button_row = QHBoxLayout()
        self.alignment_button_row.setContentsMargins(0, 0, 0, 0)
        self.alignment_button_row.setAlignment(Qt.AlignLeft)

        self.alignment_preview = ClickableLabel("No image loaded")
        self.alignment_preview.setAlignment(Qt.AlignCenter)
        self.alignment_preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.alignment_preview.setMinimumSize(200, 120)
        self.alignment_preview.setStyleSheet("border: 1px solid #888; background: #262626;")
        self.alignment_preview.clicked.connect(self._cycle_alignment_image)

        self.reset_alignment_zoom_button = QPushButton("Reset zoom")
        self.reset_alignment_zoom_button.setToolTip("Fit the alignment image to the preview and reset its position.")
        self.reset_alignment_zoom_button.clicked.connect(self._reset_alignment_zoom)
        button_scroll = self._make_preview_selector_scroll(self.alignment_button_row, self.reset_alignment_zoom_button)

        selector_row = QHBoxLayout()
        selector_row.setContentsMargins(0, 0, 0, 0)
        selector_row.addWidget(button_scroll, 1)
        selector_row.addWidget(self.reset_alignment_zoom_button)
        content.setSpacing(4)
        content.addLayout(selector_row)
        content.addWidget(self.alignment_preview)

        self._update_alignment_buttons()
        self._refresh_alignment_preview()
        self._reset_alignment_zoom()
        return page

    def _set_alignment_view(self, key: str):
        """Select an image for the alignment preview."""
        if key not in self.images:
            return
        self.current_alignment_view = key
        self._update_alignment_buttons()
        self._display_alignment_image()

    def _set_alignment_mode(self, mode: str):
        """Select the alignment preview's image or mask display mode."""
        self.alignment_display_mode = mode
        self._display_alignment_image()

    def _refresh_alignment_preview(self):
        """Redraw the current alignment preview."""
        self._display_alignment_image()

    def _choose_mask_overlay_colour(self):
        """Choose the colour used to display pixels outside a mask."""
        colour = QColorDialog.getColor(self.mask_overlay_colour, self, "Select masked area colour")
        if colour.isValid():
            self.mask_overlay_colour = colour
            self._update_overlay_button_style()
            self._display_alignment_image()

    def _set_mask_mode(self, mode: str):
        """Select a mask-generation mode and update its controls."""
        self.mask_mode = mode
        mask_section_enabled = self.use_mask_checkbox.isChecked() if hasattr(self, "use_mask_checkbox") else True
        # Generation controls stay disabled in Normal Maps mode (masks can only be imported).
        use_mask_enabled = mask_section_enabled and self.analysis_mode != AnalysisMode.NORMAL_MAPS
        reference_mode_enabled = use_mask_enabled and mode == "reference_colour"
        luminance_mode_enabled = use_mask_enabled and mode == "luminance"

        if hasattr(self, "reference_weight_slider"):
            self.reference_weight_slider.setEnabled(reference_mode_enabled)
            self.reference_weight_label.setEnabled(reference_mode_enabled)
        if hasattr(self, "mask_threshold_slider"):
            self.mask_threshold_slider.setEnabled(luminance_mode_enabled)
            self.mask_threshold_label.setEnabled(luminance_mode_enabled)
        if hasattr(self, "change_all_paper_button"):
            self.change_all_paper_button.setEnabled(reference_mode_enabled)
        if hasattr(self, "change_all_ink_button"):
            self.change_all_ink_button.setEnabled(reference_mode_enabled)
        if hasattr(self, "paper_colour_buttons"):
            for key in self.paper_colour_buttons:
                self.paper_colour_buttons[key].setEnabled(reference_mode_enabled)
                self.ink_colour_buttons[key].setEnabled(reference_mode_enabled)
                if reference_mode_enabled:
                    self._apply_button_colour(self.paper_colour_buttons[key], self.images[key].reference_colours["paper"])
                    self._apply_button_colour(self.ink_colour_buttons[key], self.images[key].reference_colours["ink"])
                else:
                    self.paper_colour_buttons[key].setStyleSheet("background-color: #4d4d4d; color: #7a7a7a; border: 1px solid #666;")
                    self.ink_colour_buttons[key].setStyleSheet("background-color: #4d4d4d; color: #7a7a7a; border: 1px solid #666;")
        if hasattr(self, "generate_all_masks_button"):
            self.generate_all_masks_button.setEnabled(use_mask_enabled)
        if hasattr(self, "mask_generate_buttons"):
            for button in self.mask_generate_buttons.values():
                button.setEnabled(use_mask_enabled)
        if hasattr(self, "mask_remove_buttons"):
            for button in self.mask_remove_buttons.values():
                button.setEnabled(mask_section_enabled)
        if hasattr(self, "luminance_radio"):
            self.luminance_radio.setEnabled(use_mask_enabled)
        if hasattr(self, "colour_radio"):
            self.colour_radio.setEnabled(use_mask_enabled)
        if hasattr(self, "alignment_preview"):
            self._display_alignment_image()
        self._refresh_disabled_tooltips()

    def _set_mask_reference_colour(self, key: str, region: str):
        """Choose a paper or ink reference colour for one image."""
        image_data = self.images[key]
        colour = QColorDialog.getColor(image_data.reference_colours[region], self, f"Select {region} colour for {self._image_label(key)}")
        if not colour.isValid():
            return

        image_data.reference_colours[region] = colour
        self._update_reference_colour_buttons()

    def _change_all_reference_colours(self, region: str):
        """Choose one reference colour for the same region in all images."""
        keys = self._active_image_keys()
        if not keys:
            return
        representative = self.images[keys[0]].reference_colours[region]
        colour = QColorDialog.getColor(representative, self, f"Select all {region} colours")
        if not colour.isValid():
            return

        for key in keys:
            self.images[key].reference_colours[region] = colour

        self._update_reference_colour_buttons()

    def _update_reference_colour_buttons(self):
        """Refresh reference-colour button labels and swatches."""
        for key in self.paper_colour_buttons:
            paper_colour = self.images[key].reference_colours["paper"]
            ink_colour = self.images[key].reference_colours["ink"]
            self._apply_button_colour(self.paper_colour_buttons[key], paper_colour)
            self._apply_button_colour(self.ink_colour_buttons[key], ink_colour)
            self.paper_colour_buttons[key].setText(f"Paper: {paper_colour.name()}")
            self.ink_colour_buttons[key].setText(f"Ink: {ink_colour.name()}")

        if hasattr(self, "change_all_paper_button"):
            self.change_all_paper_button.setStyleSheet("")
            self.change_all_paper_button.setText("Set paper colours")
        if hasattr(self, "change_all_ink_button"):
            self.change_all_ink_button.setStyleSheet("")
            self.change_all_ink_button.setText("Set ink colours")

    def _generate_mask_for_key(self, key: str):
        """Create separate paper and ink masks and keep the red border out of both."""
        if not self._ensure_image_loaded_for_key(key):
            QMessageBox.warning(self, "Missing image", f"Load {self._image_label(key)} before generating a mask.")
            return

        image_data = self.images[key]
        paper_mask, ink_mask, border_mask = image_data.generate_masks(
            self.mask_mode,
            threshold=self.mask_threshold_slider.value(),
            reference_weight=self.reference_weight_slider.value() / 100.0,
            border_pixels=self.mask_border_slider.value(),
        )

        if paper_mask is None or ink_mask is None:
            return

        self._mask_revision += 1
        if image_data.masks.get("ink") is not None:
            self._display_mask_preview(
                self.mask_preview_labels[key],
                paper_mask=image_data.masks.get("paper"),
                ink_mask=image_data.masks.get("ink"),
                border_mask=image_data.mask_border,
            )

        self._update_mask_file_controls()
        self._display_alignment_image()

    def _start_mask_batch(self, action, keys, paths=None):
        """Run a mask batch on a worker thread, updating the progress bar as each image finishes."""
        if self._mask_thread is not None:
            return
        keys = list(keys)
        title = "Generating masks" if action == "generate" else "Importing masks"
        if not keys:
            return
        settings = {
            "mode": self.mask_mode,
            "threshold": self.mask_threshold_slider.value(),
            "reference_weight": self.reference_weight_slider.value() / 100.0,
            "border_pixels": self.mask_border_slider.value(),
        }
        thread = MaskBatchThread(action, keys, self.images, paths=paths, settings=settings, parent=self)
        thread.item_done.connect(self._mask_item_done)
        thread.finished.connect(self._mask_batch_finished)
        self._mask_thread = thread
        self._mask_batch = {
            "action": action, "title": title, "done": 0, "total": len(keys),
            "imported": [], "missing": [], "errors": [],
            "buttons": {
                button: button.isEnabled()
                for button in (self.generate_all_masks_button, self.auto_import_masks_button)
            },
        }
        for button in self._mask_batch["buttons"]:
            button.setEnabled(False)
        self._begin_progress(thread, self._cancel_mask_batch, f"{title} (1/{len(keys)}).")
        self.unified_progress_bar.setValue(50 // len(keys))
        self.mask_progress_label.setText(f"{title} (1/{len(keys)}).")
        self._refresh_tab_statuses()
        thread.start()

    def _cancel_mask_batch(self):
        """Request cancellation of the running mask batch after the current image."""
        if self._mask_thread is None:
            return
        self._mask_thread.cancel_requested.set()
        if self._progress_thread is self._mask_thread:
            self.cancel_progress_button.setEnabled(False)
            self.unified_progress_label.setText("Cancelling...")
        self.mask_progress_label.setText("Cancelling...")

    def _mask_item_done(self, done, total, key, status, detail):
        """Refresh the previews and progress for one finished image."""
        batch = self._mask_batch
        if batch is None:
            return
        label = self._image_label(key) if key in self.images else key
        image_data = self.images.get(key)
        if image_data is None or key not in self.mask_preview_labels:
            status = "missing" if status == "ok" else status
        if status == "ok":
            self._mask_revision += 1
            batch["imported"].append(label)
            if batch["action"] == "generate":
                if image_data.masks.get("ink") is not None:
                    self._display_mask_preview(
                        self.mask_preview_labels[key],
                        paper_mask=image_data.masks.get("paper"),
                        ink_mask=image_data.masks.get("ink"),
                        border_mask=image_data.mask_border,
                    )
            else:
                self._display_mask_preview(
                    self.mask_preview_labels[key],
                    paper_mask=image_data.masks["paper"],
                    ink_mask=image_data.masks["ink"],
                )
            self._update_mask_file_controls()
            self._display_alignment_image()
        elif status == "missing":
            batch["missing"].append(label)
        elif status == "error":
            batch["errors"].append(f"{label}: {detail}")
        batch["done"] = done
        if done < total:
            if not self._mask_thread.cancel_requested.is_set():
                if self._progress_thread is self._mask_thread:
                    self.unified_progress_bar.setValue((2 * done + 1) * 50 // total)
                    self.unified_progress_label.setText(f"{batch['title']} ({done + 1}/{total}).")
                self.mask_progress_label.setText(f"{batch['title']} ({done + 1}/{total}).")

    def _mask_batch_finished(self):
        """Restore the controls and report the outcome once the worker thread has stopped."""
        thread, batch = self._mask_thread, self._mask_batch
        self._mask_thread = None
        self._mask_batch = None
        if thread is not None:
            thread.deleteLater()
        if batch is None:
            return
        self._finish_progress(thread)
        for button, enabled in batch["buttons"].items():
            button.setEnabled(enabled)
        total = batch["total"]
        cancelled = batch["done"] < total
        if cancelled:
            if self._progress_thread is thread:
                self.unified_progress_label.setText(f"{batch['title']} cancelled ({batch['done']}/{total}).")
            self.mask_progress_label.setText(f"{batch['title']} cancelled ({batch['done']}/{total}).")
        else:
            if self._progress_thread is thread:
                self.unified_progress_bar.setValue(100)
                self.unified_progress_label.setText(f"{batch['title']} complete ({total}/{total}).")
            self.mask_progress_label.setText(f"{batch['title']} complete ({total}/{total}).")
        self._refresh_disabled_tooltips()
        if batch["action"] == "import" and batch["errors"]:
            QMessageBox.warning(self, "Auto-import masks", "Import failed:\n" + "\n".join(batch["errors"]))
        if self._close_after_mask_batch:
            self.close()

    def _generate_mask_for_all(self):
        """Generate masks for all images currently loaded into the app."""
        keys = [key for key in self._active_image_keys() if self.images[key].pixels.get("rgb") is not None]
        self._start_mask_batch("generate", keys)

    def _remove_mask_for_key(self, key: str):
        """Clear the saved mask for a single image, leaving the original image visible."""
        image_data = self.images[key]
        image_data.clear_masks()
        self._mask_revision += 1

        if key in self.mask_preview_labels:
            self.mask_preview_labels[key].clear()
            self.mask_preview_labels[key].setText("No mask")

        self._update_mask_file_controls()
        self._display_alignment_image()

    def _import_mask_for_key(self, key: str):
        """Prompt for a mask file and import it for the selected image."""
        image_data = self.images[key]
        if not self._ensure_image_loaded_for_key(key):
            QMessageBox.warning(self, "Missing image", f"Load {self._image_label(key)} before importing a mask.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, f"Import mask for {self._image_label(key)}", str(Path(image_data.file_path).parent),
            "Images (*.png *.bmp *.tif *.tiff *.jpg *.jpeg)",
        )
        if not path:
            return
        try:
            self._import_mask_from_path(key, path)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            QMessageBox.critical(self, "Mask import failed", f"Unable to import the mask for {self._image_label(key)}:\n{exc}")

    def _import_mask_from_path(self, key: str, path: str):
        """Load a mask from a path and refresh the affected previews."""
        image_data = self.images[key]
        image_data.import_mask(path)
        self._mask_revision += 1
        self._display_mask_preview(
            self.mask_preview_labels[key],
            paper_mask=image_data.masks["paper"],
            ink_mask=image_data.masks["ink"],
        )
        self._update_mask_file_controls()
        self._display_alignment_image()

    def _auto_import_masks(self):
        """Import available masks from the configured export paths on a worker thread."""
        keys = self._active_image_keys()
        self._start_mask_batch("import", keys, paths={key: self.mask_export_paths[key] for key in keys})

    def _set_mask_export_path_for_key(self, key: str):
        """Choose and validate the PNG export destination for one image."""
        path, _ = QFileDialog.getSaveFileName(
            self, f"Set mask export path for {self._image_label(key)}", self.mask_export_paths[key],
            "PNG images (*.png)", options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not path:
            return
        if not Path(path).suffix:
            path += ".png"
        if Path(path).suffix.lower() != ".png":
            QMessageBox.warning(self, "Invalid export path", "Choose a PNG file to preserve the mask colours.")
            return
        self.mask_export_paths[key] = path
        self.mask_export_path_fields[key].setText(path)

    def _export_mask_for_key(self, key: str):
        """Export one mask after confirming replacement of an existing file."""
        path = self.mask_export_paths[key]
        if not path:
            QMessageBox.warning(self, "Missing export path", f"Load {self._image_label(key)} before exporting a mask.")
            return False
        if Path(path).exists() and QMessageBox.question(
            self, "Overwrite mask?", f"{path} already exists. Replace it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return False
        try:
            self.images[key].export_mask(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Mask export failed", f"Unable to export the mask for {self._image_label(key)}:\n{exc}")
            return False
        return True

    def _export_all_masks(self):
        """Export masks to distinct configured paths and summarise the outcomes."""
        paths = [os.path.normcase(os.path.realpath(self.mask_export_paths[key]))
                 for key in self._active_image_keys() if self.mask_export_paths[key]]
        if len(set(paths)) != len(paths):
            QMessageBox.warning(self, "Mask export failed", "Choose a different export path for each image.")
            return
        for key in self._active_image_keys():
            self._export_mask_for_key(key)

    def _mask_file_widgets(self):
        """Return the mask import, export and removal controls (available in both analysis modes)."""
        widgets = [getattr(self, "auto_import_masks_button", None), getattr(self, "export_all_masks_button", None)]
        for name in ("mask_import_buttons", "mask_export_buttons", "mask_export_path_buttons", "mask_remove_buttons"):
            widgets.extend(getattr(self, name, {}).values())
        return [widget for widget in widgets if widget is not None]

    def _update_mask_file_controls(self):
        """Enable mask import and export controls when masking is enabled."""
        if not hasattr(self, "mask_export_buttons"):
            return
        enabled = self.use_mask_checkbox.isChecked()
        self.auto_import_masks_button.setEnabled(enabled)
        self.export_all_masks_button.setEnabled(enabled)
        for key in self.mask_export_buttons:
            self.mask_import_buttons[key].setEnabled(enabled)
            self.mask_export_path_buttons[key].setEnabled(enabled)
            self.mask_export_buttons[key].setEnabled(enabled)
        self._refresh_disabled_tooltips()

    def _update_mask_generation_button_text(self):
        """Reset the per-image mask generation button labels."""
        if not hasattr(self, "mask_generate_buttons"):
            return

        for key, button in self.mask_generate_buttons.items():
            button.setText("Generate mask")

    def _set_mask_controls_enabled(self, enabled: bool):
        """Enable or disable the whole mask section without overriding the active mode rules.

        Normal maps cannot be thresholded into paper and ink, so in Normal Maps mode only mask
        import, export and removal follow the Use mask setting; generation stays disabled.
        """
        if hasattr(self, "use_mask_checkbox"):
            self.use_mask_checkbox.setChecked(enabled)

        if not enabled:
            self.analysis_options.use_masks = False
        if hasattr(self, "use_masks_checkbox"):
            self._refresh_analysis_options_state()

        mask_section_enabled = enabled
        enabled = enabled and self.analysis_mode != AnalysisMode.NORMAL_MAPS

        if hasattr(self, "mask_mode_group"):
            for button in self.mask_mode_group.buttons():
                button.setEnabled(enabled)

        if hasattr(self, "mask_threshold_slider"):
            self.mask_threshold_slider.setEnabled(enabled and self.mask_mode == "luminance")
            self.mask_threshold_label.setEnabled(enabled and self.mask_mode == "luminance")
        if hasattr(self, "reference_weight_slider"):
            self.reference_weight_slider.setEnabled(enabled and self.mask_mode == "reference_colour")
            self.reference_weight_label.setEnabled(enabled and self.mask_mode == "reference_colour")
        if hasattr(self, "mask_border_slider"):
            self.mask_border_slider.setEnabled(enabled)
            self.mask_border_label.setEnabled(enabled)

        if hasattr(self, "paper_colour_buttons"):
            for key, button in self.paper_colour_buttons.items():
                should_enable = enabled and self.mask_mode == "reference_colour"
                button.setEnabled(should_enable)
                if should_enable:
                    self._apply_button_colour(button, self.images[key].reference_colours["paper"])
                else:
                    button.setStyleSheet("background-color: #4d4d4d; color: #7a7a7a; border: 1px solid #666;")

        if hasattr(self, "ink_colour_buttons"):
            for key, button in self.ink_colour_buttons.items():
                should_enable = enabled and self.mask_mode == "reference_colour"
                button.setEnabled(should_enable)
                if should_enable:
                    self._apply_button_colour(button, self.images[key].reference_colours["ink"])
                else:
                    button.setStyleSheet("background-color: #4d4d4d; color: #7a7a7a; border: 1px solid #666;")

        if hasattr(self, "change_all_paper_button"):
            self.change_all_paper_button.setEnabled(enabled and self.mask_mode == "reference_colour")
        if hasattr(self, "change_all_ink_button"):
            self.change_all_ink_button.setEnabled(enabled and self.mask_mode == "reference_colour")
        if hasattr(self, "generate_all_masks_button"):
            self.generate_all_masks_button.setEnabled(enabled)
        if hasattr(self, "mask_generate_buttons"):
            for button in self.mask_generate_buttons.values():
                button.setEnabled(enabled)
        if hasattr(self, "mask_remove_buttons"):
            for button in self.mask_remove_buttons.values():
                button.setEnabled(mask_section_enabled)
        if hasattr(self, "mask_preview_labels"):
            for label in self.mask_preview_labels.values():
                label.setEnabled(mask_section_enabled)
        if hasattr(self, "mask_original_labels"):
            for label in self.mask_original_labels.values():
                label.setEnabled(mask_section_enabled)

        self._update_mask_file_controls()
        if hasattr(self, "alignment_preview"):
            self._display_alignment_image()
        self._refresh_disabled_tooltips()

    MASK_CARD_WIDTH = 250
    MASK_PREVIEW_HEIGHT = 160
    _MASK_CARD_DICTS = (
        "mask_original_labels", "mask_preview_labels", "paper_colour_buttons", "ink_colour_buttons",
        "mask_generate_buttons", "mask_remove_buttons", "mask_import_buttons", "mask_export_buttons",
        "mask_export_path_buttons", "mask_export_path_fields", "mask_export_paths", "mask_image_cards",
        "mask_card_titles",
    )

    def _tint_content_frame(self, content):
        """Tint the shared tab frame slightly away from the window colour; it is the only border."""
        frame = content.parentWidget()
        window_colour = self.palette().window().color()
        tint = window_colour.darker(106) if window_colour.lightness() > 128 else window_colour.lighter(120)
        frame.setStyleSheet(
            f"#tabViewport {{ background: {tint.name()}; border: 1px solid palette(mid); border-radius: 6px; }}"
        )

    def _add_mask_card(self, key, pixmap, export_path):
        """Build the mask card for one loaded image and add it to the mask grid."""
        card = self._make_image_card()
        card.setFixedWidth(self.MASK_CARD_WIDTH)
        card.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Maximum)
        card_layout = QVBoxLayout(card)
        card_layout.setSpacing(3)

        title = self._make_card_title("")
        title.setWordWrap(True)
        card_layout.addWidget(title)

        original_preview = ZoomableLabel()
        original_preview.setAlignment(Qt.AlignCenter)
        original_preview.setFixedHeight(self.MASK_PREVIEW_HEIGHT)
        original_preview.setStyleSheet("border: 1px solid #888; background: #262626;")
        card_layout.addWidget(original_preview)

        mask_preview = QLabel("No mask")
        mask_preview.setAlignment(Qt.AlignCenter)
        mask_preview.setFixedHeight(self.MASK_PREVIEW_HEIGHT)
        mask_preview.setStyleSheet("border: 1px solid #888; background: #262626;")
        card_layout.addWidget(mask_preview)

        colour_row = QHBoxLayout()
        paper_button = QPushButton("Paper colour")
        paper_button.setToolTip("Choose the paper reference colour for this image.")
        paper_button.setMinimumWidth(90)
        paper_button.clicked.connect(lambda checked, value=key: self._set_mask_reference_colour(value, "paper"))
        ink_button = QPushButton("Ink colour")
        ink_button.setToolTip("Choose the ink reference colour for this image.")
        ink_button.setMinimumWidth(90)
        ink_button.clicked.connect(lambda checked, value=key: self._set_mask_reference_colour(value, "ink"))
        colour_row.addWidget(paper_button)
        colour_row.addWidget(ink_button)
        card_layout.addLayout(colour_row)

        generate_button = QPushButton("Generate mask")
        generate_button.setToolTip("Generate paper and ink masks for this image using the current settings.")
        generate_button.clicked.connect(lambda checked, value=key: self._generate_mask_for_key(value))
        remove_button = QPushButton("Remove mask")
        remove_button.setToolTip("Remove the generated masks for this image.")
        remove_button.clicked.connect(lambda checked, value=key: self._remove_mask_for_key(value))
        mask_row = QHBoxLayout()
        mask_row.addWidget(generate_button)
        mask_row.addWidget(remove_button)
        card_layout.addLayout(mask_row)

        file_row = QHBoxLayout()
        import_button = QPushButton("Import mask")
        import_button.setToolTip("Import a colour mask for this image.")
        import_button.clicked.connect(lambda checked, value=key: self._import_mask_for_key(value))
        export_button = QPushButton("Export mask")
        export_button.setToolTip("Export the mask for this image as a PNG image.")
        export_button.clicked.connect(lambda checked, value=key: self._export_mask_for_key(value))
        file_row.addWidget(import_button)
        file_row.addWidget(export_button)
        card_layout.addLayout(file_row)

        export_path_button = QPushButton("🗀")
        export_path_button.setStyleSheet("font-weight: bold;")
        export_path_button.setFixedWidth(32)
        export_path_button.setToolTip("Choose the mask export folder and filename for this image.")
        export_path_button.clicked.connect(lambda checked, value=key: self._set_mask_export_path_for_key(value))
        export_path_field = QLineEdit(export_path)
        export_path_field.setReadOnly(True)
        export_path_field.setPlaceholderText("Export path set when image is loaded")
        export_path_field.setToolTip("Current mask export path for this image.")
        export_path_field.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        path_row = QHBoxLayout()
        path_row.addWidget(export_path_field)
        path_row.addWidget(export_path_button)
        card_layout.addLayout(path_row)

        original_preview.setPixmap(pixmap)
        self.mask_original_labels[key] = original_preview
        self.mask_preview_labels[key] = mask_preview
        self.paper_colour_buttons[key] = paper_button
        self.ink_colour_buttons[key] = ink_button
        self.mask_generate_buttons[key] = generate_button
        self.mask_remove_buttons[key] = remove_button
        self.mask_import_buttons[key] = import_button
        self.mask_export_buttons[key] = export_button
        self.mask_export_path_buttons[key] = export_path_button
        self.mask_export_path_fields[key] = export_path_field
        self.mask_export_paths[key] = export_path
        self.mask_image_cards[key] = card
        self.mask_card_titles[key] = title
        self.mask_cards_area.add_card(card)

    def _remove_mask_card(self, key):
        """Delete the mask card and its control references for one image."""
        card = self.mask_image_cards.get(key)
        for name in self._MASK_CARD_DICTS:
            getattr(self, name).pop(key, None)
        if card is not None:
            self.mask_cards_area.remove_card(card)

    def _sync_mask_cards(self):
        """Order the mask cards before-then-after (as in the load tab), retitle them, and apply the mask settings."""
        keys = [key for key in self._active_image_keys() if key in self.mask_image_cards]
        self.mask_cards_area.set_order([self.mask_image_cards[key] for key in keys])
        for key in keys:
            self.mask_card_titles[key].setText(self._image_label(key))
        self._set_mask_controls_enabled(self.use_mask_checkbox.isChecked())

    def _create_mask_tab(self):
        """Create the tab for preparing and previewing paper and ink masks."""
        page = QWidget()
        layout, actions, content = self._split_tab(page)

        settings_group, settings_layout = self._make_settings_group("Mask settings")

        self.use_mask_checkbox = QCheckBox("Use mask")
        self.use_mask_checkbox.setToolTip("Enable mask generation and allow masks to be used in the analysis.")
        self.use_mask_checkbox.setChecked(False)
        self.use_mask_checkbox.toggled.connect(lambda checked: self._set_mask_controls_enabled(checked))
        settings_layout.addWidget(self.use_mask_checkbox)

        self._add_options_heading(settings_layout, "Threshold type")
        self.mask_mode_group = QButtonGroup(page)
        self.luminance_radio = QRadioButton("Luminance")
        self.luminance_radio.setToolTip("Separate ink and paper using an image brightness threshold.")
        self.colour_radio = QRadioButton("Reference colour")
        self.colour_radio.setToolTip("Separate ink and paper using their selected reference colours.")
        self.luminance_radio.setChecked(True)
        self.mask_mode_group.addButton(self.luminance_radio)
        self.mask_mode_group.addButton(self.colour_radio)
        self.luminance_radio.toggled.connect(lambda checked: self._set_mask_mode("luminance") if checked else None)
        self.colour_radio.toggled.connect(lambda checked: self._set_mask_mode("reference_colour") if checked else None)
        settings_layout.addWidget(self.luminance_radio)
        settings_layout.addWidget(self.colour_radio)

        self._add_options_heading(settings_layout, "Luminance")

        self.mask_threshold_slider = QSlider(Qt.Horizontal)
        self.mask_threshold_slider.setToolTip(
            "Set the brightness threshold for ink: pixels at or below it are classified as ink."
        )
        self.mask_threshold_slider.setRange(0, 255)
        self.mask_threshold_slider.setValue(80)
        self.mask_threshold_slider.setFixedHeight(18)
        self.mask_threshold_label = QLabel("Luminance threshold:")
        self.mask_threshold_slider.setEnabled(True)
        self.mask_threshold_slider.valueChanged.connect(self._update_threshold_label)
        settings_layout.addWidget(self.mask_threshold_label)
        settings_layout.addLayout(self._slider_with_editor(self.mask_threshold_slider, 80))

        self._add_options_heading(settings_layout, "Reference colour")
        reference_colour_row_index = settings_layout.count()
        self.reference_weight_slider = QSlider(Qt.Horizontal)
        self.reference_weight_slider.setToolTip(
            "Adjust the balance between paper and ink reference colours; higher values favour paper."
        )
        self.reference_weight_slider.setRange(0, 100)
        self.reference_weight_slider.setValue(50)
        self.reference_weight_slider.setEnabled(False)
        self.reference_weight_slider.setFixedHeight(18)
        self.reference_weight_label = QLabel("Reference weight:")
        settings_layout.addWidget(self.reference_weight_label)
        settings_layout.addLayout(self._slider_with_editor(self.reference_weight_slider, 50, divisor=100))

        self._add_options_heading(settings_layout, "Border")
        self.mask_border_slider = QSlider(Qt.Horizontal)
        self.mask_border_slider.setToolTip("Set how many pixels to exclude from mask boundaries.")
        self.mask_border_slider.setRange(0, 20)
        self.mask_border_slider.setValue(4)
        self.mask_border_slider.setFixedHeight(18)
        self.mask_border_label = QLabel("Mask border (px):")
        settings_layout.addWidget(self.mask_border_label)
        settings_layout.addLayout(self._slider_with_editor(self.mask_border_slider, 4))

        settings_scroll, settings_column = self._make_settings_scroll()
        settings_column.addWidget(settings_group)
        layout.addWidget(settings_scroll, 1)

        self.mask_preview_labels = {}
        self.mask_original_labels = {}
        self.paper_colour_buttons = {}
        self.ink_colour_buttons = {}
        self.mask_generate_buttons = {}
        self.mask_remove_buttons = {}
        self.mask_import_buttons = {}
        self.mask_export_buttons = {}
        self.mask_export_path_buttons = {}
        self.mask_export_path_fields = {}
        self.mask_export_paths = {}
        self.mask_image_cards = {}
        self.mask_card_titles = {}
        self.mask_cards_area = CardGridArea()
        content.setContentsMargins(0, 0, 0, 0)
        content.addWidget(self.mask_cards_area)

        self.change_all_paper_button = QPushButton("Set paper colours")
        self.change_all_paper_button.setToolTip("Set the same paper reference colour for all selected images.")
        self.change_all_paper_button.setMinimumWidth(180)
        self.change_all_paper_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.change_all_paper_button.clicked.connect(lambda: self._change_all_reference_colours("paper"))
        self.change_all_ink_button = QPushButton("Set ink colours")
        self.change_all_ink_button.setToolTip("Set the same ink reference colour for all selected images.")
        self.change_all_ink_button.setMinimumWidth(180)
        self.change_all_ink_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.change_all_ink_button.clicked.connect(lambda: self._change_all_reference_colours("ink"))

        self.generate_all_masks_button = QPushButton("Generate masks")
        self.generate_all_masks_button.setProperty("primaryAction", True)
        self.generate_all_masks_button.setToolTip("Generate paper and ink masks for all loaded images.")
        self.generate_all_masks_button.clicked.connect(self._generate_mask_for_all)

        self.export_all_masks_button = QPushButton("Export masks")
        self.export_all_masks_button.setToolTip("Export each mask to its configured path, confirming before overwriting.")
        self.export_all_masks_button.clicked.connect(self._export_all_masks)
        self.auto_import_masks_button = QPushButton("Import masks")
        self.auto_import_masks_button.setToolTip("Import masks found at the configured export paths for all images.")
        self.auto_import_masks_button.clicked.connect(self._auto_import_masks)

        self.mask_progress_label = QLabel("")
        self.mask_progress_label.setWordWrap(True)

        settings_layout.insertLayout(
            reference_colour_row_index, self._button_row(self.change_all_paper_button, self.change_all_ink_button)
        )
        actions.addWidget(self.export_all_masks_button)
        actions.addWidget(self.auto_import_masks_button)
        actions.addWidget(self.generate_all_masks_button)

        self._update_reference_colour_buttons()
        self._update_mask_generation_button_text()
        self._set_mask_controls_enabled(self.use_mask_checkbox.isChecked())
        self._set_mask_mode("luminance")
        return page

    def _make_settings_group(self, title):
        """Create the single titled group that holds a tab's options, with shared spacing."""
        group = QGroupBox(title)
        group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        group_layout = QVBoxLayout(group)
        group_layout.setSpacing(6)
        group_layout.setContentsMargins(8, 8, 8, 8)
        return group, group_layout

    def _add_options_heading(self, layout, text):
        """Add a bold section title to the analysis options."""
        heading = QLabel(text)
        heading.setStyleSheet("font-weight: bold; margin-top: 8px;")
        layout.addWidget(heading)
        return heading

    def _make_reset_button(self, default_text):
        """Create the flat ↺ glyph used to reset a value to its default."""
        button = QToolButton()
        button.setText("\u21ba")
        button.setAutoRaise(True)
        button.setCursor(Qt.PointingHandCursor)
        button.setToolTip(f"Reset to default ({default_text})")
        button.setStyleSheet(
            "QToolButton { border: none; background: transparent; font-size: 16px; font-weight: bold;"
            " color: palette(highlight); }"
            "QToolButton:disabled { color: #7a7a7a; }"
        )
        return button

    def _slider_with_editor(self, slider, default, divisor=1):
        """Return a row holding the slider, a typed-value box and a reset glyph.

        The slider stays the source of truth; divisor maps its integer value to the displayed one.
        The editor and reset glyph follow the slider's value and enabled state.
        """
        decimals = len(str(divisor)) - 1
        fmt = lambda value: f"{value / divisor:.{decimals}f}"
        line_edit = QLineEdit(fmt(slider.value()))
        line_edit.setMaximumWidth(56)
        line_edit.setToolTip("Or type the value directly.")
        button = self._make_reset_button(fmt(default))

        def sync():
            line_edit.blockSignals(True)
            line_edit.setText(fmt(slider.value()))
            line_edit.blockSignals(False)
            line_edit.setEnabled(slider.isEnabled())
            button.setEnabled(slider.isEnabled() and slider.value() != default)

        def from_input():
            try:
                value = round(float(line_edit.text()) * divisor)
            except ValueError:
                sync()
                return
            slider.setValue(max(slider.minimum(), min(slider.maximum(), value)))
            sync()

        class EnabledWatcher(QObject):
            def eventFilter(self, obj, event):
                if event.type() == QEvent.EnabledChange:
                    sync()
                return False

        watcher = EnabledWatcher(slider)
        slider.installEventFilter(watcher)
        slider.valueChanged.connect(lambda _value: sync())
        line_edit.editingFinished.connect(from_input)
        button.clicked.connect(lambda: slider.setValue(default))
        slider.sync_editor = sync
        sync()

        row = QHBoxLayout()
        row.addWidget(slider)
        row.addWidget(line_edit)
        row.addWidget(button)
        return row

    def _add_scale_reset_button(self, row, attr, slider, line_edit):
        """Add a ↺ glyph that resets an analysis scale; it is greyed out while the value is the default."""
        default = getattr(analysis_options(), attr)
        button = self._make_reset_button(f"{default:g}")

        def on_click():
            line_edit.setText(f"{default:g}")
            line_edit.editingFinished.emit()

        button.clicked.connect(on_click)
        slider.valueChanged.connect(lambda _value: self._update_scale_reset_button(attr))
        line_edit.editingFinished.connect(lambda: self._update_scale_reset_button(attr))
        row.addWidget(button)
        if not hasattr(self, "scale_reset_buttons"):
            self.scale_reset_buttons = {}
        self.scale_reset_buttons[attr] = (button, default)
        self._update_scale_reset_button(attr)

    def _update_scale_reset_button(self, attr):
        button, default = self.scale_reset_buttons[attr]
        button.setEnabled(getattr(self.analysis_options, attr) != default)

    def _refresh_analysis_options_state(self):
        """Keep the analysis option controls and their enabled states in sync with the stored settings."""
        if not hasattr(self, "analysis_options"):
            return

        options = self.analysis_options
        widgets = [
            ("rgb_comparison_checkbox", options.rgb_comparison),
            ("lab_comparison_checkbox", options.lab_comparison),
            ("use_masks_checkbox", options.use_masks),
            ("intersection_mask_checkbox", options.intersection_mask),
            ("mean_comparison_checkbox", options.mean_comparison),
            ("per_pixel_comparison_checkbox", options.per_pixel_comparison),
        ]
        for attr, value in widgets:
            if hasattr(self, attr):
                widget = getattr(self, attr)
                widget.blockSignals(True)
                widget.setChecked(value)
                widget.blockSignals(False)

        if hasattr(self, "mean_options_container"):
            self.mean_options_container.setEnabled(options.mean_comparison)
            self.use_masks_checkbox.setEnabled(self.use_mask_checkbox.isChecked())

        if hasattr(self, "srgb_scale_slider"):
            slider = self.srgb_scale_slider
            slider.blockSignals(True)
            slider.setValue(int(options.srgb_scale))
            slider.blockSignals(False)
            self.srgb_scale_input.blockSignals(True)
            self.srgb_scale_input.setText(f"{options.srgb_scale:.1f}")
            self.srgb_scale_input.blockSignals(False)

        for attr, (label, title, slider, line_edit) in getattr(self, "ceilab_scale_controls", {}).items():
            value = getattr(options, attr)
            slider.blockSignals(True)
            slider.setValue(int(value))
            slider.blockSignals(False)
            line_edit.blockSignals(True)
            line_edit.setText(f"{value:.1f}")
            line_edit.blockSignals(False)

        for attr in getattr(self, "scale_reset_buttons", {}):
            self._update_scale_reset_button(attr)

        if hasattr(self, "heatmap_grid_slider_x"):
            slider = self.heatmap_grid_slider_x
            slider.blockSignals(True)
            slider.setValue(options.heatmap_grid_size_x)
            slider.blockSignals(False)
            slider.sync_editor()

        if hasattr(self, "heatmap_grid_slider_y"):
            slider = self.heatmap_grid_slider_y
            slider.blockSignals(True)
            slider.setValue(options.heatmap_grid_size_y)
            slider.blockSignals(False)
            slider.sync_editor()

        intersection_enabled = (
            options.use_masks and len(self._active_image_keys()) > 1 and self._images_have_identical_resolution()
        )
        if hasattr(self, "intersection_mask_checkbox"):
            if not intersection_enabled:
                self.analysis_options.intersection_mask = False
                self.intersection_mask_checkbox.blockSignals(True)
                self.intersection_mask_checkbox.setChecked(False)
                self.intersection_mask_checkbox.blockSignals(False)
            self.intersection_mask_checkbox.setEnabled(intersection_enabled)

        per_pixel_enabled = (bool(self._after_ids()) and self._images_have_identical_resolution()
                             and not (options.use_masks and not options.intersection_mask))
        if hasattr(self, "per_pixel_comparison_checkbox"):
            if not per_pixel_enabled:
                self.analysis_options.per_pixel_comparison = False
                self.per_pixel_comparison_checkbox.blockSignals(True)
                self.per_pixel_comparison_checkbox.setChecked(False)
                self.per_pixel_comparison_checkbox.blockSignals(False)
            self.per_pixel_comparison_checkbox.setEnabled(per_pixel_enabled)

        heatmap_enabled = options.per_pixel_comparison and per_pixel_enabled
        for checkbox in getattr(self, "heatmap_metric_checkboxes", {}).values():
            checkbox.setEnabled(heatmap_enabled)
        for checkbox in getattr(self, "heatmap_group_checkboxes", {}).values():
            checkbox.setEnabled(heatmap_enabled)

        if hasattr(self, "heatmap_grid_slider_x"):
            if not heatmap_enabled:
                self.heatmap_grid_slider_x.setEnabled(False)
            else:
                self.heatmap_grid_slider_x.setEnabled(True)
        
        if hasattr(self, "heatmap_grid_slider_y"):
            if not heatmap_enabled:
                self.heatmap_grid_slider_y.setEnabled(False)
            else:
                self.heatmap_grid_slider_y.setEnabled(True)
        self._refresh_disabled_tooltips()

    def _refresh_mask_generation_ui(self):
        """Update Tab 2 (mask generation) for the analysis mode: Normal Maps mode allows mask import only."""
        if not hasattr(self, "use_mask_checkbox"):
            return
        self._set_mask_controls_enabled(self.use_mask_checkbox.isChecked())
        self._update_threshold_label(self.mask_threshold_slider.value())

    def _update_threshold_label(self, value):
        """Show the luminance threshold, or explain that generation is unavailable for normal maps."""
        if self.analysis_mode == AnalysisMode.NORMAL_MAPS:
            self.mask_threshold_label.setText("Mask generation is unavailable for normal maps; import masks instead.")
            self.mask_threshold_label.setWordWrap(True)
            self.mask_threshold_label.setStyleSheet("color: #808080; font-style: italic;")
        else:
            self.mask_threshold_label.setText("Luminance threshold:")
            self.mask_threshold_label.setStyleSheet("")

    def _refresh_analysis_options_ui(self):
        """Update Tab 4 (analysis options) UI to show metrics for Normal Maps mode or color spaces for COLOR_IMAGES."""
        is_normal_maps = self.analysis_mode == AnalysisMode.NORMAL_MAPS

        if not hasattr(self, "mean_options_container"):
            return

        # Below its checkbox the mean group holds only colour space and scale settings.
        self.mean_options_container.setVisible(not is_normal_maps)

        # Normal map metrics replace the colour choices, including the colour heatmap list
        self.normal_metrics_group.setVisible(is_normal_maps)
        self.colour_heatmap_container.setVisible(not is_normal_maps)
        self.normal_heatmap_note.setVisible(is_normal_maps)
        self._apply_image_mode_ui()

    def _refresh_image_card_ui(self):
        """Update image cards for Normal Maps mode (resize and show/hide Invert Y checkbox)."""
        is_normal_maps = self.analysis_mode == AnalysisMode.NORMAL_MAPS
        
        # Update all existing image cards (resize and checkbox visibility)
        for card in self.image_cards_area.cards():
            if hasattr(card, "set_normal_maps_mode"):
                card.set_normal_maps_mode(is_normal_maps)
        
        # Unload all images when switching modes
        self._unload_all_images()

    def _create_analysis_options_tab(self):
        """Tab 4: configure and run the analysis, with the report beside the settings."""
        page = QWidget()
        layout, actions, content = self._split_tab(page)

        # The status text is still updated by the workflow but is not shown above the report.
        self.status_label = QLabel("Load the selected images for analysis.")

        self.report = QTextEdit()
        self.report.setReadOnly(True)
        self.report.setFrameShape(QFrame.NoFrame)
        self.report.setStyleSheet("QTextEdit { background: transparent; }")
        report_font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        report_font.setPointSize(10)
        self.report.setFont(report_font)
        # Ignore the document's preferred height so the report follows the window height.
        self.report.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.report.setMinimumHeight(0)
        self.report.setPlaceholderText("Analysis summary will appear here.")
        content.addWidget(self.report)

        settings_scroll, options_layout = self._make_settings_scroll()
        self.analysis_settings_group = settings_scroll.widget()

        debug_group, debug_layout = self._make_settings_group("Debug data")
        options_layout.addWidget(debug_group)

        self.show_anaysis_options_checkbox = QCheckBox("Show analysis options")
        self.show_anaysis_options_checkbox.setToolTip("Include the selected analysis settings in the results report.")
        self.show_anaysis_options_checkbox.setChecked(self.analysis_options.show_analysis_options)
        self.show_anaysis_options_checkbox.toggled.connect(
            lambda checked: self.analysis_options.sync_from_ui(show_analysis_options=checked)
        )
        debug_layout.addWidget(self.show_anaysis_options_checkbox)

        self.show_image_data_checkbox = QCheckBox("Show image data")
        self.show_image_data_checkbox.setToolTip("Include image dimensions and mask pixel counts in the results report.")
        self.show_image_data_checkbox.setChecked(self.analysis_options.show_image_data)
        self.show_image_data_checkbox.toggled.connect(
            lambda checked: self.analysis_options.sync_from_ui(show_image_data=checked)
        )
        debug_layout.addWidget(self.show_image_data_checkbox)

        masks_group, masks_layout = self._make_settings_group("Masks")
        options_layout.addWidget(masks_group)

        self.use_masks_checkbox = QCheckBox("Use masks")
        self.use_masks_checkbox.setToolTip(
            "Compare paper and ink separately using their masks. Enable Use mask on the Mask tab first."
        )
        self.use_masks_checkbox.setChecked(self.analysis_options.use_masks)
        self.use_masks_checkbox.toggled.connect(
            lambda checked: (
                self.analysis_options.sync_from_ui(use_masks=checked),
                self._refresh_analysis_options_state(),
            )
        )
        masks_layout.addWidget(self.use_masks_checkbox)

        self.intersection_mask_checkbox = QCheckBox("Combined mask")
        self.intersection_mask_checkbox.setToolTip(
            "Compare only pixels included in the corresponding mask in all selected images. "
            "Requires all images to have the same resolution."
        )
        self.intersection_mask_checkbox.setChecked(self.analysis_options.intersection_mask)
        self.intersection_mask_checkbox.toggled.connect(
            lambda checked: (
                self.analysis_options.sync_from_ui(intersection_mask=checked),
                self._refresh_analysis_options_state(),
            )
        )
        masks_layout.addWidget(self.intersection_mask_checkbox)

        mean_group, mean_layout = self._make_settings_group("Whole image (average)")
        options_layout.addWidget(mean_group)

        self.mean_comparison_checkbox = QCheckBox("Mean comparison")
        self.mean_comparison_checkbox.setToolTip("Compare whole-image averages and report their differences.")
        self.mean_comparison_checkbox.setChecked(self.analysis_options.mean_comparison)
        self.mean_comparison_checkbox.toggled.connect(
            lambda checked: self.analysis_options.sync_from_ui(mean_comparison=checked)
        )
        mean_layout.addWidget(self.mean_comparison_checkbox)

        # Everything below the checkbox lives in a container so it can be greyed out in one step.
        self.mean_options_container = QWidget()
        mean_options_layout = QVBoxLayout(self.mean_options_container)
        mean_options_layout.setContentsMargins(0, 0, 0, 0)
        mean_options_layout.setSpacing(6)
        mean_layout.addWidget(self.mean_options_container)
        mean_layout = mean_options_layout
        self.mean_options_container.setEnabled(self.analysis_options.mean_comparison)
        self.mean_comparison_checkbox.toggled.connect(self.mean_options_container.setEnabled)
        self.rgb_comparison_checkbox = QCheckBox("sRGB comparison")
        self.rgb_comparison_checkbox.setToolTip("Include sRGB colour statistics and mean comparisons in the report.")
        self.rgb_comparison_checkbox.setChecked(self.analysis_options.rgb_comparison)
        self.rgb_comparison_checkbox.toggled.connect(
            lambda checked: self.analysis_options.sync_from_ui(rgb_comparison=checked)
        )
        self._add_options_heading(mean_layout, "Colour space")
        mean_layout.addWidget(self.rgb_comparison_checkbox)

        self.lab_comparison_checkbox = QCheckBox("CEILAB comparison")
        self.lab_comparison_checkbox.setToolTip("Include CEILAB colour statistics and mean comparisons in the report.")
        self.lab_comparison_checkbox.setChecked(self.analysis_options.lab_comparison)
        self.lab_comparison_checkbox.toggled.connect(
            lambda checked: self.analysis_options.sync_from_ui(lab_comparison=checked)
        )
        mean_layout.addWidget(self.lab_comparison_checkbox)

        self.srgb_scale_label = QLabel("sRGB scale:")
        self.srgb_scale_label.setToolTip(
            "Set the scale for sRGB values (at 1.0, values range 0-1). Also applies to heatmap channels."
        )
        self._add_options_heading(mean_layout, "Scales")
        mean_layout.addWidget(self.srgb_scale_label)
        
        scale_row_srgb = QHBoxLayout()
        self.srgb_scale_slider = QSlider(Qt.Horizontal)
        self.srgb_scale_slider.setToolTip("Adjust the sRGB scale factor.")
        self.srgb_scale_slider.setRange(1, 1000)
        self.srgb_scale_slider.setValue(int(self.analysis_options.srgb_scale))
        self.srgb_scale_slider.setFixedHeight(18)
        self.srgb_scale_input = QLineEdit()
        self.srgb_scale_input.setPlaceholderText("255.0")
        self.srgb_scale_input.setMaximumWidth(56)
        self.srgb_scale_input.setText(str(self.analysis_options.srgb_scale))
        self.srgb_scale_input.setToolTip("Or type the sRGB scale value directly.")
        
        def update_srgb_scale_from_slider(value):
            self.analysis_options.srgb_scale = float(value)
            self.srgb_scale_input.blockSignals(True)
            self.srgb_scale_input.setText(f"{value:.1f}")
            self.srgb_scale_input.blockSignals(False)
        
        def update_srgb_scale_from_input():
            try:
                value = float(self.srgb_scale_input.text())
                value = max(1.0, min(1000.0, value))
                self.srgb_scale_slider.blockSignals(True)
                self.srgb_scale_slider.setValue(int(value))
                self.srgb_scale_slider.blockSignals(False)
                self.analysis_options.srgb_scale = value
            except ValueError:
                self.srgb_scale_input.setText(str(int(self.srgb_scale_slider.value())))
        
        self.srgb_scale_slider.valueChanged.connect(update_srgb_scale_from_slider)
        self.srgb_scale_input.editingFinished.connect(update_srgb_scale_from_input)
        scale_row_srgb.addWidget(self.srgb_scale_slider)
        scale_row_srgb.addWidget(self.srgb_scale_input)
        self._add_scale_reset_button(scale_row_srgb, "srgb_scale", self.srgb_scale_slider, self.srgb_scale_input)
        mean_layout.addLayout(scale_row_srgb)

        self.ceilab_scale_controls = {}
        for attr, title, tip, default in (
            ("ceilab_l_scale", "CEILAB L* scale",
             "L* is shown from 0 to this value (CIELAB L* nominally spans 0-100). Also applies to heatmap channels.", "100.0"),
            ("ceilab_ab_scale", "CEILAB a*/b* scale",
             "a* and b* are shown from minus to plus this value (commonly clamped to -128..127). Also applies to heatmap channels.", "128.0"),
        ):
            label = QLabel(f"{title}:")
            label.setToolTip(tip)
            mean_layout.addWidget(label)

            row = QHBoxLayout()
            slider = QSlider(Qt.Horizontal)
            slider.setToolTip(f"Adjust the {title.lower()} factor.")
            slider.setRange(1, 1000)
            slider.setValue(int(getattr(self.analysis_options, attr)))
            slider.setFixedHeight(18)
            line_edit = QLineEdit()
            line_edit.setPlaceholderText(default)
            line_edit.setMaximumWidth(56)
            line_edit.setText(str(getattr(self.analysis_options, attr)))
            line_edit.setToolTip(f"Or type the {title.lower()} value directly.")

            def from_slider(value, attr=attr, title=title, label=label, line_edit=line_edit):
                setattr(self.analysis_options, attr, float(value))
                line_edit.blockSignals(True)
                line_edit.setText(f"{value:.1f}")
                line_edit.blockSignals(False)

            def from_input(attr=attr, title=title, label=label, slider=slider, line_edit=line_edit):
                try:
                    value = max(1.0, min(1000.0, float(line_edit.text())))
                except ValueError:
                    line_edit.setText(str(int(slider.value())))
                    return
                slider.blockSignals(True)
                slider.setValue(int(value))
                slider.blockSignals(False)
                setattr(self.analysis_options, attr, value)

            slider.valueChanged.connect(from_slider)
            line_edit.editingFinished.connect(from_input)
            row.addWidget(slider)
            row.addWidget(line_edit)
            self._add_scale_reset_button(row, attr, slider, line_edit)
            mean_layout.addLayout(row)
            self.ceilab_scale_controls[attr] = (label, title, slider, line_edit)

        # Normal map metrics have their own group: they drive both the mean report and the heatmaps.
        self.normal_metrics_group, normal_metrics_group_layout = self._make_settings_group("Normal map metrics")
        options_layout.insertWidget(options_layout.indexOf(mean_group), self.normal_metrics_group)
        self.normal_map_metrics_container = QWidget()
        normal_map_metrics_layout = QVBoxLayout(self.normal_map_metrics_container)
        normal_map_metrics_layout.setContentsMargins(0, 0, 0, 0)
        normal_map_metrics_layout.setSpacing(6)
        normal_metrics_group_layout.addWidget(self.normal_map_metrics_container)

        # Roughness metric
        self.roughness_enabled_checkbox = QCheckBox("Roughness (ΔV)")
        self.roughness_enabled_checkbox.setToolTip("Measure surface smoothness via spherical variance")
        self.roughness_enabled_checkbox.setChecked(self.analysis_options.roughness_enabled)
        self.roughness_enabled_checkbox.toggled.connect(
            lambda checked: self.analysis_options.sync_from_ui(roughness_enabled=checked)
        )
        normal_map_metrics_layout.addWidget(self.roughness_enabled_checkbox)
        
        roughness_window_row = QHBoxLayout()
        roughness_window_row.addWidget(QLabel("Roughness Window Size:"))
        self.roughness_window_spinbox = QSpinBox()
        self.roughness_window_spinbox.setToolTip("Local window size (must be odd)")
        self.roughness_window_spinbox.setRange(3, 51)
        self.roughness_window_spinbox.setSingleStep(2)
        self.roughness_window_spinbox.setValue(self.analysis_options.roughness_window_size)

        def update_roughness_window(value):
            if value % 2 == 0:
                # Keep the window odd so it is centred on each pixel; a typed even value moves up by one.
                self.roughness_window_spinbox.setValue(min(value + 1, self.roughness_window_spinbox.maximum()))
                return
            self.analysis_options.sync_from_ui(roughness_window_size=value)
            self._refresh_tab_statuses()

        self.roughness_window_spinbox.valueChanged.connect(update_roughness_window)
        roughness_window_row.addWidget(self.roughness_window_spinbox)
        roughness_window_row.addStretch()
        normal_map_metrics_layout.addLayout(roughness_window_row)
        
        # Macro-Tilt metric
        self.macro_tilt_enabled_checkbox = QCheckBox("Macro-Tilt (Δα)")
        self.macro_tilt_enabled_checkbox.setToolTip("Measure surface tilt angle (cockle)")
        self.macro_tilt_enabled_checkbox.setChecked(self.analysis_options.macro_tilt_enabled)
        self.macro_tilt_enabled_checkbox.toggled.connect(
            lambda checked: self.analysis_options.sync_from_ui(macro_tilt_enabled=checked)
        )
        normal_map_metrics_layout.addWidget(self.macro_tilt_enabled_checkbox)
        
        self.macro_tilt_sigma_label = QLabel("Macro Smoothing Sigma (px):")
        normal_map_metrics_layout.addWidget(self.macro_tilt_sigma_label)
        self.macro_tilt_sigma_slider = QSlider(Qt.Horizontal)
        self.macro_tilt_sigma_slider.setToolTip("Gaussian smoothing sigma (pixels)")
        self.macro_tilt_sigma_slider.setRange(0, 100)
        self.macro_tilt_sigma_slider.setValue(int(self.analysis_options.macro_tilt_sigma))
        self.macro_tilt_sigma_slider.setFixedHeight(18)
        
        def update_macro_tilt_sigma(value):
            self.analysis_options.macro_tilt_sigma = float(value)
        
        self.macro_tilt_sigma_slider.valueChanged.connect(update_macro_tilt_sigma)
        normal_map_metrics_layout.addLayout(self._slider_with_editor(
            self.macro_tilt_sigma_slider, int(analysis_options().macro_tilt_sigma)))
        
        # Mean Curvature metric
        self.curvature_enabled_checkbox = QCheckBox("Mean Curvature (Δ|H|)")
        self.curvature_enabled_checkbox.setToolTip("Measure relief and embossing changes")
        self.curvature_enabled_checkbox.setChecked(self.analysis_options.curvature_enabled)
        self.curvature_enabled_checkbox.toggled.connect(
            lambda checked: self.analysis_options.sync_from_ui(curvature_enabled=checked)
        )
        normal_map_metrics_layout.addWidget(self.curvature_enabled_checkbox)
        
        # Angular Deviation metric
        self.angular_deviation_enabled_checkbox = QCheckBox("Angular Deviation (θ)")
        self.angular_deviation_enabled_checkbox.setToolTip("Measure surface orientation change (degrees)")
        self.angular_deviation_enabled_checkbox.setChecked(self.analysis_options.angular_deviation_enabled)
        self.angular_deviation_enabled_checkbox.toggled.connect(
            lambda checked: self.analysis_options.sync_from_ui(angular_deviation_enabled=checked)
        )
        normal_map_metrics_layout.addWidget(self.angular_deviation_enabled_checkbox)
        
        self.angular_deviation_sigma_label = QLabel("Pre-blur Sigma (px):")
        normal_map_metrics_layout.addWidget(self.angular_deviation_sigma_label)
        self.angular_deviation_sigma_slider = QSlider(Qt.Horizontal)
        self.angular_deviation_sigma_slider.setToolTip("Pre-compute smoothing sigma (pixels)")
        self.angular_deviation_sigma_slider.setRange(0, 50)
        self.angular_deviation_sigma_slider.setValue(int(self.analysis_options.angular_deviation_blur_sigma))
        self.angular_deviation_sigma_slider.setFixedHeight(18)
        
        def update_angular_deviation_sigma(value):
            self.analysis_options.angular_deviation_blur_sigma = float(value)
        
        self.angular_deviation_sigma_slider.valueChanged.connect(update_angular_deviation_sigma)
        normal_map_metrics_layout.addLayout(self._slider_with_editor(
            self.angular_deviation_sigma_slider, int(analysis_options().angular_deviation_blur_sigma)))
        
        self.normal_metrics_group.setVisible(False)

        heatmap_group, heatmap_layout = self._make_settings_group("Per-pixel (heatmap)")
        options_layout.addWidget(heatmap_group)
        self.per_pixel_comparison_checkbox = QCheckBox("Per-pixel comparison")
        self.per_pixel_comparison_checkbox.setToolTip(
            "Compare the average before and after images at every pixel and create heatmaps."
        )
        self.per_pixel_comparison_checkbox.setChecked(self.analysis_options.per_pixel_comparison)
        self.per_pixel_comparison_checkbox.toggled.connect(
            lambda checked: (
                self.analysis_options.sync_from_ui(per_pixel_comparison=checked),
                self._refresh_analysis_options_state(),
            )
        )
        heatmap_layout.addWidget(self.per_pixel_comparison_checkbox)

        self.normal_heatmap_note = QLabel(
            "A change heatmap is made for each selected normal map metric "
            "(θ is itself the per-pixel angle between before and after)."
        )
        self.normal_heatmap_note.setWordWrap(True)
        self.normal_heatmap_note.setStyleSheet("color: #808080;")
        self.normal_heatmap_note.setVisible(False)
        heatmap_layout.addWidget(self.normal_heatmap_note)

        # The colour heatmap choices sit in one container so Normal Maps mode can hide them together.
        self.colour_heatmap_container = QWidget()
        colour_heatmap_layout = QVBoxLayout(self.colour_heatmap_container)
        colour_heatmap_layout.setContentsMargins(0, 0, 0, 0)
        colour_heatmap_layout.setSpacing(6)
        heatmap_layout.addWidget(self.colour_heatmap_container)
        self.heatmap_metric_checkboxes = {}
        self.heatmap_group_checkboxes = {}
        self.heatmap_metric_groups = {
            "Colour space change": tuple(metric for metric in HEATMAP_METRICS if metric not in CHANNEL_METRICS),
            "Channel change": tuple(metric for metric in HEATMAP_METRICS if metric in CHANNEL_METRICS),
        }
        for group, metrics in self.heatmap_metric_groups.items():
            self._add_options_heading(colour_heatmap_layout, group)
            all_checkbox = QCheckBox("All")
            all_checkbox.setTristate(True)
            all_checkbox.setToolTip(f"Select or clear all {group.lower()} heatmaps.")
            all_checkbox.clicked.connect(lambda _checked, name=group: self._toggle_heatmap_group(name))
            colour_heatmap_layout.addWidget(all_checkbox)
            self.heatmap_group_checkboxes[group] = all_checkbox
            for metric in metrics:
                checkbox = QCheckBox(metric)
                checkbox.setToolTip(f"Calculate the {metric} per-pixel heatmap.")
                checkbox.setChecked(metric in self.analysis_options.heatmap_metrics)
                checkbox.toggled.connect(self._update_heatmap_metrics)
                colour_heatmap_layout.addWidget(checkbox)
                self.heatmap_metric_checkboxes[metric] = checkbox
        self._update_heatmap_metrics()

        self._add_options_heading(heatmap_layout, "Grid divisions (future)")
        self.heatmap_grid_slider_x = QSlider(Qt.Horizontal)
        self.heatmap_grid_slider_x.setToolTip(
            "Reserved for future heatmap grid divisions; current heatmaps use every pixel."
        )
        self.heatmap_grid_slider_x.setRange(2, 1000)
        self.heatmap_grid_slider_x.setValue(self.analysis_options.heatmap_grid_size_x)
        self.heatmap_grid_slider_x.valueChanged.connect(
            lambda value: self.analysis_options.sync_from_ui(heatmap_grid_size_x=value)
        )

        heatmap_label_x = QLabel("Heatmap x divisions:")
        heatmap_layout.addWidget(heatmap_label_x)
        heatmap_layout.addLayout(self._slider_with_editor(
            self.heatmap_grid_slider_x, analysis_options().heatmap_grid_size_x))

        self.heatmap_grid_slider_y = QSlider(Qt.Horizontal)
        self.heatmap_grid_slider_y.setToolTip(
            "Reserved for future heatmap grid divisions; current heatmaps use every pixel."
        )
        self.heatmap_grid_slider_y.setRange(2, 1000)
        self.heatmap_grid_slider_y.setValue(self.analysis_options.heatmap_grid_size_y)
        self.heatmap_grid_slider_y.valueChanged.connect(
            lambda value: self.analysis_options.sync_from_ui(heatmap_grid_size_y=value)
        )

        heatmap_label_y = QLabel("Heatmap y divisions:")
        heatmap_layout.addWidget(heatmap_label_y)
        heatmap_layout.addLayout(self._slider_with_editor(
            self.heatmap_grid_slider_y, analysis_options().heatmap_grid_size_y))

        layout.addWidget(settings_scroll, 1)
        self.analyze_button = QPushButton("Analyse")
        self.analyze_button.setProperty("primaryAction", True)
        self.analyze_button.setToolTip("Run the selected analysis on the loaded images.")
        self.analyze_button.clicked.connect(self.analyze_images)
        actions.addWidget(self.analyze_button)
        self.export_csv_button = QPushButton("Export CSV")
        self.export_csv_button.setToolTip("Choose report fields and export them to a CSV file.")
        self.export_csv_button.setEnabled(False)
        self.export_csv_button.clicked.connect(self._export_analysis_csv)
        actions.addWidget(self.export_csv_button)
        self._refresh_analysis_options_state()
        return page

    def _update_export_actions(self):
        self.export_csv_button.setEnabled(self._analysis_result is not None)
        self.export_heatmaps_button.setEnabled(bool(self.heatmaps) and self._heatmap_export_thread is None)
        self._update_export_points_button()
        if hasattr(self, "_base_control_tooltips"):
            self._refresh_disabled_tooltips()

    def _update_export_points_button(self):
        if hasattr(self, "export_points_button"):
            self.export_points_button.setEnabled(bool(self.heatmaps) and bool(getattr(self, "_heatmap_points", None)))

    def _export_analysis_csv(self):
        if self._analysis_result is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Export analysis CSV")
        dialog.resize(600, 560)
        layout = QVBoxLayout(dialog)
        uncertainty_checkbox = QCheckBox("Include uncertainty (±)")
        uncertainty_checkbox.setChecked(True)
        layout.addWidget(uncertainty_checkbox)
        options_checkbox = QCheckBox("Include analysis options")
        layout.addWidget(options_checkbox)
        table_columns = self._analysis_table_columns
        data_name = "Surface data" if table_columns is NORMAL_TABLE_COLUMNS else "Colour data"
        image_data_checkbox = QCheckBox(f"Include image data (one row per file, above the {data_name.lower()})")
        layout.addWidget(image_data_checkbox)
        layout.addWidget(QLabel(f"{data_name} columns:"))
        column_list = QListWidget()
        value_columns = [column for column in table_columns if not column.endswith("+-")]
        for column in value_columns:
            item = QListWidgetItem(column)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            column_list.addItem(item)
        layout.addWidget(column_list, 1)

        def has_data(column):
            return any(row.get(column) or row.get(column + "+-") for row in self._analysis_table)

        def set_columns(only_with_data):
            for index, column in enumerate(value_columns):
                column_list.item(index).setCheckState(
                    Qt.Checked if not only_with_data or has_data(column) else Qt.Unchecked
                )

        column_buttons = QHBoxLayout()
        select_all = QPushButton("Select all columns")
        select_all.clicked.connect(lambda: set_columns(False))
        select_data = QPushButton("Select non-empty columns")
        select_data.clicked.connect(lambda: set_columns(True))
        column_buttons.addWidget(select_all)
        column_buttons.addWidget(select_data)
        layout.addLayout(column_buttons)
        path_row = QHBoxLayout()
        path_input = QLineEdit()
        path_input.setPlaceholderText("CSV file path")
        first_before = next(iter(self._before_ids()), None)
        first_path = getattr(self.images.get(first_before), "file_path", None)
        if first_path and self._analysis_time is not None:
            path_input.setText(str(
                Path(first_path).parent / "PCA_Results" / f"PCA_Results_{self._analysis_time:%Y%m%d_%H%M%S}.csv"
            ))
        browse = QPushButton("Browse…")

        def choose_path():
            path, _ = QFileDialog.getSaveFileName(
                dialog, "Export analysis CSV", path_input.text(), "CSV files (*.csv)",
                options=QFileDialog.Option.DontConfirmOverwrite,
            )
            if path:
                path_input.setText(path)

        browse.clicked.connect(choose_path)
        path_row.addWidget(path_input, 1)
        path_row.addWidget(browse)
        layout.addLayout(path_row)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        selection = {}

        def accept_export():
            text = path_input.text().strip()
            if not text or "\x00" in text:
                QMessageBox.warning(dialog, "Missing file", "Choose a CSV file path.")
                return
            path = Path(text)
            if not path.name or path.is_dir():
                QMessageBox.warning(dialog, "Invalid file", "Choose a CSV file in an existing folder.")
                return
            if not path.suffix:
                path = path.with_suffix(".csv")
            if path.parent.name == "PCA_Results" and not path.parent.exists() and path.parent.parent.is_dir():
                path.parent.mkdir()
            if path.suffix.lower() != ".csv" or not path.parent.is_dir():
                QMessageBox.warning(dialog, "Invalid file", "Choose a CSV file in an existing folder.")
                return
            if path.exists() and QMessageBox.question(
                dialog, "Overwrite CSV?", f"{path} already exists. Replace it?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            ) != QMessageBox.Yes:
                return
            checked = {column_list.item(index).text() for index in range(column_list.count())
                       if column_list.item(index).checkState() == Qt.Checked}
            if not checked:
                QMessageBox.warning(dialog, "Nothing selected", "Select at least one column.")
                return
            selection.update(
                path=path, columns=checked, include_uncertainty=uncertainty_checkbox.isChecked(),
                include_options=options_checkbox.isChecked(), include_image_data=image_data_checkbox.isChecked(),
            )
            dialog.accept()

        buttons.accepted.connect(accept_export)
        if dialog.exec() != QDialog.Accepted:
            return

        path = selection["path"]
        columns = [
            column for column in table_columns
            if (column[:-2] if column.endswith("+-") else column) in selection["columns"]
            and (selection["include_uncertainty"] or not column.endswith("+-"))
        ]
        extras = selection["include_options"] or selection["include_image_data"]
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8-sig", newline="", dir=path.parent, suffix=".csv", delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                writer = csv.writer(temporary)
                if selection["include_options"]:
                    writer.writerow(["Analysis options"])
                    for name, value in (self._analysis_snapshot or {}).items():
                        if isinstance(value, (list, tuple)):
                            value = "; ".join(str(item) for item in value)
                        writer.writerow([_csv_cell(name), _csv_cell(value)])
                    writer.writerow([])
                if selection["include_image_data"]:
                    writer.writerow(["Image data"])
                    writer.writerow(IMAGE_DATA_COLUMNS)
                    for row in self._analysis_image_rows:
                        writer.writerow([_csv_cell(row.get(column, "")) for column in IMAGE_DATA_COLUMNS])
                    writer.writerow([])
                if extras:
                    writer.writerow([data_name])
                writer.writerow(columns)
                for row in self._analysis_table:
                    writer.writerow([_csv_cell(row.get(column, "")) for column in columns])
            os.replace(temporary_path, path)
        except (OSError, ValueError, csv.Error) as exc:
            QMessageBox.critical(self, "CSV export failed", f"Unable to export {path}:\n{exc}")
            return
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        if self._progress_cancel is None:
            self.unified_progress_label.setText(f"Exported report to {path}.")
        else:
            QMessageBox.information(self, "CSV exported", f"Exported report to {path}.")

    def _export_heatmap_points(self):
        if not self.heatmaps or not self._heatmap_points:
            return
        points = list(self._heatmap_points)
        dialog = QDialog(self)
        dialog.setWindowTitle("Export points CSV")
        dialog.resize(480, 560)
        layout = QVBoxLayout(dialog)

        def checkable_list(title, entries):
            layout.addWidget(QLabel(title))
            widget = QListWidget()
            for label in entries:
                item = QListWidgetItem(label)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked)
                widget.addItem(item)
            widget.setMaximumHeight(140)
            layout.addWidget(widget)
            return widget

        point_list = checkable_list("Points to export:", [
            f"Point {index} (x {p['x']}, y {p['y']}, radius {p['r']})" for index, p in enumerate(points, start=1)
        ])
        metrics = list(self.heatmaps)
        heatmap_list = checkable_list("Heatmaps to draw values from:", metrics)
        sd_checkbox = QCheckBox("Include SD")
        sd_checkbox.setChecked(True)
        layout.addWidget(QLabel("Masks (one row per point for each):"))
        mask_row = QHBoxLayout()
        mask_checkboxes = {}
        for region, label in (("paper", "Paper"), ("ink", "Ink"), ("both", "Both")):
            checkbox = QCheckBox(label)
            checkbox.setChecked(region == self._heatmap_region())
            checkbox.setEnabled(self.heatmap_masks is not None)
            mask_checkboxes[region] = checkbox
            mask_row.addWidget(checkbox)
        mask_row.addStretch()
        layout.addLayout(mask_row)
        if self.heatmap_masks is None:
            layout.addWidget(QLabel("No masks were used, so all pixels are included."))
        before_after_checkbox = QCheckBox("Include before and after data for channel and surface changes")
        before_after_checkbox.setChecked(True)
        all_columns_checkbox = QCheckBox("Export all columns (blank where there is no data)")
        for checkbox in (sd_checkbox, before_after_checkbox, all_columns_checkbox):
            layout.addWidget(checkbox)
        path_row = QHBoxLayout()
        path_input = QLineEdit()
        path_input.setPlaceholderText("CSV file path")
        first_before = next(iter(self._before_ids()), None)
        first_path = getattr(self.images.get(first_before), "file_path", None)
        if first_path and self._analysis_time is not None:
            path_input.setText(str(
                Path(first_path).parent / "PCA_Results" / f"PCA_Points_{self._analysis_time:%Y%m%d_%H%M%S}.csv"
            ))
        browse = QPushButton("Browse…")

        def choose_path():
            path, _ = QFileDialog.getSaveFileName(
                dialog, "Export points CSV", path_input.text(), "CSV files (*.csv)",
                options=QFileDialog.Option.DontConfirmOverwrite,
            )
            if path:
                path_input.setText(path)

        browse.clicked.connect(choose_path)
        path_row.addWidget(path_input, 1)
        path_row.addWidget(browse)
        layout.addLayout(path_row)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        selection = {}

        def checked_indices(widget):
            return [i for i in range(widget.count()) if widget.item(i).checkState() == Qt.Checked]

        def accept_export():
            text = path_input.text().strip()
            if not text or "\x00" in text:
                QMessageBox.warning(dialog, "Missing file", "Choose a CSV file path.")
                return
            path = Path(text)
            if not path.suffix:
                path = path.with_suffix(".csv")
            if path.parent.name == "PCA_Results" and not path.parent.exists() and path.parent.parent.is_dir():
                path.parent.mkdir()
            if not path.name or path.is_dir() or path.suffix.lower() != ".csv" or not path.parent.is_dir():
                QMessageBox.warning(dialog, "Invalid file", "Choose a CSV file in an existing folder.")
                return
            chosen_points, chosen_metrics = checked_indices(point_list), checked_indices(heatmap_list)
            if not chosen_points or not chosen_metrics:
                QMessageBox.warning(dialog, "Nothing selected", "Select at least one point and one heatmap.")
                return
            if self.heatmap_masks is not None and not any(box.isChecked() for box in mask_checkboxes.values()):
                QMessageBox.warning(dialog, "Nothing selected", "Select at least one mask.")
                return
            if path.exists() and QMessageBox.question(
                dialog, "Overwrite CSV?", f"{path} already exists. Replace it?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            ) != QMessageBox.Yes:
                return
            selection.update(
                path=path, points=chosen_points, metrics=[metrics[i] for i in chosen_metrics],
                regions=[region for region, box in mask_checkboxes.items() if box.isChecked()],
            )
            dialog.accept()

        buttons.accepted.connect(accept_export)
        if dialog.exec() != QDialog.Accepted:
            return

        include_sd = sd_checkbox.isChecked()
        include_before_after = before_after_checkbox.isChecked()
        absolute = self.heatmap_absolute_checkbox.isChecked()

        def region_mask(region):
            if self.heatmap_masks is None:
                return None
            paper, ink = self.heatmap_masks
            return paper if region == "paper" else ink if region == "ink" else paper | ink

        def cells(point, metric, mask):
            """Return [(column suffix, value)] pairs for one point and heatmap, using None for missing data."""
            values = self.heatmaps[metric]
            channel = self.heatmap_channels.get(metric)
            if metric not in CHANNEL_METRICS and channel is None:
                parts = [("", self._heatmap_point_value(point, values, mask))]
            else:
                if absolute and metric in CHANNEL_METRICS:
                    values = np.abs(values)
                parts = []
                if include_before_after:
                    for position, name in enumerate(("before", "after")):
                        parts.append((f" ({name})", self._heatmap_point_value(point, channel[position], mask)
                                      if channel is not None else None))
                parts.append((" (change)", self._heatmap_point_value(point, values, mask)))
            return parts

        headers = ["Point", "x pixel", "y pixel", "radius", "Mask"]
        rows = []
        value_headers = []
        regions = selection["regions"] if self.heatmap_masks is not None else [None]
        for index in selection["points"]:
            point = points[index]
            for region in regions:
                mask = region_mask(region)
                row = {
                    "Point": index + 1, "x pixel": point["x"], "y pixel": point["y"], "radius": point["r"],
                    "Mask": "None" if region is None else region.capitalize(),
                }
                for metric in selection["metrics"]:
                    for suffix, stats in cells(point, metric, mask):
                        name = metric + suffix
                        if name not in value_headers:
                            value_headers.append(name)
                        row[name] = "" if stats is None else f"{stats[0]:.6g}"
                        if include_sd:
                            row[name + " SD"] = "" if stats is None else f"{stats[1]:.6g}"
                            if name + " SD" not in value_headers:
                                value_headers.insert(value_headers.index(name) + 1, name + " SD")
                rows.append(row)
        if not all_columns_checkbox.isChecked():
            value_headers = [name for name in value_headers if any(row.get(name, "") != "" for row in rows)]
        headers += value_headers

        path = selection["path"]
        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(headers)
                for row in rows:
                    writer.writerow([_csv_cell(row.get(name, "")) for name in headers])
        except (OSError, csv.Error) as exc:
            QMessageBox.critical(self, "CSV export failed", f"Unable to export {path}:\n{exc}")
            return
        if self._progress_cancel is None:
            self.unified_progress_label.setText(f"Exported points to {path}.")
        else:
            QMessageBox.information(self, "CSV exported", f"Exported points to {path}.")

    def _export_heatmaps(self):
        if not self.heatmaps or self._heatmap_export_thread is not None:
            return
        heatmaps = dict(self.heatmaps)
        masks = self.heatmap_masks
        use_absolute = self.heatmap_absolute_checkbox.isChecked()
        scales = {key: dict(value) for key, value in self._heatmap_saved_scales.items()}
        pending = set(self._heatmap_pending_endpoints)
        defaults = {
            metric: self._heatmap_default_values(metric, metric in CHANNEL_METRICS and use_absolute)
            for metric in heatmaps
        }
        palette = [
            np.asarray(QColor(colour).getRgb()[:3], dtype=np.float32) / 255.0
            for colour in HEATMAP_PALETTES[self.heatmap_palette.currentText()]
        ]
        mask_colour = np.asarray(self.heatmap_mask_colour.getRgb()[:3], dtype=np.float32) / 255.0
        mask_mode = self.heatmap_mask_mode.currentText()
        dialog = QDialog(self)
        dialog.setWindowTitle("Export heatmaps")
        dialog.resize(720, 480)
        layout = QVBoxLayout(dialog)
        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel("Folder"))
        folder_input = QLineEdit()
        folder_input.setPlaceholderText("Choose an existing folder")
        folder_row.addWidget(folder_input, 1)
        browse = QPushButton("Browse…")

        def choose_folder():
            folder = QFileDialog.getExistingDirectory(dialog, "Heatmap export folder", folder_input.text())
            if folder:
                folder_input.setText(folder)

        browse.clicked.connect(choose_folder)
        folder_row.addWidget(browse)
        layout.addLayout(folder_row)
        layout.addWidget(QLabel("Select regions and enter a PNG filename for each metric:"))
        table = QTableWidget(len(heatmaps), 5)
        table.setHorizontalHeaderLabels(["Metric", "Ink", "Paper", "Both", "Filename"])
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for column in (1, 2, 3):
            table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        table.verticalHeader().hide()
        metrics = list(heatmaps)
        for row, metric in enumerate(metrics):
            name_item = QTableWidgetItem(metric)
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            table.setItem(row, 0, name_item)
            for column, region in enumerate(("ink", "paper", "both"), start=1):
                item = QTableWidgetItem()
                item.setFlags((item.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
                item.setCheckState(Qt.Checked if region == "both" else Qt.Unchecked)
                if masks is None and region != "both":
                    item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
                table.setItem(row, column, item)
            table.setItem(row, 4, QTableWidgetItem(re.sub(r'[<>:"/\\|?*]', "_", metric) + ".png"))
        layout.addWidget(table, 1)
        layout.addWidget(QLabel("When multiple regions are selected, their names are added to the filename."))
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        selection = {}

        def accept_export():
            folder_text = folder_input.text().strip()
            if not folder_text or not Path(folder_text).is_dir():
                QMessageBox.warning(dialog, "Invalid folder", "Choose an existing export folder.")
                return
            folder = Path(folder_text)
            jobs = []
            for row, metric in enumerate(metrics):
                regions = [region for column, region in enumerate(("ink", "paper", "both"), start=1)
                           if table.item(row, column).checkState() == Qt.Checked]
                if not regions:
                    continue
                filename = table.item(row, 4).text().strip()
                if not filename or re.search(r'[<>:"/\\|?*\x00-\x1f]', filename) or filename.endswith("."):
                    QMessageBox.warning(dialog, "Invalid filename", f"Choose a valid filename for {metric}.")
                    return
                name = Path(filename)
                if not name.suffix:
                    name = name.with_suffix(".png")
                if name.suffix.lower() != ".png" or name.stem.upper().split(".")[0] in (
                    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6",
                    "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6",
                    "LPT7", "LPT8", "LPT9",
                ):
                    QMessageBox.warning(dialog, "Invalid filename", f"Choose a valid PNG filename for {metric}.")
                    return
                absolute = metric in CHANNEL_METRICS and use_absolute
                scale_key = (metric, absolute)
                if scale_key in pending:
                    QMessageBox.warning(dialog, "Pending heatmap settings", "Unlock the heatmap display before exporting.")
                    return
                scale = scales.get(scale_key, defaults[metric])
                low, high = scale["low"], scale["high"]
                if low > high:
                    QMessageBox.warning(dialog, "Invalid heatmap scale", f"Low value exceeds high value for {metric}.")
                    return
                for region in regions:
                    if mask_mode == "Closest point" and masks is not None:
                        paper, ink = masks
                        region_mask = paper | ink if region == "both" else (paper if region == "paper" else ink)
                        if not np.any(region_mask):
                            QMessageBox.warning(
                                dialog, "Empty region",
                                f"Closest point cannot be used for {metric} ({region}) because the region is empty.",
                            )
                            return
                    target = name if len(regions) == 1 else name.with_name(f"{name.stem}_{region}{name.suffix}")
                    jobs.append((metric, region, folder / target, low, high, absolute))
            if not jobs:
                QMessageBox.warning(dialog, "Nothing selected", "Select at least one heatmap region.")
                return
            paths = [os.path.normcase(os.path.realpath(job[2])) for job in jobs]
            if len(set(paths)) != len(paths):
                QMessageBox.warning(dialog, "Duplicate filenames", "Choose a different filename for each exported image.")
                return
            existing = [str(job[2]) for job in jobs if job[2].exists()]
            if existing and QMessageBox.question(
                dialog, "Overwrite heatmaps?",
                f"{len(existing)} file(s) already exist. Replace them?\n\n" + "\n".join(existing[:10]),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            ) != QMessageBox.Yes:
                return
            selection["jobs"] = jobs
            dialog.accept()

        buttons.accepted.connect(accept_export)
        if dialog.exec() != QDialog.Accepted:
            return
        self._heatmap_export_thread = HeatmapExportThread(
            selection["jobs"], heatmaps, masks, palette, mask_mode, mask_colour, self,
        )
        self._heatmap_export_thread.progress.connect(self._heatmap_export_progress)
        self._heatmap_export_thread.finished.connect(self._heatmap_export_finished)
        self._update_export_actions()
        self._begin_progress(self._heatmap_export_thread, self._cancel_heatmap_export, "Starting heatmap export...")
        self._heatmap_export_thread.start()

    def _cancel_heatmap_export(self):
        if self._heatmap_export_thread is not None:
            self._heatmap_export_thread.cancel_requested.set()
            if self._progress_thread is self._heatmap_export_thread:
                self.unified_progress_label.setText("Cancelling heatmap export...")

    @Slot(int, int, str)
    def _heatmap_export_progress(self, current, total, description):
        if self._progress_thread is self._heatmap_export_thread:
            self.unified_progress_bar.setValue(current * 100 // total)
            self.unified_progress_label.setText(f"{description} ({current}/{total}).")

    def _heatmap_export_finished(self):
        thread = self._heatmap_export_thread
        self._heatmap_export_thread = None
        self._update_export_actions()
        if self._progress_thread is thread:
            if thread.error:
                self.unified_progress_label.setText("Heatmap export failed.")
            elif thread.cancel_requested.is_set():
                self.unified_progress_label.setText(f"Heatmap export cancelled ({thread.saved} saved).")
            else:
                self.unified_progress_bar.setValue(100)
                self.unified_progress_label.setText(f"Heatmap export complete ({thread.saved} saved).")
        self._finish_progress(thread)
        if thread.error:
            QMessageBox.critical(self, "Heatmap export failed", f"{thread.error}\nImages saved: {thread.saved}")
        thread.deleteLater()
        if self._close_after_heatmap_export:
            self.close()

    def _update_heatmap_metrics(self):
        self.analysis_options.heatmap_metrics = tuple(
            metric for metric, checkbox in self.heatmap_metric_checkboxes.items() if checkbox.isChecked()
        )
        for group, metrics in self.heatmap_metric_groups.items():
            selected = sum(self.heatmap_metric_checkboxes[metric].isChecked() for metric in metrics)
            if selected == len(metrics):
                state = Qt.Checked
            elif selected:
                state = Qt.PartiallyChecked
            else:
                state = Qt.Unchecked
            checkbox = self.heatmap_group_checkboxes[group]
            blocked = checkbox.blockSignals(True)
            checkbox.setCheckState(state)
            checkbox.blockSignals(blocked)

    def _toggle_heatmap_group(self, group):
        metrics = self.heatmap_metric_groups[group]
        checked = not all(self.heatmap_metric_checkboxes[metric].isChecked() for metric in metrics)
        for metric in metrics:
            self.heatmap_metric_checkboxes[metric].setChecked(checked)

    def _create_image_results_tab(self):
        """Create the per-pixel heatmap viewer."""
        page = QWidget()
        layout, actions, content = self._split_tab(page)
        self.export_heatmaps_button = QPushButton("Export heatmaps")
        self.export_heatmaps_button.setToolTip("Choose heatmaps and regions to export as PNG images.")
        self.export_heatmaps_button.setEnabled(False)
        self.export_heatmaps_button.clicked.connect(self._export_heatmaps)
        actions.addWidget(self.export_heatmaps_button)
        self.export_points_button = QPushButton("Export points CSV")
        self.export_points_button.setToolTip("Choose points and heatmaps to export their values to a CSV file.")
        self.export_points_button.setEnabled(False)
        self.export_points_button.clicked.connect(self._export_heatmap_points)
        actions.addWidget(self.export_points_button)
        settings, settings_layout = self._make_settings_group("Heatmap settings")

        self._heatmap_display_locked = False
        self._heatmap_display_dirty = False
        self._heatmap_fit_pending = False

        self._add_options_heading(settings_layout, "Region")
        self.heatmap_region_group = QButtonGroup(page)
        self.heatmap_region_buttons = {}
        for name in ("Both", "Paper", "Ink"):
            radio = QRadioButton(name)
            radio.setToolTip(f"Show pixels in the combined {name.lower()} mask.")
            self.heatmap_region_group.addButton(radio)
            radio.toggled.connect(lambda checked: self._reset_heatmap_scale() if checked else None)
            settings_layout.addWidget(radio)
            self.heatmap_region_buttons[name.lower()] = radio
        self.heatmap_region_buttons["both"].setChecked(True)

        settings_scroll, settings_column = self._make_settings_scroll()
        settings_column.addWidget(settings)
        points_group, points_layout = self._make_settings_group("Points")
        self._heatmap_points = []
        self._selected_heatmap_point = None
        QApplication.instance().installEventFilter(self)
        self._heatmap_values_cache = None
        self._add_options_heading(points_layout, "Add new point")
        self.heatmap_add_point_button = QPushButton("Add point")
        self.heatmap_add_point_button.setCheckable(True)
        self.heatmap_add_point_button.setToolTip("Click, then click the heatmap to add a point.")
        points_layout.addWidget(self.heatmap_add_point_button)
        self.heatmap_point_radius_label = QLabel("Radius (px):")
        points_layout.addWidget(self.heatmap_point_radius_label)
        self.heatmap_point_radius_slider = QSlider(Qt.Horizontal)
        self.heatmap_point_radius_slider.setRange(0, 200)
        self.heatmap_point_radius_slider.setValue(10)
        self.heatmap_point_radius_slider.setToolTip("Radius in pixels of the next point; 0 uses just the clicked pixel.")
        self.heatmap_point_radius_slider.valueChanged.connect(self._heatmap_point_radius_changed)
        self.heatmap_point_radius_slider.setFixedHeight(18)
        points_layout.addLayout(self._slider_with_editor(self.heatmap_point_radius_slider, 10))
        self._add_options_heading(points_layout, "Current points")
        self.heatmap_no_points_label = QLabel("No points yet. Click \"Add point\" above, then click the heatmap to add one.")
        self.heatmap_no_points_label.setWordWrap(True)
        self.heatmap_no_points_label.setStyleSheet("color: #808080;")
        points_layout.addWidget(self.heatmap_no_points_label)
        self.heatmap_points_layout = QVBoxLayout()
        self.heatmap_points_layout.setSpacing(8)
        points_layout.addLayout(self.heatmap_points_layout)
        settings_column.addWidget(points_group)
        layout.addWidget(settings_scroll, 1)

        self._add_options_heading(settings_layout, "Heatmap display")
        settings_layout.addWidget(QLabel("Colour map"))
        self.heatmap_palette = QComboBox()
        for name, colours in HEATMAP_PALETTES.items():
            pixmap = QPixmap(100, 16)
            gradient = QLinearGradient(0, 0, pixmap.width(), 0)
            for index, colour in enumerate(colours):
                gradient.setColorAt(index / (len(colours) - 1), QColor(colour))
            painter = QPainter(pixmap)
            painter.fillRect(pixmap.rect(), gradient)
            painter.end()
            self.heatmap_palette.addItem(QIcon(pixmap), name)
        self.heatmap_palette.setIconSize(QSize(100, 16))
        self.heatmap_palette.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.heatmap_palette.setMinimumContentsLength(6)
        self.heatmap_palette.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.heatmap_palette.setToolTip("Choose a standard colour gradient for the heatmap.")
        self.heatmap_palette.currentIndexChanged.connect(self._display_heatmap)
        settings_layout.addWidget(self.heatmap_palette)

        self._heatmap_bounds = (0.0, 1.0)
        self._heatmap_scale_values = {"low": 0.0, "high": 1.0}
        self._heatmap_scale_defaults = dict(self._heatmap_scale_values)
        self._heatmap_image_range = None
        self._heatmap_saved_scales = {}
        self._heatmap_default_magnitudes = {}
        self._heatmap_image_ranges = {}
        self._heatmap_pending_endpoints = {}
        self._heatmap_closest_indices = {}
        self._heatmap_scale_controls = {}
        self._heatmap_image_buttons = []
        for key, title in (("low", "Low value"), ("high", "High value")):
            settings_layout.addWidget(QLabel(title))
            bound_button = QPushButton("Min possible" if key == "low" else "Max possible")
            bound_button.setToolTip(f"Set the {title.lower()} to the slider's limit.")
            bound_button.clicked.connect(lambda checked=False, k=key: self._set_heatmap_bound_value(k))
            image_button = QPushButton("Image minimum" if key == "low" else "Image maximum")
            image_button.setToolTip(f"Set the {title.lower()} from the currently selected region.")
            image_button.clicked.connect(lambda checked=False, k=key: self._set_heatmap_image_value(k))
            self._heatmap_image_buttons.append(image_button)
            settings_layout.addLayout(self._button_row(bound_button, image_button))
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 100000)
            slider.setFixedHeight(18)
            slider.setTracking(False)
            slider.setToolTip(f"Set the {title.lower()} of the heatmap colour scale.")
            editor = QLineEdit()
            editor.setMaximumWidth(56)
            editor.setToolTip("Or type the value directly.")
            reset = self._make_reset_button("default value")
            reset.setToolTip(f"Reset the {title.lower()} to its default.")
            row = QHBoxLayout()
            row.addWidget(slider)
            row.addWidget(editor)
            row.addWidget(reset)
            settings_layout.addLayout(row)
            self._heatmap_scale_controls[key] = (slider, editor, reset)
            slider.valueChanged.connect(lambda value, k=key: self._heatmap_slider_changed(k, value))
            slider.sliderMoved.connect(lambda value, k=key: self._heatmap_slider_moved(k, value))
            slider.sliderReleased.connect(lambda k=key: self._heatmap_slider_released(k))
            editor.editingFinished.connect(lambda k=key: self._heatmap_editor_changed(k))
            reset.clicked.connect(lambda checked=False, k=key: self._set_heatmap_scale_value(
                k, self._heatmap_scale_defaults[k]))
        self.heatmap_scale_error = QLabel("Low value must not exceed high value.")
        self.heatmap_scale_error.setWordWrap(True)
        self.heatmap_scale_error.hide()
        settings_layout.addWidget(self.heatmap_scale_error)
        self.heatmap_absolute_checkbox = QCheckBox("Absolute change")
        self.heatmap_absolute_checkbox.setToolTip("Show the magnitude instead of the signed channel change.")
        self.heatmap_absolute_checkbox.toggled.connect(self._reset_heatmap_scale)
        settings_layout.addWidget(self.heatmap_absolute_checkbox)

        self._add_options_heading(settings_layout, "Mask display")
        self.heatmap_mask_mode = QComboBox()
        self.heatmap_mask_mode.addItems(("Scale minimum", "Manual colour", "Closest point"))
        self.heatmap_mask_mode.setToolTip("Choose how excluded pixels are displayed.")
        self.heatmap_mask_mode.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.heatmap_mask_mode.currentIndexChanged.connect(self._heatmap_mask_mode_changed)
        settings_layout.addWidget(self.heatmap_mask_mode)
        self.heatmap_mask_colour = QColor("black")
        self.heatmap_mask_colour_button = QPushButton()
        self.heatmap_mask_colour_button.setToolTip("Choose the colour for excluded pixels.")
        self.heatmap_mask_colour_button.clicked.connect(self._choose_heatmap_mask_colour)
        settings_layout.addWidget(self.heatmap_mask_colour_button)
        self._update_heatmap_mask_colour_button()
        self.heatmap_mask_colour_button.setEnabled(False)

        self.heatmap_buttons = {}
        self._heatmap_button_extras = []
        self.heatmap_button_row = QHBoxLayout()
        self.heatmap_button_row.setContentsMargins(0, 0, 0, 0)
        self.heatmap_button_row.setAlignment(Qt.AlignLeft)
        reset_zoom = QPushButton("Reset zoom")
        reset_zoom.setToolTip("Fit the heatmap to the preview and reset its position.")
        reset_zoom.clicked.connect(self._reset_heatmap_zoom)
        button_scroll = self._make_preview_selector_scroll(self.heatmap_button_row, reset_zoom)
        selector = QHBoxLayout()
        selector.setContentsMargins(0, 0, 0, 0)
        selector.addWidget(button_scroll, 1)
        selector.addWidget(reset_zoom)
        content.addLayout(selector)
        self.heatmap_preview = HeatmapPreview()
        self.heatmap_lock_symbol = self.heatmap_preview.lock_symbol
        self.heatmap_lock_symbol.setToolTip("Click to lock the heatmap display.")
        self.heatmap_lock_symbol.setAccessibleName("Lock heatmap display")
        self.heatmap_lock_symbol.clicked.connect(self._toggle_heatmap_display_lock)
        self.heatmap_preview.setAlignment(Qt.AlignCenter)
        self.heatmap_preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.heatmap_preview.setMinimumSize(200, 120)
        self.heatmap_preview.setStyleSheet("border: 1px solid #888; background: #262626;")
        self.heatmap_add_point_button.toggled.connect(self.heatmap_preview.set_placing)
        self.heatmap_preview.point_placed.connect(self._place_heatmap_point)
        self.heatmap_preview.point_selected.connect(self._select_heatmap_point)
        self.heatmap_preview.point_moved.connect(self._move_heatmap_point)
        self.heatmap_preview.delete_requested.connect(
            lambda index: self._remove_heatmap_point(self._heatmap_points[index])
        )
        self.heatmap_preview.cursor_moved.connect(self._heatmap_cursor_moved)
        self.heatmap_preview.set_placing_radius(self.heatmap_point_radius_slider.value())
        content.addWidget(self.heatmap_preview)
        return page

    def _set_heatmap_results(self, heatmaps, masks, options=None, statistics=None, channels=None):
        self._heatmap_values_cache = None
        self.heatmap_channels = channels if channels is not None else {}
        self.current_heatmap = None
        self.heatmaps = heatmaps
        self.heatmap_masks = masks
        self.heatmap_statistics = statistics if statistics is not None else {}
        self._heatmap_options = copy(options if options is not None else self.analysis_options)
        self._heatmap_saved_scales.clear()
        self._heatmap_image_ranges.clear()
        self._heatmap_pending_endpoints.clear()
        self._heatmap_closest_indices.clear()
        for button in self.heatmap_buttons.values():
            button.deleteLater()
        for extra in self._heatmap_button_extras:
            extra.deleteLater()
        self._heatmap_button_extras = []
        while self.heatmap_button_row.count():
            self.heatmap_button_row.takeAt(0)
        self.heatmap_buttons = {}
        self._heatmap_default_magnitudes = {}
        surface = [m for m in heatmaps if normal_heatmap_metadata(m) is not None]
        groups = (
            ("Surface:", surface),
            ("Colour space:", [m for m in heatmaps if m not in CHANNEL_METRICS and m not in surface]),
            ("Channel:", [m for m in heatmaps if m in CHANNEL_METRICS]),
        )
        first_group = True
        for title, metrics in groups:
            if not metrics:
                continue
            if not first_group:
                separator = QFrame()
                separator.setFrameShape(QFrame.VLine)
                separator.setFrameShadow(QFrame.Sunken)
                self.heatmap_button_row.addSpacing(6)
                self.heatmap_button_row.addWidget(separator)
                self.heatmap_button_row.addSpacing(6)
                self._heatmap_button_extras.append(separator)
            first_group = False
            label = QLabel(title)
            label.setStyleSheet("font-weight: bold;")
            self.heatmap_button_row.addWidget(label)
            self._heatmap_button_extras.append(label)
            for metric in metrics:
                button = QPushButton(metric)
                button.setCheckable(True)
                metadata = normal_heatmap_metadata(metric)
                tip = f"Show the {metric} heatmap."
                if metadata is not None:
                    tip += f" {metadata['interpretation']}."
                button.setToolTip(tip)
                button.clicked.connect(lambda checked=False, value=metric: self._heatmap_button_clicked(value))
                self.heatmap_button_row.addWidget(button)
                self.heatmap_buttons[metric] = button
        for radio in self.heatmap_region_buttons.values():
            radio.setEnabled(masks is not None)
        self.heatmap_region_buttons["both"].setChecked(True)
        self.current_heatmap = next(iter(heatmaps), None)
        if self.current_heatmap is None:
            if self._heatmap_display_locked:
                self._heatmap_display_dirty = True
            else:
                self.heatmap_preview.clear()
                self.heatmap_preview.setText("No per-pixel heatmaps available.")
            self.heatmap_absolute_checkbox.setEnabled(False)
        else:
            self._select_heatmap(self.current_heatmap)
            if self._heatmap_display_locked:
                self._heatmap_fit_pending = True
            else:
                self._reset_heatmap_zoom()
        self._update_export_actions()

    def _heatmap_button_clicked(self, metric):
        if metric == self.current_heatmap:
            # Clicking the active metric un-checks its button; restore it without redrawing.
            self.heatmap_buttons[metric].setChecked(True)
            return
        self._select_heatmap(metric)

    def _select_heatmap(self, metric):
        self.current_heatmap = metric
        for name, button in self.heatmap_buttons.items():
            button.setChecked(name == metric)
        self.heatmap_absolute_checkbox.setEnabled(metric in CHANNEL_METRICS)
        metadata = normal_heatmap_metadata(metric)
        if metadata is not None and self.heatmap_palette.currentText() != metadata["palette"]:
            # Surface metrics use their recommended colour map: diverging for signed changes, sequential for θ.
            blocked = self.heatmap_palette.blockSignals(True)
            self.heatmap_palette.setCurrentText(metadata["palette"])
            self.heatmap_palette.blockSignals(blocked)
        self._reset_heatmap_scale()

    def _heatmap_values_and_mask(self):
        values = self.heatmaps[self.current_heatmap]
        if self.current_heatmap in CHANNEL_METRICS and self.heatmap_absolute_checkbox.isChecked():
            values = np.abs(values)
        mask = None
        if self.heatmap_masks is not None:
            paper, ink = self.heatmap_masks
            if self.heatmap_region_buttons["paper"].isChecked():
                mask = paper
            elif self.heatmap_region_buttons["ink"].isChecked():
                mask = ink
            else:
                mask = paper | ink
        return values, mask

    def _heatmap_region(self):
        return next(name for name, button in self.heatmap_region_buttons.items() if button.isChecked())

    def _heatmap_data_range(self, scale_key, region):
        range_key = (scale_key, region)
        if range_key in self._heatmap_image_ranges:
            return self._heatmap_image_ranges[range_key]
        metric, absolute = scale_key
        values = self.heatmaps[metric]
        if absolute:
            values = np.abs(values)
        mask = None
        if self.heatmap_masks is not None:
            paper, ink = self.heatmap_masks
            mask = paper | ink if region == "both" else (paper if region == "paper" else ink)
        included = values if mask is None else values[mask]
        if included.size:
            result = (float(np.min(included)), float(np.max(included)))
        else:
            result = None
        self._heatmap_image_ranges[range_key] = result
        return result

    def _heatmap_bounds_for(self, scale_key, data_range):
        metric, absolute = scale_key
        minimum, maximum = heatmap_value_bounds(metric, self._heatmap_options, absolute)
        data_low, data_high = data_range if data_range is not None else (0.0, 0.0)
        factor = 10 ** heatmap_decimals(metric)
        return (
            math.floor(min(minimum, data_low) * factor) / factor,
            math.ceil(max(maximum, data_high) * factor) / factor,
        )

    def _reset_heatmap_scale(self):
        if self.current_heatmap not in self.heatmaps:
            return
        scale_key = self._heatmap_scale_key()
        region = self._heatmap_region()
        range_key = (scale_key, region)
        if self._heatmap_display_locked:
            data_range = self._heatmap_image_ranges.get(range_key)
        else:
            data_range = self._heatmap_data_range(scale_key, region)
        decimals = heatmap_decimals(self.current_heatmap)
        self._heatmap_image_range = (
            tuple(round(value, decimals) for value in data_range) if data_range is not None else None
        )
        for button in self._heatmap_image_buttons:
            button.setEnabled(data_range is not None or range_key not in self._heatmap_image_ranges)
        self._heatmap_bounds = self._heatmap_bounds_for(scale_key, data_range)
        self._heatmap_scale_defaults = self._heatmap_default_values(*scale_key)
        saved = self._heatmap_saved_scales.get(scale_key, self._heatmap_scale_defaults)
        self._heatmap_bounds = (
            min(self._heatmap_bounds[0], saved["low"], saved["high"]),
            max(self._heatmap_bounds[1], saved["low"], saved["high"]),
        )
        self._set_heatmap_scale_value("low", saved["low"], display=False)
        self._set_heatmap_scale_value("high", saved["high"], display=False)
        self._show_pending_heatmap_endpoints()
        self._display_heatmap()

    def _heatmap_default_values(self, metric, absolute):
        metadata = normal_heatmap_metadata(metric)
        if metadata is not None:
            # Surface changes vary with resolution and paper, so the default scale follows the data:
            # the 99th percentile of the magnitude, symmetric about zero for signed changes.
            decimals = metadata["decimals"]
            if metric not in self._heatmap_default_magnitudes:
                values = np.abs(self.heatmaps[metric]) if metric in self.heatmaps else np.zeros(1)
                values = values[np.isfinite(values)]
                magnitude = float(np.percentile(values, 99)) if values.size else 0.0
                step = 10.0 ** -decimals
                self._heatmap_default_magnitudes[metric] = max(math.ceil(magnitude / step) * step, step)
            high = self._heatmap_default_magnitudes[metric]
            low = -high if metadata["signed"] and not absolute else 0.0
            return {"low": round(low, decimals), "high": round(high, decimals)}
        if metric in CHANNEL_METRICS:
            if metric in ("R", "G", "B"):
                high = abs(self._heatmap_options.srgb_scale) * 0.1
            elif metric == "L*":
                high = abs(self._heatmap_options.ceilab_l_scale) * 0.1
            else:
                high = abs(self._heatmap_options.ceilab_ab_scale) * 0.1
            low = 0.0 if absolute else -high
        else:
            low = 0.0
            high = 20.0 if metric.startswith("sRGB") else 10.0
        return {"low": round(low, 2), "high": round(high, 2)}

    def _heatmap_scale_key(self):
        absolute = self.current_heatmap in CHANNEL_METRICS and self.heatmap_absolute_checkbox.isChecked()
        return self.current_heatmap, absolute

    def _set_heatmap_scale_value(self, key, value, display=True):
        minimum, maximum = self._heatmap_bounds
        decimals = heatmap_decimals(self.current_heatmap)
        value = round(max(minimum, min(maximum, value)), decimals)
        self._heatmap_scale_values[key] = value
        slider, editor, reset = self._heatmap_scale_controls[key]
        position = round((value - minimum) / (maximum - minimum) * slider.maximum()) if maximum > minimum else 0
        blocked = slider.blockSignals(True)
        slider.setValue(position)
        slider.blockSignals(blocked)
        editor.setText(f"{value:.{decimals}f}")
        reset.setEnabled(value != self._heatmap_scale_defaults[key])
        if display:
            if self.current_heatmap in self.heatmaps:
                scale_key = self._heatmap_scale_key()
                self._heatmap_saved_scales[scale_key] = dict(self._heatmap_scale_values)
                pending = self._heatmap_pending_endpoints.get(scale_key)
                if pending is not None:
                    pending.pop(key, None)
                    if not pending:
                        del self._heatmap_pending_endpoints[scale_key]
            self._display_heatmap()

    def _heatmap_slider_changed(self, key, position):
        minimum, maximum = self._heatmap_bounds
        slider = self._heatmap_scale_controls[key][0]
        self._set_heatmap_scale_value(key, minimum + (maximum - minimum) * position / slider.maximum())

    def _heatmap_slider_moved(self, key, position):
        minimum, maximum = self._heatmap_bounds
        slider, editor, _ = self._heatmap_scale_controls[key]
        decimals = heatmap_decimals(self.current_heatmap)
        editor.setText(f"{minimum + (maximum - minimum) * position / slider.maximum():.{decimals}f}")

    def _heatmap_slider_released(self, key):
        slider, editor, _ = self._heatmap_scale_controls[key]
        if slider.sliderPosition() == slider.value():
            editor.setText(f"{self._heatmap_scale_values[key]:.{heatmap_decimals(self.current_heatmap)}f}")
            self._show_pending_heatmap_endpoints()

    def _set_heatmap_image_value(self, key):
        if self._heatmap_image_range is not None:
            self._set_heatmap_scale_value(key, self._heatmap_image_range[0 if key == "low" else 1])
        elif self._heatmap_display_locked and (
            self._heatmap_scale_key(), self._heatmap_region()
        ) not in self._heatmap_image_ranges:
            self._queue_heatmap_endpoint(key, "image")

    def _set_heatmap_bound_value(self, key):
        self._set_heatmap_scale_value(key, self._heatmap_bounds[0 if key == "low" else 1])
        if self._heatmap_display_locked:
            self._queue_heatmap_endpoint(key, "bound")

    def _queue_heatmap_endpoint(self, key, kind):
        if self.current_heatmap not in self.heatmaps:
            return
        scale_key = self._heatmap_scale_key()
        self._heatmap_saved_scales.setdefault(scale_key, dict(self._heatmap_scale_values))
        self._heatmap_pending_endpoints.setdefault(scale_key, {})[key] = (kind, self._heatmap_region())
        self._show_pending_heatmap_endpoints()
        self._heatmap_display_dirty = True

    def _show_pending_heatmap_endpoints(self):
        pending = self._heatmap_pending_endpoints.get(self._heatmap_scale_key(), {})
        for key in pending:
            _, editor, reset = self._heatmap_scale_controls[key]
            editor.setText("Pending")
            reset.setEnabled(True)

    def _heatmap_editor_changed(self, key):
        editor = self._heatmap_scale_controls[key][1]
        if editor.text() == "Pending" and key in self._heatmap_pending_endpoints.get(self._heatmap_scale_key(), {}):
            return
        try:
            value = float(editor.text())
        except ValueError:
            value = float("nan")
        if not np.isfinite(value):
            QMessageBox.warning(self, "Invalid heatmap value", "Enter a finite number.")
            if key in self._heatmap_pending_endpoints.get(self._heatmap_scale_key(), {}):
                self._show_pending_heatmap_endpoints()
            else:
                self._set_heatmap_scale_value(key, self._heatmap_scale_values[key])
            return
        self._set_heatmap_scale_value(key, value)

    def _update_heatmap_mask_colour_button(self):
        self._apply_button_colour(self.heatmap_mask_colour_button, self.heatmap_mask_colour)
        self.heatmap_mask_colour_button.setText(f"Mask colour: {self.heatmap_mask_colour.name()}")

    def _choose_heatmap_mask_colour(self):
        colour = QColorDialog.getColor(self.heatmap_mask_colour, self, "Select mask display colour")
        if colour.isValid():
            self.heatmap_mask_colour = colour
            self._update_heatmap_mask_colour_button()
            self._display_heatmap()

    def _heatmap_mask_mode_changed(self):
        self.heatmap_mask_colour_button.setEnabled(self.heatmap_mask_mode.currentText() == "Manual colour")
        self._display_heatmap()

    @property
    def _heatmap_display_dirty(self):
        return self._heatmap_display_dirty_value

    @_heatmap_display_dirty.setter
    def _heatmap_display_dirty(self, dirty):
        self._heatmap_display_dirty_value = dirty
        self._update_heatmap_lock_notice()

    def _update_heatmap_lock_notice(self):
        """Show the pending-changes notice only while the display is locked and out of date."""
        if hasattr(self, "heatmap_preview"):
            self.heatmap_preview.lock_notice.setVisible(
                self._heatmap_display_locked and self._heatmap_display_dirty_value
            )

    def _toggle_heatmap_display_lock(self):
        self._heatmap_display_locked = not self._heatmap_display_locked
        locked = self._heatmap_display_locked
        self.heatmap_lock_symbol.setText("🔒" if locked else "🔓")
        action = "unlock" if locked else "lock"
        self.heatmap_lock_symbol.setToolTip(f"Click to {action} the heatmap display.")
        self.heatmap_lock_symbol.setAccessibleName(f"{action.capitalize()} heatmap display")
        self._update_heatmap_lock_notice()
        if locked or not self._heatmap_display_dirty:
            return
        unavailable = []
        for scale_key, endpoints in self._heatmap_pending_endpoints.items():
            saved = self._heatmap_saved_scales[scale_key]
            for key, (kind, region) in endpoints.items():
                data_range = self._heatmap_data_range(scale_key, region)
                bounds = self._heatmap_bounds_for(scale_key, data_range)
                index = 0 if key == "low" else 1
                if kind == "image":
                    if data_range is None:
                        unavailable.append(f"{scale_key[0]} ({region})")
                        continue
                    saved[key] = round(data_range[index], heatmap_decimals(scale_key[0]))
                else:
                    saved[key] = bounds[index]
        self._heatmap_pending_endpoints.clear()
        self._heatmap_display_dirty = False
        if self.current_heatmap in self.heatmaps:
            self._reset_heatmap_scale()
            if self._heatmap_fit_pending:
                self._reset_heatmap_zoom()
        else:
            self.heatmap_preview.clear()
            self.heatmap_preview.setText("No per-pixel heatmaps available.")
        self._heatmap_fit_pending = False
        if unavailable:
            QMessageBox.warning(
                self, "Image range unavailable",
                "The selected regions contain no pixels for: " + ", ".join(sorted(set(unavailable))),
            )

    def _display_heatmap(self):
        if self._heatmap_display_locked:
            self._heatmap_display_dirty = True
            return
        if not hasattr(self, "heatmap_preview") or self.current_heatmap not in self.heatmaps:
            return
        start, end = self._heatmap_scale_values["low"], self._heatmap_scale_values["high"]
        valid = start <= end
        self.heatmap_scale_error.setVisible(not valid)
        if not valid:
            self.heatmap_preview.clear()
            self.heatmap_preview.setText("Invalid heatmap scale.")
            return
        colours = HEATMAP_PALETTES[self.heatmap_palette.currentText()]
        rgb = [np.array(QColor(colour).getRgb()[:3], dtype=np.float32) / 255.0 for colour in colours]
        values, mask = self._heatmap_values_and_mask()
        mode = self.heatmap_mask_mode.currentText()
        nearest = None
        if mode == "Closest point" and mask is not None and np.any(mask) and not np.all(mask):
            region = self._heatmap_region()
            if region not in self._heatmap_closest_indices:
                self._heatmap_closest_indices[region] = distance_transform_edt(
                    ~mask, return_distances=False, return_indices=True)
            nearest = self._heatmap_closest_indices[region]
        mask_colour = np.asarray(self.heatmap_mask_colour.getRgb()[:3], dtype=np.float32) / 255.0
        try:
            image = render_display_heatmap(values, start, end, rgb, mask, mode, mask_colour, nearest)
        except ValueError as exc:
            self.heatmap_preview.clear()
            self.heatmap_preview.setText(str(exc))
            return
        self._preview_from_array(self.heatmap_preview, image)
        region_stats = self.heatmap_statistics.get(self._heatmap_region(), {})
        stats = region_stats.get(self._heatmap_scale_key())
        if stats is None:
            text = "No included pixels"
        else:
            decimals = heatmap_decimals(self.current_heatmap)
            text = f"Avg {stats[0]:.{decimals}f}  SD {stats[1]:.{decimals}f}"
        self.heatmap_preview.statistics_label.setText(text)
        self.heatmap_preview.statistics_label.show()
        self._refresh_heatmap_points()

    def _cached_heatmap_values_and_mask(self):
        """Return the displayed values and region mask, cached so cursor tracking stays responsive."""
        if self.current_heatmap not in self.heatmaps:
            return None, None
        key = (self.current_heatmap, self.heatmap_absolute_checkbox.isChecked(), self._heatmap_region())
        cache = self._heatmap_values_cache
        if cache is None or cache[0] != key:
            cache = self._heatmap_values_cache = (key, *self._heatmap_values_and_mask())
        return cache[1], cache[2]

    def _heatmap_cursor_moved(self, position):
        label = self.heatmap_preview.cursor_label
        values, mask = self._cached_heatmap_values_and_mask()
        if position is None or values is None:
            label.hide()
            return
        x, y = position
        if mask is not None and not mask[y, x]:
            value_text = "masked"
        else:
            value_text = f"{values[y, x]:.{heatmap_decimals(self.current_heatmap)}f}"
        label.setText(f"x: {x}  y: {y}  value: {value_text}")
        label.show()

    def _heatmap_point_value(self, point, values, mask):
        """Average the unmasked pixels within the point's radius."""
        x, y, radius = point["x"], point["y"], point["r"]
        top, left = max(0, y - radius), max(0, x - radius)
        window = values[top:y + radius + 1, left:x + radius + 1]
        rows, columns = np.ogrid[top:top + window.shape[0], left:left + window.shape[1]]
        inside = (rows - y) ** 2 + (columns - x) ** 2 <= radius ** 2
        if mask is not None:
            inside &= mask[top:top + window.shape[0], left:left + window.shape[1]]
        included = window[inside]
        included = included[np.isfinite(included)]
        if not included.size:
            return None
        return float(np.mean(included)), float(np.std(included))

    def _heatmap_point_radius_changed(self, radius):
        self.heatmap_preview.set_placing_radius(radius)

    def _place_heatmap_point(self, x, y):
        self.heatmap_add_point_button.setChecked(False)
        point = {"x": x, "y": y, "r": self.heatmap_point_radius_slider.value()}
        card = QFrame()
        card.setObjectName("pointCard")
        card.setFrameShape(QFrame.StyledPanel)
        grid = QGridLayout(card)
        grid.setContentsMargins(6, 4, 6, 6)
        grid.setSpacing(2)
        point["row"] = card
        point["spins"] = {}
        point["title"] = QLabel()
        point["title"].setStyleSheet("font-weight: bold;")
        header = QHBoxLayout()
        header.setSpacing(0)
        header.addWidget(point["title"], 1)
        for symbol, tip, step in (
            ("\u25b2", "Move this point up the list.", -1),
            ("\u25bc", "Move this point down the list.", 1),
            ("\u2715", "Remove this point.", 0),
        ):
            button = QToolButton()
            button.setText(symbol)
            button.setAutoRaise(True)
            button.setToolTip(tip)
            small_font = QFont(button.font())
            small_font.setPointSizeF(max(6.0, self._heatmap_overlay_point_size() * 0.8))
            button.setFont(small_font)
            if step:
                button.clicked.connect(lambda checked=False, p=point, s=step: self._reorder_heatmap_point(p, s))
            else:
                button.clicked.connect(lambda checked=False, p=point: self._remove_heatmap_point(p))
            header.addWidget(button)
        grid.addLayout(header, 0, 0, 1, 3)
        for column, (key, caption, tip) in enumerate((
            ("x", "x pixel", "X position in pixels."),
            ("y", "y pixel", "Y position in pixels."),
            ("r", "radius", "Radius in pixels; 0 uses just the selected pixel."),
        )):
            spin = QSpinBox()
            spin.setRange(0, 1_000_000)
            spin.setValue(point[key])
            spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setMinimumWidth(0)
            spin.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            spin.setToolTip(tip)
            spin.valueChanged.connect(lambda value, p=point, k=key: self._heatmap_point_edited(p, k, value))
            grid.addWidget(QLabel(caption), 1, column, alignment=Qt.AlignHCenter)
            grid.addWidget(spin, 2, column)
            grid.setColumnStretch(column, 1)
            point["spins"][key] = spin
        point["value_label"] = QLabel()
        point["value_label"].setWordWrap(True)
        grid.addWidget(point["value_label"], 3, 0, 1, 3)
        self._heatmap_points.append(point)
        self.heatmap_points_layout.addWidget(card)
        self._selected_heatmap_point = point
        self._refresh_heatmap_points()

    @staticmethod
    def _heatmap_overlay_point_size():
        return HeatmapPreview._overlay_point_size()

    def eventFilter(self, obj, event):
        """Select a point when its card is clicked and deselect when clicking anywhere else outside the heatmap."""
        if event.type() == QEvent.MouseButtonPress and isinstance(obj, QWidget) and obj.window() is self:
            if getattr(self, "_selected_heatmap_point", None) is not None or self._heatmap_points:
                widget = obj
                while widget is not None and widget is not self.heatmap_preview:
                    card_point = next((p for p in self._heatmap_points if p["row"] is widget), None)
                    if card_point is not None:
                        if card_point is not self._selected_heatmap_point:
                            self._selected_heatmap_point = card_point
                            self._refresh_heatmap_points()
                        break
                    widget = widget.parentWidget()
                else:
                    if widget is None and self._selected_heatmap_point is not None:
                        self._selected_heatmap_point = None
                        self._refresh_heatmap_points()
        return super().eventFilter(obj, event)

    def _select_heatmap_point(self, index):
        self._selected_heatmap_point = self._heatmap_points[index] if 0 <= index < len(self._heatmap_points) else None
        self._refresh_heatmap_points()

    def _move_heatmap_point(self, index, x, y):
        if 0 <= index < len(self._heatmap_points):
            point = self._heatmap_points[index]
            point["x"], point["y"] = x, y
            for key in ("x", "y"):
                spin = point["spins"][key]
                blocked = spin.blockSignals(True)
                spin.setValue(point[key])
                spin.blockSignals(blocked)
            self._refresh_heatmap_points()

    def _reorder_heatmap_point(self, point, step):
        index = self._heatmap_points.index(point)
        target = index + step
        if not 0 <= target < len(self._heatmap_points):
            return
        self._heatmap_points[index], self._heatmap_points[target] = self._heatmap_points[target], point
        self.heatmap_points_layout.insertWidget(target, point["row"])
        self._refresh_heatmap_points()

    def _heatmap_point_edited(self, point, key, value):
        point[key] = value
        self._refresh_heatmap_points()

    def _remove_heatmap_point(self, point):
        if self._selected_heatmap_point is point:
            self._selected_heatmap_point = None
        self._heatmap_points.remove(point)
        self.heatmap_points_layout.removeWidget(point["row"])
        point["row"].deleteLater()
        self._refresh_heatmap_points()

    def _refresh_heatmap_points(self):
        """Recompute every point's value for the current heatmap and redraw the markers."""
        if not hasattr(self, "heatmap_preview"):
            return
        values, mask = self._cached_heatmap_values_and_mask()
        dp = heatmap_decimals(self.current_heatmap)
        for index, point in enumerate(self._heatmap_points, start=1):
            if values is not None:
                height, width = values.shape[:2]
                for key, limit in (("x", width - 1), ("y", height - 1)):
                    point[key] = min(point[key], limit)
                    spin = point["spins"][key]
                    blocked = spin.blockSignals(True)
                    spin.setMaximum(limit)
                    spin.setValue(point[key])
                    spin.blockSignals(blocked)
                stats = self._heatmap_point_value(point, values, mask)
                channel = self.heatmap_channels.get(self.current_heatmap)
                if channel is not None and stats is not None:
                    before = self._heatmap_point_value(point, channel[0], mask)
                    after = self._heatmap_point_value(point, channel[1], mask)
                    text = (
                        f"Before {before[0]:.{dp}f}  SD {before[1]:.{dp}f}\n"
                        f"After {after[0]:.{dp}f}  SD {after[1]:.{dp}f}\n"
                        f"Change {stats[0]:.{dp}f}  SD {stats[1]:.{dp}f}"
                    )
                else:
                    text = None
            else:
                stats = None
                text = None
            if text is None:
                text = "No unmasked pixels" if stats is None else f"Avg {stats[0]:.{dp}f}  SD {stats[1]:.{dp}f}"
            point["title"].setText(f"Point {index}")
            point["value_label"].setText(text)
            point["row"].setStyleSheet(
                "#pointCard { border: 2px solid #ffb000; }" if point is self._selected_heatmap_point else ""
            )
        self.heatmap_no_points_label.setVisible(not self._heatmap_points)
        self._update_export_points_button()
        selected = (
            self._heatmap_points.index(self._selected_heatmap_point)
            if self._selected_heatmap_point in self._heatmap_points else None
        )
        self.heatmap_preview.set_points([(p["x"], p["y"], p["r"]) for p in self._heatmap_points], selected)

    def _reset_heatmap_zoom(self):
        if not self.heatmap_preview._base_pixmap.isNull():
            self.heatmap_preview._auto_fit_zoom = True
            self.heatmap_preview._apply_fit_zoom()
            self.heatmap_preview._refresh_zoomed_pixmap()

    def dict_to_string(self, d, indent=" "*4, section_break="", _level=0):
        """Convert a nested dict to an indented string.

        Keys with dict values become headers ("key:") with their children
        indented beneath them. Any other value is written inline ("key: value").
        """
        pad = indent * _level
        blocks = []
        for key, value in d.items():
            if isinstance(value, dict):
                block = f"{pad}{key}:"
                if value:
                    block += "\n" + self.dict_to_string(value, indent, section_break, _level + 1)
            else:
                block = f"{pad}{key}: {value}"
            blocks.append(block)

        separator = f"\n{section_break}\n" if _level == 0 else "\n"
        return separator.join(blocks)

    def analyze_images(self):
        """Start the comparison for the loaded images."""
        if self._analysis_thread is not None or not self.analyze_button.isEnabled():
            return
        if not self._images_ready() or any(self.images[key].pixels.get("rgb") is None for key in self._active_image_keys()):
            QMessageBox.warning(self, "Missing input", "Load the selected images before running the analysis.")
            return
        normal_maps = self.analysis_mode == AnalysisMode.NORMAL_MAPS
        if normal_maps and not enabled_normal_metrics(self.analysis_options):
            QMessageBox.warning(self, "Missing normal map metric", "Select at least one normal map metric.")
            return
        if (not normal_maps and self.analysis_options.per_pixel_comparison
                and not self.analysis_options.heatmap_metrics):
            QMessageBox.warning(self, "Missing heatmap comparison", "Select at least one heatmap comparison.")
            return

        self._analysis_tab_states = {
            tab: self._tab_content_enabled(tab)
            for tab in (self.load_tab, self.mask_tab, self.check_alignment_tab)
        }
        for tab in self._analysis_tab_states:
            self._set_tab_content_enabled(tab, False, suspended=True)
        self.analysis_settings_group.setEnabled(False)
        self.analyze_button.setEnabled(False)
        self.status_label.setText("Analysis in progress. The previous report remains visible until it completes.")

        self._analysis_thread = AnalysisThread(
            [self.images[key] for key in self._before_ids()],
            [self.images[key] for key in self._after_ids()],
            self.analysis_options,
            self,
        )
        self._analysis_started_mask_revision = self._mask_revision
        self._analysis_started_input_revision = self._input_revision
        self._begin_progress(self._analysis_thread, self.cancel_analysis, "Starting analysis...")
        self._analysis_thread.progress.connect(self._analysis_progress)
        self._analysis_thread.finished.connect(self._analysis_finished)
        self._analysis_thread.start()
        self._refresh_disabled_tooltips()

    def cancel_analysis(self):
        """Request cooperative cancellation of the current analysis."""
        if self._analysis_thread is None:
            return
        self._analysis_thread.cancel_requested.set()
        if self._progress_thread is self._analysis_thread:
            self.cancel_progress_button.setEnabled(False)
            self.unified_progress_label.setText("Cancelling analysis...")
        self._refresh_disabled_tooltips()

    @Slot(int, int, str)
    def _analysis_progress(self, task, total, description):
        """Display the current analysis stage and estimated midpoint progress."""
        if self._analysis_thread is not None and self._analysis_thread.cancel_requested.is_set():
            return
        suffix = " (closing when finished)" if self._close_after_analysis else ""
        if self._progress_thread is self._analysis_thread:
            self.unified_progress_bar.setValue(((2 * task - 1) * 100 + total) // (2 * total))
            self.unified_progress_label.setText(f"{description} ({task}/{total}).{suffix}")

    def _analysis_finished(self):
        """Publish successful results and restore controls after the worker finishes."""
        thread = self._analysis_thread
        self._analysis_thread = None
        self.analysis_settings_group.setEnabled(True)
        self.analyze_button.setEnabled(True)
        for tab, enabled in self._analysis_tab_states.items():
            self._set_tab_content_enabled(tab, enabled)
        try:
            if thread.error is not None:
                raise RuntimeError(thread.error)
            if thread.cancel_requested.is_set():
                self.status_label.setText("Analysis cancelled. The previous report is unchanged.")
                if self._progress_thread is thread:
                    self.unified_progress_label.setText("Analysis cancelled.")
                return
            summary_lines = self.dict_to_string(thread.result, indent=" "*4, section_break="\n"+("-" * 64)+"\n")
            self._set_heatmap_results(
                thread.heatmaps, thread.heatmap_masks, thread.options, thread.heatmap_statistics,
                thread.heatmap_channels,
            )
            self.report.setPlainText(summary_lines + "\n")
            self._analysis_result = thread.result
            self._analysis_table = thread.table_rows
            self._analysis_table_columns = thread.table_columns
            self._analysis_image_rows = thread.image_rows
            self._analysis_time = datetime.now()
            self._update_export_actions()
            self._analysis_snapshot = thread.options.to_dict()
            self._analysis_mask_revision = self._analysis_started_mask_revision
            self._analysis_input_revision = self._analysis_started_input_revision
            noun = "normal map" if thread.normal_maps else "image"
            if not thread.after_images:
                noun = noun if len(thread.before_images) == 1 else noun + "s"
                self.status_label.setText(f"Analysis complete. The report describes the {noun}.")
            else:
                self.status_label.setText(f"Analysis complete. The report compares the before and after {noun}s.")
            if self._progress_thread is thread:
                self.unified_progress_bar.setValue(100)
                self.unified_progress_label.setText(f"Analysis complete ({thread.total_tasks}/{thread.total_tasks}).")
            for tab in (self.image_results_tab,):
                self._set_tab_content_enabled(tab, True)
        except Exception as exc:
            self.status_label.setText("Analysis failed. The previous report is unchanged.")
            if self._progress_thread is thread:
                self.unified_progress_label.setText("Analysis failed.")
            self._finish_progress(thread)
            QMessageBox.critical(self, "Analysis failed", f"Unable to analyze the images:\n{exc}")
        finally:
            self._finish_progress(thread)
            self._refresh_disabled_tooltips()
            thread.deleteLater()
            if self._close_after_analysis:
                self.close()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Set application icon (appears in taskbar and window)
    icon_path = get_icon_path()
    if icon_path:
        app.setWindowIcon(QIcon(str(icon_path)))
    
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
