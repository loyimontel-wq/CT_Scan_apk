import dataclasses
import datetime
import time
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QFrame,
    QGridLayout,
    QSplitter,
    QVBoxLayout,
    QWidget,
    QDockWidget,
    QToolBar,
    QMessageBox,
    QHBoxLayout,
    QPushButton,
    QSlider,
    QDoubleSpinBox,
    QCheckBox,
    QGroupBox,
    QRadioButton,
    QFormLayout,
    QSpinBox,
    QComboBox,
    QLineEdit,
    QProgressBar,
    QScrollArea,
)
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
import numpy as np

from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPixmap, QShortcut

from ctscan import jobs, parallel, viewing
from ctscan import reconstruction as rec
from ctscan.export import (
    find_saved_volume,
    list_runs,
    load_saved_volume,
    new_run_folder,
    save_volume,
)
from ctscan.gui import theme
from ctscan.gui.viewer import ImageViewer, ZoomLabel  # noqa: F401
from ctscan.gui.widgets import CollapsibleSection, NavTabs
from ctscan.io.projections import load_projection


class JobWorker(QThread):
    """Runs one function from ctscan.jobs off the GUI thread.

    `function(progress, cancelled)` is called in the thread; `progress` and
    `cancelled` are the callbacks the jobs functions expect.
    """

    progress = Signal(str, int, int)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self._function = function
        self._cancel_requested = False

    def request_cancel(self):
        self._cancel_requested = True

    def is_cancel_requested(self):
        return self._cancel_requested

    def run(self):
        try:
            result = self._function(
                self.progress.emit,
                self.is_cancel_requested,
            )
        except jobs.JobCancelled:
            self.cancelled.emit()
            return
        except Exception as error:
            self.failed.emit(str(error) or type(error).__name__)
            return

        self.succeeded.emit(result)


class SliceLineLabel(QLabel):
    """Shows the projection thumbnail. Click or drag up and down to move the
    slice line; emits the vertical position as a fraction (0 = top, 1 = bottom)
    of the displayed image."""

    rowChanged = Signal(float)

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.SizeVerCursor)

    def mousePressEvent(self, event):
        self._report(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._report(event)

    def _report(self, event):

        pixmap = self.pixmap()

        if pixmap is None or pixmap.isNull() or pixmap.height() <= 1:
            return

        top = (self.height() - pixmap.height()) / 2.0
        fraction = (event.position().y() - top) / pixmap.height()

        self.rowChanged.emit(min(max(fraction, 0.0), 1.0))


class CTScanWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        # Main window configuration
        self.setWindowTitle("CT Reconstruction")
        self.resize(1440, 860)
        self.setMinimumSize(1000, 640)

        # Current scan information
        self.xtekct_path = None
        self.scan_directory = None
        self.xtekct_data = None
        self.scan = None
        self.projection_files = []
        self.angle_file = None
        self.angle_data = None
        self.projection_set = None
        self.projection_index = 0

        # Background job and reconstruction state
        self.worker = None
        self._job_success_handler = None
        self.recon_result = None
        self.recon_grey_range = (0.0, 1.0)
        self.recon_result_first_row = 0
        self.recon_settings_used = None
        self.preview_result = None
        self.preview_valid = False
        self.candidates = []
        self.best_candidate = 0
        self.approved_offset = None
        self.thumb_source = None
        self.thumb_base = None
        self.displayed_float_image = None
        self.grey_auto = True
        self._setting_grey = False
        self._populating_candidates = False
        self.candidate_row = 0
        self.air_level = None
        self.last_cor_estimate = None

        # Build the application interface
        self.create_menu()
        self.create_main_layout()

        # Initial application status
        self.set_status("Ready - No scan loaded")

    def create_menu(self):

        menu_bar = self.menuBar()

        # File menu
        file_menu = menu_bar.addMenu("File")

        file_menu.addAction(
            "Load CT Scan...",
            self.select_xtekct_file,
        )

        file_menu.addSeparator()

        file_menu.addAction(
            "Exit",
            self.close,
        )

        # Tools menu
        tools_menu = menu_bar.addMenu("Tools")

        # Help menu
        help_menu = menu_bar.addMenu("Help")

    def create_main_layout(self):

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # The progress bar and the run buttons live in the bottom bar, so it
        # is built before the pages that used to hold them.
        action_bar = self.create_action_bar()

        # RIGHT: the image viewer (toolbar, zoomable canvas, information)
        self.image_viewer = ImageViewer()
        self.viewer_label = self.image_viewer.canvas
        self.viewer = self.image_viewer

        self.image_viewer.preview_button.clicked.connect(self.start_preview)
        self.image_viewer.fullscreenToggled.connect(self.toggle_fullscreen)

        # LEFT: navigation pages
        self.tabs = NavTabs(self)

        self.tabs.addTab(
            self.create_image_tab(), "Image", theme.make_icon("image")
        )
        self.tabs.addTab(
            self.create_cor_tab(), "Centre of rotation", theme.make_icon("cor")
        )

        setup_tab = QWidget()
        setup_layout = QVBoxLayout(setup_tab)

        self.setup_info = QLabel(
            "Load a CT scan to view its metadata."
        )
        self.setup_info.setWordWrap(True)

        setup_layout.addWidget(self.setup_info)
        setup_layout.addStretch()

        self.tabs.addTab(setup_tab, "Setup", theme.make_icon("setup"))
        self.tabs.addTab(
            self.create_calibration_tab(),
            "Calibration",
            theme.make_icon("calibration"),
        )
        self.tabs.addTab(
            self.create_volume_tab(), "Volume", theme.make_icon("volume")
        )

        # navigation bar across the top
        self.nav_widget = QWidget()
        nav_layout = QHBoxLayout(self.nav_widget)
        nav_layout.setContentsMargins(12, 10, 12, 0)
        nav_layout.addWidget(self.tabs.bar)
        nav_layout.addStretch(1)

        # left column: scan information above the active page
        self.left_panel = QWidget()
        left = QVBoxLayout(self.left_panel)
        left.setContentsMargins(12, 12, 6, 12)
        left.setSpacing(10)
        left.addWidget(self.create_scan_info_section())
        left.addWidget(self.tabs.stack, 1)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 12, 12, 12)
        right_layout.addWidget(self.image_viewer)

        self.splitter = QSplitter()
        self.splitter.addWidget(self.left_panel)
        self.splitter.addWidget(right)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setStretchFactor(0, 46)
        self.splitter.setStretchFactor(1, 54)
        self.splitter.setSizes([46, 54])

        root.addWidget(self.nav_widget)
        root.addWidget(self.splitter, 1)
        root.addWidget(action_bar)

        self.setCentralWidget(central)

        self.binning_input.valueChanged.connect(self.update_scan_info)

        QShortcut(QKeySequence("Esc"), self).activated.connect(
            self.leave_fullscreen
        )

        self.connect_preview_signals()
        self.refresh_buttons()

    def create_main_layout(self):

        # ---------------------------------------------------------
        # Main image viewer
        # ---------------------------------------------------------

        self.image_viewer = ImageViewer()
        self.viewer_label = self.image_viewer.canvas
        self.viewer = self.image_viewer

        self.image_viewer.preview_button.clicked.connect(
            self.start_preview
        )

        self.image_viewer.fullscreenToggled.connect(
            self.toggle_fullscreen
        )

        # ---------------------------------------------------------
        # Workspace pages
        # ---------------------------------------------------------

        self.tabs = NavTabs(self)

        self.tabs.addTab(
            self.create_image_tab(),
            "Inspection",
            theme.make_icon("image")
        )

        self.tabs.addTab(
            self.create_cor_tab(),
            "Reconstruction",
            theme.make_icon("cor")
        )

        setup_tab = QWidget()
        setup_layout = QVBoxLayout(setup_tab)

        self.setup_info = QLabel(
            "Load a CT scan to view its metadata."
        )
        self.setup_info.setWordWrap(True)

        setup_layout.addWidget(self.setup_info)
        setup_layout.addStretch()

        self.tabs.addTab(
            setup_tab,
            "Setup",
            theme.make_icon("setup")
        )

        self.tabs.addTab(
            self.create_calibration_tab(),
            "Calibration",
            theme.make_icon("calibration")
        )

        self.tabs.addTab(
            self.create_volume_tab(),
            "Volume",
            theme.make_icon("volume")
        )

        # Analysis is a placeholder until its tools are implemented.
        analysis_tab = QWidget()
        analysis_layout = QVBoxLayout(analysis_tab)

        analysis_title = QLabel("Reconstruction Analysis")
        analysis_title.setStyleSheet(
            "font-size: 16pt; font-weight: 600;"
        )

        analysis_description = QLabel(
            "Analysis tools will be available here. "
            "This workspace is reserved for measurements, "
            "image statistics and reconstruction inspection."
        )
        analysis_description.setWordWrap(True)

        analysis_layout.addWidget(analysis_title)
        analysis_layout.addWidget(analysis_description)
        analysis_layout.addStretch()

        self.tabs.addTab(
            analysis_tab,
            "Analysis",
            theme.make_icon("info")
        )

        # ---------------------------------------------------------
        # Top workspace toolbar
        # ---------------------------------------------------------

        self.workspace_toolbar = QToolBar("Workspaces", self)
        self.workspace_toolbar.setObjectName("workspaceToolbar")
        self.workspace_toolbar.setMovable(False)
        self.workspace_toolbar.setFloatable(False)

        # Reuse the existing navigation tabs.
        self.workspace_toolbar.addWidget(self.tabs.bar)

        self.addToolBar(
            Qt.ToolBarArea.TopToolBarArea,
            self.workspace_toolbar
        )

        # ---------------------------------------------------------
        # LEFT: Project explorer
        # ---------------------------------------------------------

        self.left_panel = QWidget()
        project_layout = QVBoxLayout(self.left_panel)

        project_layout.setContentsMargins(10, 10, 10, 10)
        project_layout.setSpacing(12)

        project_heading = QLabel("PROJECT EXPLORER")
        project_heading.setStyleSheet(
            "font-weight: 700; color: #2EA8E6; "
            "letter-spacing: 1px;"
        )

        project_description = QLabel(
            "Loaded scan and acquisition information"
        )
        project_description.setWordWrap(True)
        project_description.setStyleSheet(
            f"color: {theme.TEXT_SECONDARY};"
        )

        project_layout.addWidget(project_heading)
        project_layout.addWidget(project_description)

        self.scan_info_section = self.create_scan_info_section()
        project_layout.addWidget(self.scan_info_section)

        project_layout.addStretch()

        self.project_dock = QDockWidget(
            "Project Explorer",
            self
        )
        self.project_dock.setObjectName("projectDock")
        self.project_dock.setWidget(self.left_panel)

        self.project_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea |
            Qt.DockWidgetArea.RightDockWidgetArea
        )

        self.project_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QDockWidget.DockWidgetFeature.DockWidgetFloatable |
            QDockWidget.DockWidgetFeature.DockWidgetClosable
        )

        self.addDockWidget(
            Qt.DockWidgetArea.LeftDockWidgetArea,
            self.project_dock
        )

        # ---------------------------------------------------------
        # RIGHT: Contextual workspace settings
        # ---------------------------------------------------------

        self.settings_dock = QDockWidget(
            "Workspace Properties",
            self
        )
        self.settings_dock.setObjectName("settingsDock")

        self.settings_dock.setWidget(self.tabs.stack)

        self.settings_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea |
            Qt.DockWidgetArea.RightDockWidgetArea
        )

        self.settings_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QDockWidget.DockWidgetFeature.DockWidgetFloatable |
            QDockWidget.DockWidgetFeature.DockWidgetClosable
        )

        self.addDockWidget(
            Qt.DockWidgetArea.RightDockWidgetArea,
            self.settings_dock
        )

        # ---------------------------------------------------------
        # CENTRE: Main image viewing area
        # ---------------------------------------------------------

        self.setCentralWidget(self.image_viewer)

        # ---------------------------------------------------------
        # BOTTOM: Processing and status panel
        # ---------------------------------------------------------

        action_bar = self.create_action_bar()

        self.processing_dock = QDockWidget(
            "Processing and Status",
            self
        )
        self.processing_dock.setObjectName("processingDock")
        self.processing_dock.setWidget(action_bar)

        self.processing_dock.setAllowedAreas(
            Qt.DockWidgetArea.BottomDockWidgetArea
        )

        self.processing_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable |
            QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )

        self.addDockWidget(
            Qt.DockWidgetArea.BottomDockWidgetArea,
            self.processing_dock
        )

        # ---------------------------------------------------------
        # Initial panel sizes
        # ---------------------------------------------------------

        self.resizeDocks(
            [self.project_dock, self.settings_dock],
            [260, 350],
            Qt.Orientation.Horizontal
        )

        self.resizeDocks(
            [self.processing_dock],
            [100],
            Qt.Orientation.Vertical
        )

        # Keep the existing navigation references working.
        self.nav_widget = self.workspace_toolbar
        self.splitter = None

        # ---------------------------------------------------------
        # Existing application connections
        # ---------------------------------------------------------

        self.binning_input.valueChanged.connect(
            self.update_scan_info
        )

        QShortcut(
            QKeySequence("Esc"),
            self
        ).activated.connect(self.leave_fullscreen)

        self.connect_preview_signals()
        self.refresh_buttons()

        self.setStatusBar(self.statusBar())

    # ------------------------------------------------------------------
    # Scan information, bottom bar, full screen
    # ------------------------------------------------------------------
    def create_scan_info_section(self):

        self.scan_info_section = CollapsibleSection(
            "Scan information", expanded=True
        )

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)

        self.info_values = {}

        rows = (
            ("file", "Scan file"),
            ("projections", "Projections"),
            ("angles", "Angular range"),
            ("detector", "Detector"),
            ("voxel", "Voxel size"),
            ("volume", "Volume"),
        )

        for row, (key, title) in enumerate(rows):
            name = QLabel(title)
            name.setStyleSheet(f"color: {theme.TEXT_SECONDARY};")
            value = QLabel("-")
            value.setWordWrap(True)
            value.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            grid.addWidget(name, row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(value, row, 1)
            self.info_values[key] = value

        self.scan_info_section.body.addLayout(grid)

        return self.scan_info_section

    def update_scan_info(self, *_):

        values = self.info_values

        def set_all(text):
            for label in values.values():
                label.setText(text)

        if self.scan is None or self.xtekct_data is None:
            set_all("-")
            return

        xtekct = self.xtekct_data
        pset = self.projection_set

        values["file"].setText(self.xtekct_path.name)

        matched = len(pset.files) if pset is not None else 0
        values["projections"].setText(
            f"{matched} matched ({len(self.projection_files)} TIFF files)"
        )

        try:
            angles = pset.angles
            values["angles"].setText(
                f"{float(angles.min()):.2f} to {float(angles.max()):.2f} deg "
                f"({rec.calculate_scan_coverage(angles):.1f} deg covered)"
            )
        except Exception:
            values["angles"].setText("-")

        try:
            values["detector"].setText(
                f"{int(xtekct['DetectorPixelsX'])} x "
                f"{int(xtekct['DetectorPixelsY'])} px, "
                f"{float(xtekct['DetectorPixelSizeX']):g} mm pixels"
            )
        except Exception:
            values["detector"].setText("-")

        try:
            binning = self.binning_input.value()
            geometry = rec.create_cone_beam_geometry(xtekct, binning=binning)
            grid = rec.default_reconstruction_grid(geometry)

            values["voxel"].setText(
                f"{geometry.virtual_pixel_size_x * 1000:.1f} um "
                f"(binning {binning}x)"
            )
            values["volume"].setText(
                f"{grid.width} x {grid.height} x "
                f"{geometry.detector_pixels_y} voxels"
            )
        except Exception:
            values["voxel"].setText("-")
            values["volume"].setText("-")

    def create_action_bar(self):

        bar = QFrame()
        bar.setObjectName("actionBar")

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(14)

        self.status_icon = QLabel()
        self.status_icon.setFixedSize(20, 20)

        self.status_text = QLabel("Ready")
        self.status_text.setObjectName("statusText")

        self.progress_label = QLabel("Idle")
        self.progress_label.setObjectName("progressText")
        self.progress_label.setMinimumWidth(1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)

        progress_box = QWidget()
        progress_layout = QVBoxLayout(progress_box)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        progress_layout.setSpacing(4)
        progress_layout.addWidget(self.progress_label)
        progress_layout.addWidget(self.progress_bar)

        self.bottom_preview_button = QPushButton("Show preview")
        self.bottom_preview_button.setEnabled(False)
        self.bottom_preview_button.clicked.connect(self.start_preview)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_job)

        self.reconstruct_button = QPushButton("Run reconstruction")
        self.reconstruct_button.setProperty("class", "primary")
        self.reconstruct_button.setIcon(theme.make_icon("play", "#FFFFFF"))
        self.reconstruct_button.setEnabled(False)
        self.reconstruct_button.clicked.connect(self.start_reconstruction)

        layout.addWidget(self.status_icon)
        layout.addWidget(self.status_text, 2)
        layout.addWidget(progress_box, 3)
        layout.addWidget(self.bottom_preview_button)
        layout.addWidget(self.cancel_button)
        layout.addWidget(self.reconstruct_button)

        return bar

    def set_status(self, text, kind=None):

        """Message in the bottom bar. The colour of the dot follows the text
        unless `kind` ("ok", "busy", "warning", "error") is given."""

        if kind is None:
            lowered = str(text).lower()

            if "fail" in lowered or "error" in lowered:
                kind = "error"
            elif "cancel" in lowered:
                kind = "warning"
            elif str(text).rstrip().endswith("..."):
                kind = "busy"
            else:
                kind = "ok"

        colour = {
            "ok": theme.SUCCESS,
            "busy": theme.HIGHLIGHT,
            "warning": theme.WARNING,
            "error": theme.ERROR,
        }.get(kind, theme.SUCCESS)

        self.status_icon.setPixmap(
            theme.make_icon("dot", colour, 20).pixmap(20, 20)
        )
        self.status_text.setText(str(text))
        self.status_text.setToolTip(str(text))

        
    def toggle_fullscreen(self, on):

        if on:
            self._was_maximized = self.isMaximized()

            self.project_dock.hide()
            self.settings_dock.hide()
            self.processing_dock.hide()
            self.workspace_toolbar.hide()
            self.menuBar().hide()

            self.showFullScreen()

        else:
            self.menuBar().show()
            self.workspace_toolbar.show()

            self.project_dock.show()
            self.settings_dock.show()
            self.processing_dock.show()

            if getattr(self, "_was_maximized", False):
                self.showMaximized()
            else:
                self.showNormal()


    def leave_fullscreen(self):

        if self.image_viewer.fullscreen_button.isChecked():
            self.image_viewer.fullscreen_button.setChecked(False)

    def create_calibration_tab(self):

        content = QWidget()
        layout = QVBoxLayout(content)

        white_group = QGroupBox("White level (air)")
        white_form = QFormLayout(white_group)

        self.i0_input = QDoubleSpinBox()
        self.i0_input.setRange(1.0, 1000000.0)
        self.i0_input.setDecimals(0)
        self.i0_input.setValue(60000.0)

        self.air_label = QLabel("Air level: load a scan")
        self.air_label.setWordWrap(True)

        self.use_air_button = QPushButton("Use measured air level")
        self.use_air_button.setEnabled(False)
        self.use_air_button.clicked.connect(self.use_measured_air_level)

        white_form.addRow("White level (I0):", self.i0_input)
        white_form.addRow(self.air_label)
        white_form.addRow(self.use_air_button)

        layout.addWidget(white_group)

        bh_group = QGroupBox("Beam hardening correction")
        bh_form = QFormLayout(bh_group)

        self.bh_input = QDoubleSpinBox()
        self.bh_input.setRange(0.0, 1.0)
        self.bh_input.setDecimals(3)
        self.bh_input.setSingleStep(0.005)
        self.bh_input.setValue(0.0)

        bh_note = QLabel(
            "0 = off. A polychromatic beam under-measures thick or dense "
            "paths, which makes the middle of an object too dark (cupping) "
            "and puts dark streaks between dense parts. A small value, "
            "typically 0.01 to 0.05, flattens that. Raise it in small steps, "
            "Preview the slice each time, and stop when the inside of a "
            "uniform region is flat."
        )
        bh_note.setWordWrap(True)

        bh_form.addRow("Strength:", self.bh_input)
        bh_form.addRow(bh_note)

        layout.addWidget(bh_group)
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)

        return scroll

    def create_placeholder_tab(self, description):

        # Create an empty tab with an explanatory label
        tab = QWidget()
        layout = QVBoxLayout(tab)

        label = QLabel(description)
        label.setWordWrap(True)

        layout.addWidget(label)
        layout.addStretch()

        return tab

    # ------------------------------------------------------------------
    # Viewer
    # ------------------------------------------------------------------
    def show_gray_image(self, display_image):

        # Convert an 8-bit NumPy array into a Qt image
        display_image = np.ascontiguousarray(display_image)
        height, width = display_image.shape

        qt_image = QImage(
            display_image.data,
            width,
            height,
            display_image.strides[0],
            QImage.Format.Format_Grayscale8,
        ).copy()

        # Store the original image for future resizing
        self.original_pixmap = QPixmap.fromImage(qt_image)

        self.image_viewer.set_info(dims=f"{width} x {height} px")

        # Display the image at the current viewer size
        self.update_viewer_image()

    def display_projection(self, projection_file):

        # 1. Load the TIFF projection
        image = load_projection(projection_file)

        # 2. Ignore zero-valued border pixels when calculating contrast
        valid_pixels = image[image > 0]

        if valid_pixels.size == 0:
            raise ValueError("Projection contains no non-zero pixels.")

        # 3. Calculate display brightness limits
        low, high = np.percentile(valid_pixels, [1, 99])

        if high <= low:
            raise ValueError("Projection has insufficient intensity variation.")

        # 4. Convert the 16-bit image into an 8-bit display image
        display_image = np.clip(
            (image.astype(np.float32) - low) / (high - low) * 255,
            0,
            255,
        ).astype(np.uint8)

        # 5. Show it
        self.displayed_float_image = None
        self.show_gray_image(display_image)

        self.image_viewer.set_info(
            slice_text="Projection",
            value_text=(
                f"display range {low:.0f} to {high:.0f} counts "
                f"(raw detector values)"
            ),
        )

    def display_reconstruction_slice(self, index):

        if self.recon_result is None:
            return

        volume = self.recon_result.volume

        if not 0 <= index < volume.shape[0]:
            return

        self.show_float_image(volume[index], recompute_window=False)

        self.sync_slice_height(index)

        height_mm = self.slice_height_mm(index)

        self.slice_label.setText(
            f"Slice {index + 1} / {volume.shape[0]}    "
            f"z = {height_mm:+.3f} mm"
        )

        voxel = self.recon_result.voxel_mm
        rows, columns = volume.shape[1], volume.shape[2]

        self.image_viewer.set_info(
            slice_text=(
                f"Slice {index + 1} / {volume.shape[0]}    "
                f"z = {height_mm:+.3f} mm"
            ),
            dims=(
                f"{columns} x {rows} px  "
                f"({columns * voxel:.2f} x {rows * voxel:.2f} mm, "
                f"voxel {voxel * 1000:.1f} um)"
            ),
        )

    def slice_height_mm(self, index):

        geometry = self.recon_result.geometry
        first_row = self.recon_result_first_row

        return (
            (geometry.detector_center_y - (first_row + index))
            * geometry.virtual_pixel_size_y
        )

    def update_viewer_image(self):

        if not hasattr(self, "original_pixmap"):
            return

        self.viewer_label.set_source(self.original_pixmap)

    def update_projection(self, index):

        if self.projection_set is None:
            return

        if not 0 <= index < len(self.projection_set.files):
            return

        # Get the selected projection information
        projection_file = self.projection_set.files[index]
        projection_number = self.projection_set.projection_numbers[index]
        angle = self.projection_set.angles[index]

        # Display the selected TIFF
        self.display_projection(projection_file)

        self.image_viewer.set_info(
            slice_text=(
                f"Projection {projection_number} / "
                f"{len(self.projection_set.files)}   {angle:.2f} deg"
            )
        )

        # Update the information label
        self.projection_info.setText(
            f"Projection: {projection_number} / "
            f"{len(self.projection_set.files)}    "
            f"Angle: {angle:.3f}°"
        )

        # Update navigation buttons
        self.previous_button.setEnabled(index > 0)

        self.next_button.setEnabled(
            index < len(self.projection_set.files) - 1
        )

        # Store the current array index
        self.projection_index = index

    def previous_projection(self):

        if self.projection_index > 0:
            self.projection_slider.setValue(
                self.projection_index - 1
            )

    def next_projection(self):

        if self.projection_index < len(self.projection_set.files) - 1:
            self.projection_slider.setValue(
                self.projection_index + 1
            )

    # ------------------------------------------------------------------
    # Loading a scan
    # ------------------------------------------------------------------
    def select_xtekct_file(self):

        if self.is_busy():
            QMessageBox.information(
                self,
                "Busy",
                "Wait for the running job to finish, or cancel it, "
                "before loading another scan.",
            )
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select XTekCT File",
            "",
            "XTekCT Files (*.xtekct);;All Files (*)",
        )

        if not file_path:
            return

        try:
            # Find the projections, angles and geometry of this scan
            scan = jobs.load_scan(file_path)

        except Exception as error:

            QMessageBox.critical(
                self,
                "Scan Loading Error",
                str(error),
            )

            self.set_status(
                "Scan loading failed"
            )

            return

        # Store the selected scan
        self.scan = scan
        self.xtekct_path = scan.xtekct_path
        self.scan_directory = scan.scan_directory
        self.xtekct_data = scan.xtekct
        self.projection_files = scan.projection_files
        self.angle_file = scan.angle_file
        self.angle_data = scan.angle_data
        self.projection_set = scan.projection_set
        self.projection_index = 0

        # Forget results that belonged to the previous scan
        self.clear_reconstruction()
        self.reset_preview_state()
        self.last_cor_estimate = None
        self.cor_estimate_label.setText("No estimate yet.")
        self.use_estimate_button.setEnabled(False)

        # Update COR values from scan metadata
        self.update_cor_metadata()

        # Reset navigation controls
        self.projection_slider.setRange(0, 0)
        self.projection_slider.setEnabled(False)

        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)

        self.projection_info.setText("No projection selected")

        try:
            # Initialise projection navigation
            if self.projection_set is not None and self.projection_set.files:

                total = len(self.projection_set.files)

                self.projection_slider.setRange(0, total - 1)
                self.projection_slider.setEnabled(True)

                # Display the first matched projection
                self.update_projection(0)

            elif self.angle_file is not None:
                self.projection_info.setText(
                    "No matched projections available"
                )

        except Exception as error:
            self.projection_info.setText(
                f"Could not display projection: {error}"
            )

        self.setup_info.setText(self.build_setup_text(scan))

        # Prepare the Volume tab for this scan
        self.prepare_volume_controls(scan)
        self.prepare_cor_controls(scan)
        self.update_scan_info()
        self.refresh_buttons()

        # Update application status
        self.set_status(
            f"Scan loaded | {len(self.projection_files)} TIFF files found | "
            f"{scan.n_matched} matched to angles"
        )

        if scan.warnings:
            QMessageBox.warning(
                self,
                "Check this scan",
                "\n".join(scan.warnings),
            )

    def build_setup_text(self, scan):

        # Parameters to display in the Setup tab
        display_keys = [
            "XraykV",
            "Target",
            "Projections",
            "Frames",
            "Exposure",
            "SrcToObject",
            "SrcToDetector",
            "DetectorPixelsX",
            "DetectorPixelsY",
            "DetectorPixelSizeX",
            "DetectorPixelSizeY",
            "VoxelsX",
            "VoxelsY",
            "VoxelsZ",
            "WhiteLevel",
            "CentreOfRotationTop",
            "CentreOfRotationBottom",
        ]

        # Build scan information
        lines = [
            f"Scan file: {scan.xtekct_path.name}",
            f"Scan folder: {scan.scan_directory}",
            "",
            "ACQUISITION AND GEOMETRY",
            "------------------------",
        ]

        for key in display_keys:
            if key in scan.xtekct:
                lines.append(
                    f"{key}: {scan.xtekct[key]}"
                )

        # Projection information
        lines.extend([
            "",
            "PROJECTION DATA",
            "---------------",
            f"TIFF files found: {len(scan.projection_files)}",
        ])

        if scan.angle_file is not None:

            pset = scan.projection_set

            lines.extend([
                f"Angle file: {scan.angle_file.name}",
                f"Angle records: {len(scan.angle_data.angles)}",
                f"Matched projections: {len(pset.files)}",
                f"Missing TIFF numbers: "
                f"{len(pset.missing_tiff_numbers)}",
                f"Unmatched TIFF numbers: "
                f"{len(pset.unmatched_tiff_numbers)}",
                f"Duplicate TIFF numbers: "
                f"{len(pset.duplicate_tiff_numbers)}",
                f"Duplicate angle numbers: "
                f"{len(pset.duplicate_angle_numbers)}",
                f"Malformed angle rows: "
                f"{len(scan.angle_data.malformed_rows)}",
            ])

        elif len(scan.angle_files) == 0:
            lines.append("Angle file: NOT FOUND")

        else:
            lines.append("Multiple angle files found:")
            for angle_file in scan.angle_files:
                lines.append(f" - {angle_file.name}")

        if scan.warnings:
            lines.extend(["", "WARNINGS", "--------"])
            lines.extend(scan.warnings)

        return "\n".join(lines)

    def create_image_tab(self):

        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Display the current projection information
        self.projection_info = QLabel("No projection selected")
        layout.addWidget(self.projection_info)

        # Navigation controls
        navigation_layout = QHBoxLayout()

        self.previous_button = QPushButton("Previous")
        self.next_button = QPushButton("Next")

        self.projection_slider = QSlider(Qt.Orientation.Horizontal)
        self.projection_slider.setRange(0, 0)
        self.projection_slider.setEnabled(False)

        navigation_layout.addWidget(self.previous_button)
        navigation_layout.addWidget(self.projection_slider)
        navigation_layout.addWidget(self.next_button)

        layout.addLayout(navigation_layout)

        # Connect controls to their functions
        self.previous_button.clicked.connect(
            self.previous_projection
        )

        self.next_button.clicked.connect(
            self.next_projection
        )

        self.projection_slider.valueChanged.connect(
            self.update_projection
        )

        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)

        layout.addStretch()

        return tab

    def resizeEvent(self, event):

        super().resizeEvent(event)

        self.update_viewer_image()

    # ------------------------------------------------------------------
    # Centre of rotation / preview tab
    # ------------------------------------------------------------------
    def create_cor_tab(self):

        content = QWidget()
        layout = QVBoxLayout(content)

        # --------------------------------
        # Selection: projection with the slice line
        # --------------------------------
        selection_group = QGroupBox("Selection")
        selection_layout = QVBoxLayout(selection_group)

        self.thumb_label = SliceLineLabel("No scan loaded")
        self.thumb_label.rowChanged.connect(self.on_thumb_dragged)
        self.thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb_label.setMinimumHeight(200)
        self.thumb_label.setStyleSheet(
            "background-color: #17191d; color: #cccccc;"
        )
        selection_layout.addWidget(self.thumb_label)

        selection_form = QFormLayout()

        self.slice_height_input = QSpinBox()
        self.slice_height_input.setRange(0, 2047)
        self.slice_height_input.setValue(820)
        self.slice_height_input.setSuffix(" pixels")

        selection_form.addRow(
            "Slice height (from the bottom):",
            self.slice_height_input,
        )
        selection_layout.addLayout(selection_form)

        self.show_cor_checkbox = QCheckBox("Show centre of rotation")
        selection_layout.addWidget(self.show_cor_checkbox)

        self.browse_recon_checkbox = QCheckBox(
            "Move through the reconstruction with this line"
        )
        self.browse_recon_checkbox.setChecked(True)
        self.browse_recon_checkbox.setToolTip(
            "When a reconstruction is loaded, dragging the red line (or "
            "changing the slice height) shows the reconstructed slice at "
            "that height. Untick it to use the line only for previews."
        )
        selection_layout.addWidget(self.browse_recon_checkbox)

        layout.addWidget(selection_group)

        # --------------------------------
        # Centre of rotation mode
        # --------------------------------
        cor_group = QGroupBox("Centre of rotation")
        cor_layout = QVBoxLayout(cor_group)

        self.cor_auto_radio = QRadioButton("Automatic")
        self.cor_manual_radio = QRadioButton("Manual")
        self.cor_set_radio = QRadioButton("Set value")

        # Automatic is the initial selection (it works without any input)
        self.cor_auto_radio.setChecked(True)

        cor_layout.addWidget(self.cor_auto_radio)
        cor_layout.addWidget(self.cor_manual_radio)
        cor_layout.addWidget(self.cor_set_radio)

        # Offsets from the detector centre (set-value mode)
        value_layout = QFormLayout()

        self.cor_top_input = QDoubleSpinBox()
        self.cor_top_input.setRange(-2048.0, 2048.0)
        self.cor_top_input.setDecimals(3)
        self.cor_top_input.setSingleStep(0.1)
        self.cor_top_input.setSuffix(" px")
        self.cor_top_input.setEnabled(False)

        self.cor_bottom_input = QDoubleSpinBox()
        self.cor_bottom_input.setRange(-2048.0, 2048.0)
        self.cor_bottom_input.setDecimals(3)
        self.cor_bottom_input.setSingleStep(0.1)
        self.cor_bottom_input.setSuffix(" px")
        self.cor_bottom_input.setEnabled(False)

        value_layout.addRow("At detector top:", self.cor_top_input)
        value_layout.addRow("At detector bottom:", self.cor_bottom_input)

        cor_layout.addLayout(value_layout)

        self.apply_cor_button = QPushButton("Apply COR values")
        self.apply_cor_button.clicked.connect(self.apply_cor_values)
        self.apply_cor_button.setEnabled(False)

        cor_layout.addWidget(self.apply_cor_button)

        self.cor_top_readout = QLabel("Not loaded")
        self.cor_bottom_readout = QLabel("Not loaded")

        cor_layout.addWidget(self.cor_top_readout)
        cor_layout.addWidget(self.cor_bottom_readout)

        self.cor_auto_radio.toggled.connect(self.update_cor_mode)
        self.cor_manual_radio.toggled.connect(self.update_cor_mode)
        self.cor_set_radio.toggled.connect(self.update_cor_mode)

        layout.addWidget(cor_group)

        # --------------------------------
        # Estimate from the projections
        # --------------------------------
        estimate_group = QGroupBox("Estimate from projections")
        estimate_layout = QVBoxLayout(estimate_group)

        self.estimate_cor_button = QPushButton("Estimate centre of rotation")
        self.estimate_cor_button.clicked.connect(self.start_cor_estimate)
        self.estimate_cor_button.setEnabled(False)

        self.cor_estimate_label = QLabel("No estimate yet.")
        self.cor_estimate_label.setWordWrap(True)

        self.use_estimate_button = QPushButton("Use estimate as 'Set value'")
        self.use_estimate_button.clicked.connect(self.use_cor_estimate)
        self.use_estimate_button.setEnabled(False)

        estimate_layout.addWidget(self.estimate_cor_button)
        estimate_layout.addWidget(self.cor_estimate_label)
        estimate_layout.addWidget(self.use_estimate_button)

        layout.addWidget(estimate_group)

        # --------------------------------
        # Choose the centre of rotation by eye
        # --------------------------------
        candidate_group = QGroupBox("Choose by eye")
        candidate_layout = QVBoxLayout(candidate_group)

        candidate_form = QFormLayout()

        # Used by Manual mode, and as the middle of the candidate strip
        self.slice_offset_input = QDoubleSpinBox()
        self.slice_offset_input.setRange(-2048.0, 2048.0)
        self.slice_offset_input.setDecimals(3)
        self.slice_offset_input.setSingleStep(0.25)
        self.slice_offset_input.setSuffix(" px")

        self.candidate_spacing_input = QDoubleSpinBox()
        self.candidate_spacing_input.setRange(0.05, 50.0)
        self.candidate_spacing_input.setDecimals(2)
        self.candidate_spacing_input.setSingleStep(0.25)
        self.candidate_spacing_input.setValue(1.0)
        self.candidate_spacing_input.setSuffix(" px")

        candidate_form.addRow("Initial slice offset:", self.slice_offset_input)
        candidate_form.addRow("Candidate spacing:", self.candidate_spacing_input)
        candidate_layout.addLayout(candidate_form)

        self.candidates_button = QPushButton("Show 10 candidate slices")
        self.candidates_button.clicked.connect(self.start_candidates)
        self.candidates_button.setEnabled(False)

        self.candidate_combo = QComboBox()
        self.candidate_combo.setEnabled(False)
        self.candidate_combo.currentIndexChanged.connect(self.show_candidate)

        self.candidate_label = QLabel(
            "Ten slices at different centre-of-rotation offsets around the "
            "initial offset, for the slice height above. Pick one from the "
            "list: the image changes at once, without reconstructing "
            "again. Choose the one with sharp edges and no doubled outlines."
        )
        self.candidate_label.setWordWrap(True)

        self.use_candidate_button = QPushButton("Use this offset")
        self.use_candidate_button.clicked.connect(self.use_candidate)
        self.use_candidate_button.setEnabled(False)

        self.approve_candidate_button = QPushButton("Approve this offset")
        self.approve_candidate_button.clicked.connect(self.approve_candidate)
        self.approve_candidate_button.setEnabled(False)

        self.reconstruct_candidate_button = QPushButton(
            "Approve this offset and reconstruct the volume"
        )
        self.reconstruct_candidate_button.clicked.connect(
            self.reconstruct_candidate
        )
        self.reconstruct_candidate_button.setEnabled(False)

        candidate_layout.addWidget(self.candidates_button)
        candidate_layout.addWidget(self.candidate_combo)
        candidate_layout.addWidget(self.candidate_label)
        candidate_layout.addWidget(self.use_candidate_button)
        candidate_layout.addWidget(self.approve_candidate_button)
        candidate_layout.addWidget(self.reconstruct_candidate_button)

        layout.addWidget(candidate_group)

        # --------------------------------
        # Slice selection (Nikon's dual modes need axis tilt, not modelled)
        # --------------------------------
        slice_group = QGroupBox("Slice selection")
        slice_layout = QVBoxLayout(slice_group)

        self.single_slice_radio = QRadioButton("Single")
        self.dual_upper_radio = QRadioButton("Dual upper (not available)")
        self.dual_lower_radio = QRadioButton("Dual lower (not available)")

        self.single_slice_radio.setChecked(True)
        self.dual_upper_radio.setEnabled(False)
        self.dual_lower_radio.setEnabled(False)

        slice_layout.addWidget(self.single_slice_radio)
        slice_layout.addWidget(self.dual_upper_radio)
        slice_layout.addWidget(self.dual_lower_radio)

        layout.addWidget(slice_group)

        # --------------------------------
        # Preview
        # --------------------------------
        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)

        preview_form = QFormLayout()

        self.mask_radius_input = QDoubleSpinBox()
        self.mask_radius_input.setRange(1.0, 100.0)
        self.mask_radius_input.setDecimals(2)
        self.mask_radius_input.setValue(100.0)
        self.mask_radius_input.setSuffix(" %")

        self.grey_min_input = QDoubleSpinBox()
        self.grey_min_input.setRange(-1000.0, 1000.0)
        self.grey_min_input.setDecimals(5)
        self.grey_min_input.setSingleStep(0.005)
        self.grey_min_input.setValue(0.0)

        self.grey_max_input = QDoubleSpinBox()
        self.grey_max_input.setRange(-1000.0, 1000.0)
        self.grey_max_input.setDecimals(5)
        self.grey_max_input.setSingleStep(0.005)
        self.grey_max_input.setValue(0.1)

        preview_form.addRow("Mask radius:", self.mask_radius_input)
        preview_form.addRow("Grey min (1/mm):", self.grey_min_input)
        preview_form.addRow("Grey max (1/mm):", self.grey_max_input)
        preview_layout.addLayout(preview_form)

        self.auto_window_button = QPushButton("Automatic grey window")
        self.auto_window_button.clicked.connect(self.reset_auto_window)
        preview_layout.addWidget(self.auto_window_button)

        self.preview_button = QPushButton("Preview slice")
        self.preview_button.clicked.connect(self.start_preview)
        self.preview_button.setEnabled(False)

        self.approve_button = QPushButton("Approve preview")
        self.approve_button.clicked.connect(self.approve_preview)
        self.approve_button.setEnabled(False)

        preview_layout.addWidget(self.preview_button)
        preview_layout.addWidget(self.approve_button)

        self.preview_status = QLabel(
            "Choose the slice height and centre of rotation, then press "
            "Preview slice. The full reconstruction is available after you "
            "approve a preview."
        )
        self.preview_status.setWordWrap(True)
        preview_layout.addWidget(self.preview_status)

        layout.addWidget(preview_group)

        # --------------------------------
        # Status information
        # --------------------------------
        self.cor_status = QLabel("COR settings have not yet been applied.")
        self.cor_status.setWordWrap(True)

        layout.addWidget(self.cor_status)

        layout.addStretch()

        self.update_cor_mode()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)

        return scroll

    def update_cor_mode(self):

        set_value_enabled = self.cor_set_radio.isChecked()

        self.cor_top_input.setEnabled(set_value_enabled)
        self.cor_bottom_input.setEnabled(set_value_enabled)
        self.apply_cor_button.setEnabled(set_value_enabled)

        if self.cor_auto_radio.isChecked():
            mode = "Automatic (centroid of the projections)"

        elif self.cor_manual_radio.isChecked():
            mode = (
                "Manual (the 'Initial slice offset' below; use "
                "'Show candidate slices' to choose it by eye)"
            )

        else:
            mode = "Set value (offset from the detector centre)"

        self.cor_status.setText(
            f"Selected COR mode: {mode}"
        )

    def update_cor_metadata(self):

        if self.xtekct_data is None:
            return

        # Read detector pixel size in millimetres
        pixel_size = self.xtekct_data.get(
            "DetectorPixelSizeX"
        )

        if pixel_size is None or float(pixel_size) <= 0:
            self.cor_top_readout.setText(
                "At detector top: Pixel size unavailable"
            )
            self.cor_bottom_readout.setText(
                "At detector bottom: Pixel size unavailable"
            )
            return

        pixel_size = float(pixel_size)

        # Read COR offsets from the XTekCT metadata
        top_mm = self.xtekct_data.get(
            "CentreOfRotationTop"
        )

        bottom_mm = self.xtekct_data.get(
            "CentreOfRotationBottom"
        )

        if top_mm is None or bottom_mm is None:
            self.cor_top_readout.setText(
                "At detector top: COR metadata unavailable"
            )
            self.cor_bottom_readout.setText(
                "At detector bottom: COR metadata unavailable"
            )
            return

        top_mm = float(top_mm)
        bottom_mm = float(bottom_mm)

        # Convert millimetres to detector pixels
        top_px = top_mm / pixel_size
        bottom_px = bottom_mm / pixel_size

        # Display both units
        self.cor_top_readout.setText(
            f"At detector top: {top_mm:.3f} mm "
            f"({top_px:.3f} pixels)"
        )

        self.cor_bottom_readout.setText(
            f"At detector bottom: {bottom_mm:.3f} mm "
            f"({bottom_px:.3f} pixels)"
        )

        # Initialise the editable fields
        self.cor_top_input.setValue(top_px)
        self.cor_bottom_input.setValue(bottom_px)

    def apply_cor_values(self):

        if self.xtekct_data is None:
            self.cor_status.setText(
                "Load a CT scan before applying COR values."
            )
            return

        pixel_size = float(
            self.xtekct_data["DetectorPixelSizeX"]
        )

        if pixel_size <= 0:
            self.cor_status.setText(
                "Invalid detector pixel size."
            )
            return

        # Read values entered in detector pixels
        top_px = self.cor_top_input.value()
        bottom_px = self.cor_bottom_input.value()

        # Convert detector pixels to millimetres
        top_mm = top_px * pixel_size
        bottom_mm = bottom_px * pixel_size

        # Store the manually applied values
        self.cor_top_mm = top_mm
        self.cor_bottom_mm = bottom_mm

        self.cor_top_px = top_px
        self.cor_bottom_px = bottom_px

        # Update displayed values
        self.cor_top_readout.setText(
            f"At detector top: {top_mm:.3f} mm "
            f"({top_px:.3f} pixels)"
        )

        self.cor_bottom_readout.setText(
            f"At detector bottom: {bottom_mm:.3f} mm "
            f"({bottom_px:.3f} pixels)"
        )

        message = "Manual COR values applied successfully."

        if abs(top_px - bottom_px) > 1.0:
            message += (
                " Top and bottom differ by more than 1 px: axis tilt is "
                "not modelled, so their mean is used."
            )

        self.cor_status.setText(message)

        self.set_status(
            "Manual COR values applied"
        )

    def start_cor_estimate(self):

        if self.projection_set is None or not self.projection_set.files:
            QMessageBox.information(
                self,
                "No projections",
                "Load a scan with matching angles first.",
            )
            return

        try:
            settings = self.read_settings(for_estimate=True)
        except Exception as error:
            QMessageBox.warning(self, "Settings", str(error))
            return

        projection_set = self.projection_set
        xtekct = self.xtekct_data

        self.start_job(
            lambda progress, cancelled: jobs.estimate_cor(
                projection_set,
                xtekct,
                settings,
                progress=progress,
                cancelled=cancelled,
            ),
            "Estimating centre of rotation",
            self.on_cor_estimated,
        )

    def on_cor_estimated(self, estimate):

        self.last_cor_estimate = estimate

        binning = self.current_binning()

        lines = [
            f"Recommended (used by 'Automatic'): "
            f"{estimate['recommended_offset_px_unbinned']:+.2f} px from the "
            f"detector centre, by {estimate['recommended_method']}."
        ]

        opposing = estimate["opposing"]

        if opposing is not None:
            lines.append(
                f"Opposite views: {opposing['offset_px_unbinned']:+.2f} px "
                f"(spread between pairs {opposing['spread_px'] * binning:.2f} px)."
            )
        else:
            lines.append(f"Opposite views: {estimate['opposing_error']}")

        if estimate["centroid_offset_px_unbinned"] is not None:
            lines.append(
                f"Centroid of projections: "
                f"{estimate['centroid_offset_px_unbinned']:+.2f} px."
            )
        else:
            lines.append(f"Centroid of projections: {estimate['centroid_error']}")

        if opposing is not None and estimate["centroid_offset_px_unbinned"] is not None:
            if estimate["agree"]:
                lines.append("The two methods agree.")
            else:
                difference = abs(
                    opposing["offset_px_unbinned"]
                    - estimate["centroid_offset_px_unbinned"]
                )
                lines.append(
                    f"The two methods differ by {difference:.1f} px. The "
                    f"centroid method fails when the sample is not on a "
                    f"clean background, so the opposite-view value is used."
                )

        if self.xtekct_data is not None:
            pixel_size = float(
                self.xtekct_data.get("DetectorPixelSizeX", 0) or 0
            )
            top = self.xtekct_data.get("CentreOfRotationTop")
            bottom = self.xtekct_data.get("CentreOfRotationBottom")

            if pixel_size > 0 and top is not None and bottom is not None:
                lines.append(
                    "Scan file (top / bottom): "
                    f"{float(top) / pixel_size:+.2f} / "
                    f"{float(bottom) / pixel_size:+.2f} px."
                )

        self.cor_estimate_label.setText("\n".join(lines))
        self.use_estimate_button.setEnabled(True)

        # Centre the candidate list on the estimate
        self.slice_offset_input.setValue(
            estimate["recommended_offset_px_unbinned"]
        )

        self.set_status("Centre of rotation estimated")

    def use_cor_estimate(self):

        if self.last_cor_estimate is None:
            return

        value = self.last_cor_estimate["recommended_offset_px_unbinned"]

        self.cor_set_radio.setChecked(True)
        self.cor_top_input.setValue(value)
        self.cor_bottom_input.setValue(value)

        self.apply_cor_values()

    # ------------------------------------------------------------------
    # Volume tab
    # ------------------------------------------------------------------
    def create_volume_tab(self):

        content = QWidget()
        layout = QVBoxLayout(content)

        self.approval_label = QLabel(
            "Preview and approve a slice in the Centre of rotation tab "
            "before reconstructing."
        )
        self.approval_label.setWordWrap(True)
        layout.addWidget(self.approval_label)

        # --------------------------------
        # Projection data
        # --------------------------------
        data_group = QGroupBox("Projection data")
        data_form = QFormLayout(data_group)

        self.binning_input = QSpinBox()
        self.binning_input.setRange(1, 16)
        self.binning_input.setValue(4)
        self.binning_input.setSuffix(" x")

        self.step_input = QSpinBox()
        self.step_input.setRange(1, 50)
        self.step_input.setValue(2)
        self.step_input.setPrefix("every ")

        self.workers_input = QSpinBox()
        self.workers_input.setRange(1, 64)
        self.workers_input.setValue(parallel.default_workers())
        self.workers_input.setSuffix(" processes")
        self.workers_input.setToolTip(
            "How many CPU cores work on the reconstruction at the same time. "
            "The default leaves one core free for the window."
        )

        data_form.addRow("Detector binning:", self.binning_input)
        data_form.addRow("Projections:", self.step_input)
        data_form.addRow("Use:", self.workers_input)

        layout.addWidget(data_group)

        # --------------------------------
        # Filter
        # --------------------------------
        filter_group = QGroupBox("Filter")
        filter_form = QFormLayout(filter_group)

        self.window_combo = QComboBox()
        self.window_combo.addItems(["hann", "hamming", "ramlak"])

        self.cutoff_input = QDoubleSpinBox()
        self.cutoff_input.setRange(0.1, 1.0)
        self.cutoff_input.setDecimals(2)
        self.cutoff_input.setSingleStep(0.05)
        self.cutoff_input.setValue(0.8)

        self.mirror_checkbox = QCheckBox(
            "Mirror result (use if it comes out flipped)"
        )

        filter_form.addRow("Window:", self.window_combo)
        filter_form.addRow("Cutoff:", self.cutoff_input)
        filter_form.addRow(self.mirror_checkbox)

        layout.addWidget(filter_group)

        # --------------------------------
        # Region
        # --------------------------------
        region_group = QGroupBox("Slices")
        region_form = QFormLayout(region_group)

        self.all_slices_checkbox = QCheckBox("Whole volume")
        self.all_slices_checkbox.setChecked(True)

        self.z_start_input = QSpinBox()
        self.z_start_input.setRange(0, 0)
        self.z_start_input.setEnabled(False)

        self.z_end_input = QSpinBox()
        self.z_end_input.setRange(1, 1)
        self.z_end_input.setEnabled(False)

        region_form.addRow(self.all_slices_checkbox)
        region_form.addRow("First detector row:", self.z_start_input)
        region_form.addRow("Last row (exclusive):", self.z_end_input)

        layout.addWidget(region_group)

        self.volume_summary = QLabel("")
        self.volume_summary.setWordWrap(True)
        layout.addWidget(self.volume_summary)

        # --------------------------------
        # Output
        # --------------------------------
        output_group = QGroupBox("Output")
        output_layout = QVBoxLayout(output_group)

        folder_layout = QHBoxLayout()

        self.output_folder_input = QLineEdit()
        self.output_folder_input.setPlaceholderText("Output folder")

        self.browse_output_button = QPushButton("Browse...")
        self.browse_output_button.clicked.connect(self.choose_output_folder)

        folder_layout.addWidget(self.output_folder_input)
        folder_layout.addWidget(self.browse_output_button)

        output_layout.addLayout(folder_layout)

        self.format_stack_checkbox = QCheckBox(
            "16-bit TIFF stack (one file)"
        )
        self.format_stack_checkbox.setChecked(True)

        self.format_float_checkbox = QCheckBox(
            "32-bit float TIFF stack (values in 1/mm)"
        )
        self.format_float_checkbox.setChecked(True)

        self.format_slices_checkbox = QCheckBox("Folder of TIFF slices")

        self.format_vol_checkbox = QCheckBox(".vol + .vgi (VGSTUDIO MAX)")

        self.autosave_checkbox = QCheckBox("Save when reconstruction finishes")
        self.autosave_checkbox.setChecked(True)

        options = CollapsibleSection("Options", expanded=True)

        options.body.addWidget(self.format_stack_checkbox)
        options.body.addWidget(self.format_float_checkbox)
        options.body.addWidget(self.format_slices_checkbox)
        options.body.addWidget(self.format_vol_checkbox)
        options.body.addWidget(self.autosave_checkbox)

        self.run_label_input = QLineEdit()
        self.run_label_input.setPlaceholderText(
            "Optional note for this run, e.g. cor 11.0 bh 0.02"
        )
        options.body.addWidget(QLabel("Run label (kept with the saved run):"))
        options.body.addWidget(self.run_label_input)

        output_layout.addWidget(options)

        layout.addWidget(output_group)

        # --------------------------------
        # Run
        # --------------------------------
        button_layout = QHBoxLayout()

        self.save_button = QPushButton("Save result")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_reconstruction)

        button_layout.addWidget(self.save_button)

        layout.addLayout(button_layout)

        runs_group = QGroupBox("Saved reconstructions of this scan")
        runs_layout = QVBoxLayout(runs_group)

        self.runs_combo = QComboBox()
        self.runs_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.runs_combo.setMinimumContentsLength(20)

        self.open_saved_button = QPushButton("Open selected run")
        self.open_saved_button.setEnabled(False)
        self.open_saved_button.clicked.connect(self.open_saved_reconstruction)

        self.saved_label = QLabel("")
        self.saved_label.setWordWrap(True)

        runs_layout.addWidget(self.runs_combo)
        runs_layout.addWidget(self.open_saved_button)
        runs_layout.addWidget(self.saved_label)

        layout.addWidget(runs_group)


        # --------------------------------
        # Result browsing
        # --------------------------------
        result_group = QGroupBox("Result")
        result_layout = QVBoxLayout(result_group)

        self.slice_label = QLabel("No reconstruction yet")

        self.slice_slider = QSlider(Qt.Orientation.Horizontal)
        self.slice_slider.setRange(0, 0)
        self.slice_slider.setEnabled(False)
        self.slice_slider.valueChanged.connect(
            self.display_reconstruction_slice
        )

        result_layout.addWidget(self.slice_label)
        result_layout.addWidget(self.slice_slider)

        layout.addWidget(result_group)

        layout.addStretch()

        # Changing these updates the size summary
        self.binning_input.valueChanged.connect(self.on_binning_changed)
        self.step_input.valueChanged.connect(self.update_volume_summary)
        self.all_slices_checkbox.toggled.connect(self.on_all_slices_toggled)
        self.z_start_input.valueChanged.connect(self.update_volume_summary)
        self.z_end_input.valueChanged.connect(self.update_volume_summary)

        # The tab is taller than a small window, so let it scroll
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)

        self.volume_tab = scroll

        return scroll

    def prepare_volume_controls(self, scan):

        # Start from the white level stored in the scan file
        self.i0_input.setValue(scan.white_level)

        # Compare it with the air actually seen in the first projection
        self.air_level = None
        self.use_air_button.setEnabled(False)

        pset = scan.projection_set

        if pset is not None and pset.files:
            try:
                self.air_level = jobs.measure_air_level(pset.files[0])

                text = (
                    f"Air in first projection: {self.air_level:.0f} "
                    f"(white level in scan file: {scan.white_level:.0f})."
                )

                if abs(self.air_level / scan.white_level - 1) > 0.10:
                    text += (
                        " They differ by more than 10 %: if the image "
                        "corners are empty air, use the measured level."
                    )
                    self.use_air_button.setEnabled(True)

                self.air_label.setText(text)

            except Exception as error:
                self.air_label.setText(f"Air level check skipped: {error}")
        else:
            self.air_label.setText("Air level: no projections matched.")

        # Default output folder next to the scan
        self.output_folder_input.setText(
            str(scan.scan_directory / "recon")
        )

        self.on_binning_changed()

        self.check_for_saved_reconstruction()

        self.refresh_buttons()

    def refresh_saved_runs(self):

        if self.xtekct_path is not None:
            self.check_for_saved_reconstruction()
            self.refresh_buttons()

    def check_for_saved_reconstruction(self):

        runs = list_runs(
            self.output_folder_input.text().strip(),
            self.xtekct_path.stem,
        )

        self.saved_runs = runs

        self.runs_combo.clear()

        for run in runs:
            self.runs_combo.addItem(run["title"])

        if runs:
            self.saved_label.setText(
                f"{len(runs)} saved run(s). Each new reconstruction is kept "
                "in its own folder and never overwrites an earlier one."
            )
        else:
            self.saved_label.setText("No saved reconstruction for this scan yet.")

    def open_saved_reconstruction(self):

        runs = getattr(self, "saved_runs", [])
        index = self.runs_combo.currentIndex()

        if not 0 <= index < len(runs):
            return

        run = runs[index]
        folder = str(run["folder"])
        self.saved_reconstruction = (run["kind"], run["path"])
        self.recon_run_folder = run["folder"]

        try:
            volume, voxel_mm, log = load_saved_volume(
                folder, self.xtekct_path.stem
            )

            used = (log.get("settings") or {})
            binning = int(used.get("binning", 1) or 1)
            z_rows = used.get("z_rows")

            geometry = rec.create_cone_beam_geometry(
                self.xtekct_data, binning=binning
            )

            if voxel_mm <= 0:
                voxel_mm = geometry.virtual_pixel_size_x

            cor_info = log.get("centre_of_rotation") or {}

        except Exception as error:
            QMessageBox.critical(self, "Could not open", str(error))
            return

        result = jobs.ReconstructionResult(
            volume=volume,
            voxel_mm=voxel_mm,
            geometry=geometry,
            cor_info=cor_info,
            settings_log=log,
            seconds=float(log.get("seconds", 0.0) or 0.0),
        )

        self.recon_result = result
        self.recon_binning = binning
        self.recon_result_first_row = int(z_rows[0]) if z_rows else 0

        count = volume.shape[0]

        kind = self.saved_reconstruction[0]
        mapping = log.get("grey_mapping") or {}

        if kind != "f32" and mapping:
            # 16-bit files only hold values between lo and hi; start there
            low = float(mapping["lo_1_per_mm"])
            high = float(mapping["hi_1_per_mm"])
        else:
            low, high = viewing.auto_window(
                volume[count // 2],
                float(used.get("mask_radius_percent", 100.0) or 100.0),
            )

        self.grey_auto = False
        self.set_grey_window(low, high)
        self.recon_grey_range = self.current_grey_window()

        self.slice_slider.setRange(0, count - 1)
        self.slice_slider.setEnabled(True)
        self.slice_slider.setValue(count // 2)
        self.display_reconstruction_slice(count // 2)

        self.set_status(
            f"Opened {self.saved_reconstruction[1].name} "
            f"({'32-bit float, exact values' if kind == 'f32' else '16-bit, values limited to ' + format(low, '.4g') + ' to ' + format(high, '.4g') + ' 1/mm'}"
            f", {count} slices)"
        )

        self.refresh_buttons()

    def use_measured_air_level(self):

        if self.air_level is not None:
            self.i0_input.setValue(round(self.air_level))

    def detector_rows_after_binning(self):

        if self.xtekct_data is None:
            return 1

        rows = int(self.xtekct_data.get("DetectorPixelsY", 1))

        return max(1, rows // self.binning_input.value())

    def current_binning(self):

        return self.binning_input.value()

    def on_binning_changed(self, *_):

        rows = self.detector_rows_after_binning()

        self.z_start_input.setRange(0, rows - 1)
        self.z_end_input.setRange(1, rows)

        if self.all_slices_checkbox.isChecked():
            self.z_start_input.setValue(0)
            self.z_end_input.setValue(rows)

        self.update_volume_summary()

    def on_all_slices_toggled(self, checked):

        self.z_start_input.setEnabled(not checked)
        self.z_end_input.setEnabled(not checked)

        if checked:
            rows = self.detector_rows_after_binning()
            self.z_start_input.setValue(0)
            self.z_end_input.setValue(rows)

        self.update_volume_summary()

    def update_volume_summary(self, *_):

        if self.scan is None or self.projection_set is None:
            self.volume_summary.setText("")
            return

        try:
            settings = self.read_settings(for_estimate=True)

            size = jobs.estimate_job_size(
                self.xtekct_data,
                settings,
                len(self.projection_set.files),
            )

            nz, ny, nx = size["shape_zyx"]

            self.volume_summary.setText(
                f"Volume: {nx} x {ny} x {nz} voxels, "
                f"{size['gigabytes']:.2f} GB in memory\n"
                f"Voxel size: {size['voxel_mm']:.5f} mm | "
                f"{size['projections_used']} projections used"
            )

        except Exception as error:
            self.volume_summary.setText(f"Volume: {error}")

    def choose_output_folder(self):

        folder = QFileDialog.getExistingDirectory(
            self,
            "Select output folder",
            self.output_folder_input.text(),
        )

        if folder:
            self.output_folder_input.setText(folder)
            self.refresh_saved_runs()

    def selected_formats(self):

        formats = []

        if self.format_stack_checkbox.isChecked():
            formats.append("stack")
        if self.format_float_checkbox.isChecked():
            formats.append("f32")
        if self.format_slices_checkbox.isChecked():
            formats.append("tiff")
        if self.format_vol_checkbox.isChecked():
            formats.append("vol")

        return formats

    def read_settings(self, for_estimate=False):

        mode = "auto"
        offset = 0.0

        if not for_estimate:

            if self.cor_set_radio.isChecked():
                mode = "value"
                offset = 0.5 * (
                    self.cor_top_input.value()
                    + self.cor_bottom_input.value()
                )

            elif self.cor_manual_radio.isChecked():
                mode = "value"
                offset = self.slice_offset_input.value()

        z_rows = None

        if not self.all_slices_checkbox.isChecked():
            z_rows = (
                self.z_start_input.value(),
                self.z_end_input.value(),
            )

        settings = jobs.ReconstructionSettings(
            binning=self.binning_input.value(),
            step=self.step_input.value(),
            i0=self.i0_input.value(),
            beam_hardening=self.bh_input.value(),
            window=self.window_combo.currentText(),
            cutoff=self.cutoff_input.value(),
            angle_sign=-1.0 if self.mirror_checkbox.isChecked() else 1.0,
            cor_mode=mode,
            cor_offset_px=offset,
            z_rows=z_rows,
            mask_radius_percent=self.mask_radius_input.value(),
        )

        settings.validate()

        return settings

    # ------------------------------------------------------------------
    # Preview, candidates and approval
    # ------------------------------------------------------------------
    def have_projections(self):

        return (
            self.projection_set is not None
            and len(self.projection_set.files) > 0
        )

    def refresh_buttons(self):

        busy = self.is_busy()
        has = self.have_projections()

        self.estimate_cor_button.setEnabled(has and not busy)
        self.preview_button.setEnabled(has and not busy)
        self.candidates_button.setEnabled(has and not busy)
        self.approve_button.setEnabled(self.preview_valid and not busy)
        for button in (
            self.use_candidate_button,
            self.approve_candidate_button,
            self.reconstruct_candidate_button,
        ):
            button.setEnabled(bool(self.candidates) and not busy)
        self.reconstruct_button.setEnabled(
            has and self.approved_offset is not None and not busy
        )
        self.cancel_button.setEnabled(busy)
        self.bottom_preview_button.setEnabled(has and not busy)
        self.image_viewer.preview_button.setEnabled(has and not busy)
        self.save_button.setEnabled(
            self.recon_result is not None and not busy
        )
        self.open_saved_button.setEnabled(
            bool(getattr(self, "saved_runs", [])) and not busy
        )

    def reset_preview_state(self):

        self.preview_result = None
        self.preview_valid = False
        self.candidates = []
        self.approved_offset = None
        self.displayed_float_image = None
        self.grey_auto = True

        self._populating_candidates = True
        self.candidate_combo.clear()
        self._populating_candidates = False
        self.candidate_combo.setEnabled(False)
        self.approval_label.setText(
            "Preview and approve a slice in the Centre of rotation tab "
            "before reconstructing."
        )
        self.preview_status.setText(
            "Choose the slice height and centre of rotation, then press "
            "Preview slice. The full reconstruction is available after you "
            "approve a preview."
        )

    def connect_preview_signals(self):

        # Anything the preview depends on invalidates an earlier approval
        for radio in (
            self.cor_auto_radio,
            self.cor_manual_radio,
            self.cor_set_radio,
            self.mirror_checkbox,
        ):
            radio.toggled.connect(self.invalidate_approval)

        for box in (
            self.cor_top_input,
            self.cor_bottom_input,
            self.slice_offset_input,
            self.mask_radius_input,
            self.cutoff_input,
            self.i0_input,
            self.bh_input,
        ):
            box.valueChanged.connect(self.invalidate_approval)

        self.window_combo.currentTextChanged.connect(self.invalidate_approval)

        self.slice_height_input.valueChanged.connect(self.update_thumbnail)
        self.slice_height_input.valueChanged.connect(
            self.browse_reconstruction_at_height
        )
        self.output_folder_input.editingFinished.connect(
            self.refresh_saved_runs
        )
        self.show_cor_checkbox.toggled.connect(self.update_thumbnail)

        self.grey_min_input.valueChanged.connect(self.on_grey_edited)
        self.grey_max_input.valueChanged.connect(self.on_grey_edited)

    def invalidate_approval(self, *_):

        had_something = self.preview_valid or self.approved_offset is not None

        self.preview_valid = False
        self.approved_offset = None

        if had_something:
            self.approval_label.setText(
                "Settings changed: preview and approve again before "
                "reconstructing."
            )
            self.preview_status.setText(
                "Settings changed since the last preview. Press Preview "
                "slice again."
            )

        self.refresh_buttons()

    # -- thumbnail ------------------------------------------------------
    def prepare_cor_controls(self, scan):

        rows = int(scan.xtekct.get("DetectorPixelsY", 2048) or 2048)

        self.slice_height_input.setRange(0, max(0, rows - 1))
        self.slice_height_input.setValue(rows // 2)

        self.thumb_source = None
        self.thumb_base = None

        pset = scan.projection_set

        if pset is not None and pset.files:
            try:
                self.thumb_source = load_projection(pset.files[0])
                self.thumb_base = viewing.projection_thumbnail_base(
                    self.thumb_source,
                    max_height=320,
                )
            except Exception as error:
                self.thumb_label.setText(f"Could not load thumbnail: {error}")

        self.update_thumbnail()

    def current_cor_offset_unbinned(self):

        if self.preview_result is not None:
            return self.preview_result.cor_offset_px_unbinned

        if self.cor_set_radio.isChecked():
            return 0.5 * (
                self.cor_top_input.value() + self.cor_bottom_input.value()
            )

        return 0.0

    def detector_rows(self):

        if self.thumb_source is not None:
            return int(self.thumb_source.shape[0])

        if self.xtekct_data is not None:
            return int(self.xtekct_data.get("DetectorPixelsY", 2048) or 2048)

        return 2048

    def selected_slice_row(self):

        # Nikon counts the slice height up from the bottom of the detector;
        # the reconstruction code counts rows down from the top.
        return self.detector_rows() - 1 - self.slice_height_input.value()

    def on_thumb_dragged(self, fraction):

        rows = self.detector_rows()

        row_from_top = fraction * (rows - 1)

        self.slice_height_input.setValue(int(round(rows - 1 - row_from_top)))

    def update_thumbnail(self, *_):

        if self.thumb_base is None or self.thumb_source is None:
            return

        base, factor = self.thumb_base

        cor_column = None

        if self.show_cor_checkbox.isChecked():
            cor_column = (
                (self.thumb_source.shape[1] - 1) / 2
                + self.current_cor_offset_unbinned()
            )

        row_from_top = self.selected_slice_row()

        rgb = viewing.draw_thumbnail_lines(
            base,
            factor,
            row=row_from_top,
            cor_column=cor_column,
        )

        height, width, _ = rgb.shape

        image = QImage(
            rgb.data,
            width,
            height,
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()

        pixmap = QPixmap.fromImage(image)

        # "Slice at N pixels", like the Nikon window
        painter = QPainter(pixmap)
        painter.setPen(QColor(255, 40, 90))
        painter.drawText(
            8,
            max(14, int(round(row_from_top / factor)) - 5),
            f"Slice at {self.slice_height_input.value()} pixels",
        )
        painter.end()

        self.thumb_label.setPixmap(pixmap)

    # -- grey window ----------------------------------------------------
    def current_grey_window(self):

        return self.grey_min_input.value(), self.grey_max_input.value()

    def set_grey_window(self, low, high):

        self._setting_grey = True

        try:
            self.grey_min_input.setValue(low)
            self.grey_max_input.setValue(high)
        finally:
            self._setting_grey = False

    def on_grey_edited(self, *_):

        if self._setting_grey:
            return

        self.grey_auto = False
        self.refresh_displayed_image()

    def reset_auto_window(self):

        self.grey_auto = True

        if self.displayed_float_image is not None:
            self.show_float_image(self.displayed_float_image)

    def refresh_displayed_image(self):

        if self.displayed_float_image is not None:
            self.show_float_image(
                self.displayed_float_image,
                recompute_window=False,
            )

    def show_float_image(self, image, recompute_window=None):

        self.displayed_float_image = image

        if recompute_window is None:
            recompute_window = self.grey_auto

        if recompute_window and self.grey_auto:
            low, high = viewing.auto_window(
                image,
                self.mask_radius_input.value(),
            )
            self.set_grey_window(low, high)

        low, high = self.current_grey_window()

        if high <= low:
            return

        self.show_gray_image(viewing.to_display_uint8(image, low, high))

        finite = image[np.isfinite(image)]
        value_text = ""

        if finite.size:
            value_text = (
                f"values {float(finite.min()):.4g} to "
                f"{float(finite.max()):.4g} 1/mm    "
                f"grey window {low:.4g} to {high:.4g}"
            )

        self.image_viewer.set_info(
            slice_text="Preview slice",
            value_text=value_text,
        )

    # -- preview --------------------------------------------------------
    def start_preview(self):

        if not self.have_projections():
            QMessageBox.information(
                self,
                "No projections",
                "Load a scan with matching angles first.",
            )
            return

        try:
            settings = self.read_settings()
        except Exception as error:
            QMessageBox.warning(self, "Settings", str(error))
            return

        projection_set = self.projection_set
        xtekct = self.xtekct_data
        row = self.selected_slice_row()

        self.start_job(
            lambda progress, cancelled: jobs.preview_slice(
                projection_set,
                xtekct,
                settings,
                row,
                progress=progress,
                cancelled=cancelled,
            ),
            "Previewing slice",
            self.on_preview_done,
        )

    def on_preview_done(self, result):

        self.preview_result = result
        self.preview_valid = True
        self.approved_offset = None

        self.show_float_image(result.image, recompute_window=True)

        self.preview_status.setText(
            f"Preview of the slice at height "
            f"{self.detector_rows() - 1 - result.row_unbinned} pixels "
            f"(z = {result.z_mm:+.3f} mm). COR offset "
            f"{result.cor_offset_px_unbinned:+.2f} px ({result.cor_method}), "
            f"{result.projections_used} projections, voxel "
            f"{result.voxel_mm:.5f} mm, field of view "
            f"{result.field_of_view_mm:.2f} mm, {result.seconds:.0f} s.\n"
            f"If this looks right, press Approve preview."
        )

        self.approval_label.setText(
            "A preview is ready: approve it in the Centre of rotation tab."
        )

        self.slice_label.setText("Preview shown (not the full reconstruction)")

        self.update_thumbnail()
        self.refresh_buttons()

        self.set_status("Preview ready")

    def approve_preview(self):

        if self.preview_result is None or not self.preview_valid:
            return

        self.approved_offset = self.preview_result.cor_offset_px_unbinned

        self.approval_label.setText(
            f"Approved: COR offset {self.approved_offset:+.2f} px "
            f"(preview of the slice at height "
            f"{self.detector_rows() - 1 - self.preview_result.row_unbinned}). "
            f"Press Reconstruct."
        )

        self.preview_status.setText(
            f"Approved. The full reconstruction will use COR offset "
            f"{self.approved_offset:+.2f} px."
        )

        self.refresh_buttons()

        self.tabs.setCurrentIndex(self.tabs.indexOf(self.volume_tab))

        self.set_status("Preview approved")

    # -- candidates -----------------------------------------------------
    def candidate_centre_offset(self):

        if self.cor_manual_radio.isChecked():
            return self.slice_offset_input.value()

        if self.cor_set_radio.isChecked():
            return 0.5 * (
                self.cor_top_input.value() + self.cor_bottom_input.value()
            )

        if self.last_cor_estimate is not None:
            return self.last_cor_estimate["recommended_offset_px_unbinned"]

        if self.preview_result is not None:
            return self.preview_result.cor_offset_px_unbinned

        return self.slice_offset_input.value()

    def start_candidates(self):

        if not self.have_projections():
            return

        try:
            settings = self.read_settings(for_estimate=True)
        except Exception as error:
            QMessageBox.warning(self, "Settings", str(error))
            return

        projection_set = self.projection_set
        xtekct = self.xtekct_data
        row = self.selected_slice_row()
        self.candidate_row = row
        centre = self.candidate_centre_offset()
        spacing = self.candidate_spacing_input.value()

        self.start_job(
            lambda progress, cancelled: jobs.preview_cor_candidates(
                projection_set,
                xtekct,
                settings,
                row,
                centre,
                spacing,
                10,
                progress=progress,
                cancelled=cancelled,
            ),
            "Reconstructing candidate slices",
            self.on_candidates_done,
        )

    def on_candidates_done(self, candidates):

        self.candidates = list(candidates)

        best = max(
            range(len(self.candidates)),
            key=lambda i: self.candidates[i].sharpness,
        )

        self.best_candidate = best

        # One grey window for all candidates so they can be compared
        if self.grey_auto:
            low, high = viewing.auto_window(
                self.candidates[best].image,
                self.mask_radius_input.value(),
            )
            self.set_grey_window(low, high)

        self._populating_candidates = True
        self.candidate_combo.clear()

        for number, candidate in enumerate(self.candidates, start=1):
            marker = "   (sharpest)" if number - 1 == best else ""
            self.candidate_combo.addItem(
                f"{number}:  {candidate.offset_px_unbinned:+.2f} px{marker}"
            )

        self.candidate_combo.setCurrentIndex(best)
        self._populating_candidates = False

        self.candidate_combo.setEnabled(True)

        self.show_candidate(best)

        self.refresh_buttons()

        self.set_status(
            "Candidate slices ready - pick one from the list"
        )

    def show_candidate(self, index):

        if self._populating_candidates:
            return

        if not 0 <= index < len(self.candidates):
            return

        candidate = self.candidates[index]

        self.show_float_image(candidate.image, recompute_window=False)

        marker = "  (sharpest)" if index == self.best_candidate else ""

        self.candidate_label.setText(
            f"Candidate {index + 1} / {len(self.candidates)}: COR offset "
            f"{candidate.offset_px_unbinned:+.2f} px, sharpness "
            f"{candidate.sharpness:.4g}{marker}\n"
            f"The sharpness number is a hint; judge by eye."
        )

        self.slice_label.setText(
            f"Candidate {index + 1} of the slice at height "
            f"{self.detector_rows() - 1 - self.candidate_row} pixels "
            f"(not the full reconstruction)"
        )

    def chosen_candidate_offset(self):

        index = self.candidate_combo.currentIndex()

        if not 0 <= index < len(self.candidates):
            return None

        return self.candidates[index].offset_px_unbinned

    def use_candidate(self):

        offset = self.chosen_candidate_offset()

        if offset is None:
            return

        self.cor_set_radio.setChecked(True)
        self.cor_top_input.setValue(offset)
        self.cor_bottom_input.setValue(offset)
        self.slice_offset_input.setValue(offset)

        self.preview_result = None

        self.apply_cor_values()

        self.update_thumbnail()

        self.preview_status.setText(
            f"COR offset {offset:+.2f} px chosen. Press Preview slice to "
            f"check it, or approve it straight from the list."
        )

    def approve_candidate(self):

        offset = self.chosen_candidate_offset()

        if offset is None:
            return

        self.use_candidate()

        # The candidate slice already is a preview at this offset
        self.approved_offset = offset

        self.approval_label.setText(
            f"Approved: COR offset {offset:+.2f} px (chosen from the "
            f"candidate list). Press Reconstruct."
        )

        self.preview_status.setText(
            f"Approved COR offset {offset:+.2f} px."
        )

        self.refresh_buttons()

    def reconstruct_candidate(self):

        self.approve_candidate()

        if self.approved_offset is not None:
            self.start_reconstruction()

    # -- keep the slice height in step with the slice on screen ----------
    def sync_slice_height(self, index):

        binning = getattr(self, "recon_binning", None)

        if binning is None:
            return

        row = (
            (self.recon_result_first_row + index) * binning
            + (binning - 1) / 2
        )

        self._syncing_height = True

        try:
            self.slice_height_input.setValue(
                int(round(self.detector_rows() - 1 - row))
            )
        finally:
            self._syncing_height = False

    def browse_reconstruction_at_height(self, *_):

        """Slice height (red line) -> the reconstructed slice at that height."""

        if getattr(self, "_syncing_height", False):
            return

        if self.recon_result is None or not self.browse_recon_checkbox.isChecked():
            return

        if self.is_busy():
            return

        binning = getattr(self, "recon_binning", None)

        if binning is None:
            return

        row = self.selected_slice_row()

        index = int(round(
            (row - (binning - 1) / 2) / binning
        )) - self.recon_result_first_row

        count = self.recon_result.volume.shape[0]

        if not 0 <= index < count:
            self.slice_label.setText(
                "This height is outside the reconstructed range "
                f"(slices 1-{count})"
            )
            return

        self.slice_slider.blockSignals(True)
        self.slice_slider.setValue(index)
        self.slice_slider.blockSignals(False)

        self.display_reconstruction_slice(index)

    # ------------------------------------------------------------------
    # Running jobs
    # ------------------------------------------------------------------
    def is_busy(self):

        return self.worker is not None

    def set_busy(self, busy):

        self.refresh_buttons()

    def start_job(self, function, title, on_success):

        if self.is_busy():
            return

        self.worker = JobWorker(function, self)
        self._job_success_handler = on_success

        self.worker.progress.connect(self.on_job_progress)
        self.worker.succeeded.connect(self.on_job_succeeded)
        self.worker.failed.connect(self.on_job_failed)
        self.worker.cancelled.connect(self.on_job_cancelled)
        self.worker.finished.connect(self.on_worker_finished)

        self.job_progress_start = None

        self.progress_label.setText(f"{title}...")
        self.progress_bar.setRange(0, 0)
        self.set_status(f"{title}...")

        self.set_busy(True)

        self.worker.start()

    def cancel_job(self):

        if self.worker is not None:
            self.worker.request_cancel()
            self.cancel_button.setEnabled(False)
            self.progress_label.setText("Cancelling...")

    @staticmethod
    def format_duration(seconds):

        seconds = int(max(0, seconds))
        hours, rest = divmod(seconds, 3600)
        minutes, secs = divmod(rest, 60)

        if hours:
            return f"{hours} h {minutes:02d} min"
        if minutes:
            return f"{minutes} min {secs:02d} s"
        return f"{secs} s"

    def on_job_progress(self, stage, done, total):

        text = f"{stage}: {done} / {total}"

        now = time.time()
        start = getattr(self, "job_progress_start", None)

        # progress since the first report of this job, so a resumed run
        # (which starts part-way) still gives a sensible estimate
        if start is None or stage != start[0]:
            self.job_progress_start = (stage, now, done)
        else:
            _, t0, d0 = start
            gained = done - d0
            elapsed = now - t0

            if gained > 0 and elapsed > 5 and total > d0:
                left = elapsed * (total - done) / gained
                text += (
                    f"  ({100.0 * done / max(1, total):.0f} %, "
                    f"elapsed {self.format_duration(elapsed)}, "
                    f"about {self.format_duration(left)} left)"
                )

        self.progress_label.setText(text)
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(done)

    def on_job_succeeded(self, result):

        handler = self._job_success_handler

        if handler is not None:
            try:
                handler(result)
            except Exception as error:
                QMessageBox.critical(self, "Error", str(error))

        self.progress_label.setText("Done")

    def on_job_failed(self, message):

        self.progress_label.setText("Failed")
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)

        QMessageBox.critical(self, "Job failed", message)

        self.set_status("Job failed")

    def on_job_cancelled(self):

        self.progress_label.setText("Cancelled")
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)

        self.set_status("Job cancelled")

    def on_worker_finished(self):

        worker = self.worker
        self.worker = None
        self._job_success_handler = None

        if worker is not None:
            worker.deleteLater()

        self.set_busy(False)

    def closeEvent(self, event):

        if self.worker is not None and self.worker.isRunning():
            answer = QMessageBox.question(
                self,
                "A job is running",
                "A job is still running. Closing now stops it. A "
                "reconstruction saves its progress when it stops, so you can "
                "resume it next time with the same settings.\n\n"
                "Stop it and close?",
            )

            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

            self.worker.request_cancel()
            self.worker.wait(120000)

        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------------
    def start_reconstruction(self):

        if self.projection_set is None or not self.projection_set.files:
            QMessageBox.information(
                self,
                "No projections",
                "Load a scan with matching angles first.",
            )
            return

        if self.approved_offset is None:
            QMessageBox.information(
                self,
                "Approve a preview first",
                "Preview a slice and approve it (Centre of rotation tab) "
                "before running the full reconstruction.",
            )
            return

        try:
            settings = dataclasses.replace(
                self.read_settings(),
                cor_mode="value",
                cor_offset_px=self.approved_offset,
            )

            size = jobs.estimate_job_size(
                self.xtekct_data,
                settings,
                len(self.projection_set.files),
            )

        except Exception as error:
            QMessageBox.warning(self, "Settings", str(error))
            return

        if size["gigabytes"] > 8.0:
            answer = QMessageBox.question(
                self,
                "Large volume",
                f"This volume needs about {size['gigabytes']:.1f} GB of "
                f"memory. Continue?",
            )

            if answer != QMessageBox.StandardButton.Yes:
                return

        projection_set = self.projection_set
        xtekct = self.xtekct_data

        # Checkpoints live next to the saved runs. A run stopped earlier with
        # exactly these settings can be continued.
        output_root = self.output_folder_input.text().strip()
        checkpoint_root = (
            Path(output_root) / self.xtekct_path.stem / "_checkpoints"
            if output_root
            else None
        )

        if checkpoint_root is not None:
            try:
                found = jobs.find_checkpoint(
                    checkpoint_root, projection_set, xtekct, settings
                )
            except Exception:
                found = None

            if found is not None:
                box = QMessageBox(self)
                box.setWindowTitle("Resume?")
                box.setText(
                    f"A reconstruction with exactly these settings was "
                    f"stopped at {100.0 * found['fraction']:.0f} %."
                )
                resume_button = box.addButton(
                    "Resume", QMessageBox.ButtonRole.AcceptRole
                )
                restart_button = box.addButton(
                    "Start over", QMessageBox.ButtonRole.DestructiveRole
                )
                box.addButton(QMessageBox.StandardButton.Cancel)
                box.exec()

                clicked = box.clickedButton()

                if clicked is restart_button:
                    parallel.clear_checkpoint(found["folder"])
                elif clicked is not resume_button:
                    return

            elif self.offer_to_check_stopped_run(
                checkpoint_root, projection_set, xtekct, settings
            ):
                return

        workers = self.workers_input.value()

        self.recon_settings_used = settings

        self.start_job(
            lambda progress, cancelled: jobs.run_reconstruction(
                projection_set,
                xtekct,
                settings,
                progress=progress,
                cancelled=cancelled,
                workers=workers,
                checkpoint_root=checkpoint_root,
            ),
            "Reconstructing",
            self.on_reconstruction_done,
        )

    def offer_to_check_stopped_run(
        self, checkpoint_root, projection_set, xtekct, settings
    ):

        """A stopped run exists but is not recognised as belonging to the
        current settings. Offer to check it against them (one slice is rebuilt
        and compared). Returns True when the start should be abandoned."""

        try:
            stopped = jobs.list_stopped_runs(checkpoint_root)
        except Exception:
            return False

        if not stopped:
            return False

        best = max(stopped, key=lambda run: run["fraction"])

        box = QMessageBox(self)
        box.setWindowTitle("A stopped run was found")
        box.setText(
            f"A reconstruction that was stopped at "
            f"{100.0 * best['fraction']:.0f} % exists, but it is not recorded "
            f"under these exact settings."
        )
        box.setInformativeText(
            "The app can check whether it was made with the settings that "
            "are in the window now. It rebuilds one slice from the saved "
            "projections and compares it with what was saved (a few "
            "minutes). If they agree you can resume it. If not, nothing is "
            "changed or lost."
        )
        check_button = box.addButton(
            "Check it", QMessageBox.ButtonRole.AcceptRole
        )
        box.addButton(
            "Ignore it and start a new run",
            QMessageBox.ButtonRole.DestructiveRole,
        )
        cancel_button = box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()

        clicked = box.clickedButton()

        if clicked is cancel_button:
            return True

        if clicked is not check_button:
            return False

        folder = best["folder"]

        self.start_job(
            lambda progress, cancelled: jobs.verify_stopped_run(
                projection_set,
                xtekct,
                settings,
                folder,
                checkpoint_root,
                progress=progress,
                cancelled=cancelled,
            ),
            "Checking the stopped run",
            self.on_stopped_run_checked,
        )

        return True

    def on_stopped_run_checked(self, result):

        if result["match"]:
            QMessageBox.information(
                self,
                "It matches",
                f"The stopped run ({100.0 * result['done'] / max(1, result['total']):.0f} % "
                f"of the projections) was made with exactly these settings "
                f"(difference {result['error']:.1e}).\n\n"
                "Press Run reconstruction again and choose Resume.",
            )
            return

        if result.get("reason"):
            text = result["reason"]
        else:
            text = (
                f"The saved slice differs from the one rebuilt with the "
                f"current settings (relative difference {result['error']:.1e}). "
                f"Something in the window is not what the stopped run used: "
                f"the centre of rotation, white level, filter, cutoff, "
                f"beam hardening, binning or the mirror setting."
            )

        QMessageBox.warning(
            self,
            "It does not match",
            text + "\n\nNothing was changed. Adjust the settings and check "
            "again, or start a new run.",
        )

    def on_reconstruction_done(self, result):

        self.recon_result = result

        settings = self.recon_settings_used
        self.recon_run_folder = None   # a new reconstruction = a new run folder
        self.recon_binning = settings.binning

        self.recon_result_first_row = (
            settings.z_rows[0] if settings.z_rows else 0
        )

        count = result.volume.shape[0]

        # One grey window for the whole stack, so scrolling does not flicker.
        # It keeps the preview's window unless the user asked for automatic.
        if self.grey_auto:
            low, high = viewing.auto_window(
                result.volume[count // 2],
                settings.mask_radius_percent,
            )
            self.set_grey_window(low, high)

        self.recon_grey_range = self.current_grey_window()

        self.slice_slider.setRange(0, count - 1)
        self.slice_slider.setEnabled(True)
        self.slice_slider.setValue(count // 2)

        # Show the middle slice (setValue does nothing if it did not change)
        self.display_reconstruction_slice(count // 2)

        offset = result.cor_info["offset_from_centre_binned_px"]

        self.set_status(
            f"Reconstruction finished in {result.seconds:.0f} s | "
            f"COR offset {offset * settings.binning:+.2f} px"
        )

        if self.autosave_checkbox.isChecked():
            self.save_reconstruction()

    def clear_reconstruction(self):

        self.recon_result = None

        self.slice_slider.setRange(0, 0)
        self.slice_slider.setEnabled(False)
        self.slice_label.setText("No reconstruction yet")
        self.save_button.setEnabled(False)

    def save_reconstruction(self):

        if self.recon_result is None:
            return

        formats = self.selected_formats()

        if not formats:
            QMessageBox.information(
                self,
                "Output",
                "Tick at least one output format.",
            )
            return

        root = self.output_folder_input.text().strip()

        if not root:
            QMessageBox.information(
                self,
                "Output",
                "Choose an output folder.",
            )
            return

        result = self.recon_result

        # Every reconstruction gets its own folder, so nothing is overwritten.
        # Saving the same result again (e.g. to add another format) reuses it.
        if getattr(self, "recon_run_folder", None) is None:
            self.recon_run_folder = new_run_folder(
                root,
                self.xtekct_path.stem,
                self.run_label_input.text(),
            )

        folder = str(self.recon_run_folder)

        log = dict(result.settings_log)
        log["run_label"] = self.run_label_input.text().strip()
        log["saved_at"] = datetime.datetime.now().isoformat(timespec="seconds")

        try:
            # The 16-bit files use the default full-range mapping, NOT the
            # on-screen grey window, so what you were viewing when you saved
            # can never clip the saved data.
            saved = save_volume(
                result.volume,
                result.voxel_mm,
                folder,
                self.xtekct_path.stem,
                formats=formats,
                grey_range=None,
                settings=log,
            )

        except Exception as error:
            QMessageBox.critical(self, "Saving failed", str(error))
            return

        self.set_status(
            f"Saved {len(saved['files'])} items to {folder}"
        )

        self.check_for_saved_reconstruction()
        self.refresh_buttons()

        self.progress_label.setText(
            f"Saved to {folder} (grey 0-65535 = "
            f"{saved['grey_lo']:.4g}-{saved['grey_hi']:.4g} 1/mm)"
        )


def main():

    app = QApplication.instance()

    if app is None:
        app = QApplication([])

    theme.apply_theme(app)

    window = CTScanWindow()
    window.show()

    app.exec()


if __name__ == "__main__":
    main()
