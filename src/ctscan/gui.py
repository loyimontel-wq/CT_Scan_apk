
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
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
)
from PySide6.QtCore import Qt
import numpy as np

from PySide6.QtGui import QImage, QPixmap

from ctscan.io.projections import load_projection
from ctscan.io.xtekct import parse_xtekct
from ctscan.io.projections import find_projection_files
from ctscan.io.angles import read_angles
from ctscan.io.projections import match_projections


class CTScanWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        # Main window configuration
        self.setWindowTitle("CT Reconstruction")
        self.resize(1200, 750)
        self.setMinimumSize(900, 600)

        # Current scan information
        self.xtekct_path = None
        self.scan_directory = None

        # Build the application interface
        self.create_menu()
        self.create_main_layout()

        # Initial application status
        self.statusBar().showMessage("Ready - No scan loaded")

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

        # Main horizontal splitter
        splitter = QSplitter()

        # LEFT: Control panel
        self.tabs = QTabWidget()

        self.tabs.addTab(
            self.create_image_tab(),
            "Image",
        )
        self.tabs.addTab(
            self.create_cor_tab(),
            "Centre of rotation",
        )

        setup_tab = QWidget()
        setup_layout = QVBoxLayout(setup_tab)

        self.setup_info = QLabel(
            "Load a CT scan to view its metadata."
        )
        self.setup_info.setWordWrap(True)

        setup_layout.addWidget(self.setup_info)
        setup_layout.addStretch()

        self.tabs.addTab(setup_tab, "Setup")
        self.tabs.addTab(
            self.create_placeholder_tab("Calibration controls"),
            "Calibration",
        )

        self.tabs.addTab(
            self.create_placeholder_tab("Volume reconstruction controls"),
            "Volume",
        )

        # RIGHT: Image viewing area
        self.viewer = QWidget()
        viewer_layout = QVBoxLayout(self.viewer)

        self.viewer_label = QLabel(
            "Image and reconstruction viewer\n\n"
            "No image loaded"
        )

        self.viewer_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.viewer_label.setStyleSheet(
            """
            background-color: #17191d;
            color: #cccccc;
            font-size: 18px;
            """
        )

        viewer_layout.addWidget(self.viewer_label)

        # Add both panels to the splitter
        splitter.addWidget(self.tabs)
        splitter.addWidget(self.viewer)

        # Initial panel proportions
        splitter.setSizes([350, 850])

        # Make the viewing area expand more than the controls
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        # Set the splitter as the main window content
        self.setCentralWidget(splitter)

    def create_placeholder_tab(self, description):

        # Create an empty tab with an explanatory label
        tab = QWidget()
        layout = QVBoxLayout(tab)

        label = QLabel(description)
        label.setWordWrap(True)

        layout.addWidget(label)
        layout.addStretch()

        return tab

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

        # 5. Convert the NumPy array into a Qt image
        height, width = display_image.shape

        qt_image = QImage(
            display_image.data,
            width,
            height,
            display_image.strides[0],
            QImage.Format.Format_Grayscale8,
        ).copy()

        # 6. Store the original image for future resizing
        self.original_pixmap = QPixmap.fromImage(qt_image)

        # 7. Display the image at the current viewer size
        self.update_viewer_image()

    def update_viewer_image(self):

        if not hasattr(self, "original_pixmap"):
            return

        scaled_pixmap = self.original_pixmap.scaled(
            self.viewer_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        self.viewer_label.setPixmap(scaled_pixmap)
        self.viewer_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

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

    def select_xtekct_file(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select XTekCT File",
            "",
            "XTekCT Files (*.xtekct);;All Files (*)",
        )

        if not file_path:
            return

        try:
            # Store the selected file and its directory
            self.xtekct_path = Path(file_path)
            self.scan_directory = self.xtekct_path.parent

            # Read the XTekCT configuration
            self.xtekct_data = parse_xtekct(self.xtekct_path)
            # Update COR values from scan metadata
            self.update_cor_metadata()
            # Find projection TIFF files
            self.projection_files = find_projection_files(
                self.scan_directory
            )

            # Find the associated angle file
            angle_files = sorted(
                self.scan_directory.glob("*_ctdata.txt")
            )

            self.angle_file = (
                angle_files[0] if len(angle_files) == 1 else None
            )

            # Reset projection matching information
            self.angle_data = None
            self.projection_set = None
            self.projection_index = 0

            # Reset navigation controls
            self.projection_slider.setRange(0, 0)
            self.projection_slider.setEnabled(False)

            self.previous_button.setEnabled(False)
            self.next_button.setEnabled(False)

            self.projection_info.setText("No projection selected")

            # Match TIFF files to angle records
            if self.angle_file is not None:

                self.angle_data = read_angles(self.angle_file)

                self.projection_set = match_projections(
                    self.projection_files,
                    self.angle_data,
                )

                # Initialise projection navigation
                if self.projection_set.files:

                    total = len(self.projection_set.files)

                    self.projection_slider.setRange(0, total - 1)
                    self.projection_slider.setEnabled(True)

                    # Display the first matched projection
                    self.update_projection(0)

                else:
                    self.projection_info.setText(
                        "No matched projections available"
                    )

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
                "CentreOfRotationTop",
                "CentreOfRotationBottom",
            ]

            # Build scan information
            lines = [
                f"Scan file: {self.xtekct_path.name}",
                f"Scan folder: {self.scan_directory}",
                "",
                "ACQUISITION AND GEOMETRY",
                "------------------------",
            ]

            for key in display_keys:
                if key in self.xtekct_data:
                    lines.append(
                        f"{key}: {self.xtekct_data[key]}"
                    )

            # Projection information
            lines.extend([
                "",
                "PROJECTION DATA",
                "---------------",
                f"TIFF files found: {len(self.projection_files)}",
            ])

            if self.angle_file is not None:

                lines.extend([
                    f"Angle file: {self.angle_file.name}",
                    f"Angle records: {len(self.angle_data.angles)}",
                    f"Matched projections: {len(self.projection_set.files)}",
                    f"Missing TIFF numbers: "
                    f"{len(self.projection_set.missing_tiff_numbers)}",
                    f"Unmatched TIFF numbers: "
                    f"{len(self.projection_set.unmatched_tiff_numbers)}",
                    f"Duplicate TIFF numbers: "
                    f"{len(self.projection_set.duplicate_tiff_numbers)}",
                    f"Duplicate angle numbers: "
                    f"{len(self.projection_set.duplicate_angle_numbers)}",
                    f"Malformed angle rows: "
                    f"{len(self.angle_data.malformed_rows)}",
                ])

            elif len(angle_files) == 0:
                lines.append("Angle file: NOT FOUND")

            else:
                lines.append("Multiple angle files found:")
                for angle_file in angle_files:
                    lines.append(f" - {angle_file.name}")

            # Display scan information in the Setup tab
            self.setup_info.setText("\n".join(lines))

            # Update application status
            self.statusBar().showMessage(
                f"Scan loaded | {len(self.projection_files)} TIFF files found"
            )

        except Exception as error:

            QMessageBox.critical(
                self,
                "Scan Loading Error",
                str(error),
            )

            self.statusBar().showMessage(
                "Scan loading failed"
            )


            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select XTekCT File",
                "",
                "XTekCT Files (*.xtekct);;All Files (*)",
            )

            if not file_path:
                return

            try:
                # Store the selected file
                self.xtekct_path = Path(file_path)

                # Automatically obtain its containing directory
                self.scan_directory = self.xtekct_path.parent

                # Read the XTekCT configuration
                self.xtekct_data = parse_xtekct(self.xtekct_path)

                # Find projection TIFF files
                self.projection_files = find_projection_files(
                    self.scan_directory
                )
        
                
                # Find the associated angle file
                angle_files = sorted(
                    self.scan_directory.glob("*_ctdata.txt")
                )

                self.angle_file = (
                    angle_files[0] if len(angle_files) == 1 else None
                )
                # Match TIFF files to angle records
                self.angle_data = None
                self.projection_set = None
                self.projection_index = 0

                # Reset navigation controls before loading a new scan
                self.projection_slider.setRange(0, 0)
                self.projection_slider.setEnabled(False)

                self.previous_button.setEnabled(False)
                self.next_button.setEnabled(False)

                self.projection_info.setText("No projection selected")

                if self.angle_file is not None:

                    self.angle_data = read_angles(self.angle_file)

                    self.projection_set = match_projections(
                        self.projection_files,
                        self.angle_data,
                    )

                    if self.projection_set.files:

                        total = len(self.projection_set.files)

                        self.projection_slider.setRange(0, total - 1)
                        self.projection_slider.setEnabled(True)

                        self.update_projection(0)

                    else:
                        self.projection_info.setText(
                            "No matched projections available"
                        )   
                if self.angle_file:
                    lines.append(
                        f"Angle file: {self.angle_file.name}"
                    )
                elif len(angle_files) == 0:
                    lines.append("Angle file: NOT FOUND")
                else:
                    lines.append("Multiple angle files found:")
                    for angle_file in angle_files:
                        lines.append(f" - {angle_file.name}")

                # Display scan information in the Setup tab
                self.setup_info.setText("\n".join(lines))

                # Keep the projection image visible
                self.statusBar().showMessage(
                    f"Scan loaded | {len(self.projection_files)} TIFF files found"
                )

            except Exception as error:

                QMessageBox.critical(
                    self,
                    "Scan Loading Error",
                    str(error),
                )

                self.statusBar().showMessage(
                    "Scan loading failed"
                )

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

    def create_cor_tab(self):

        tab = QWidget()
        layout = QVBoxLayout(tab)

        # --------------------------------
        # Centre of rotation mode
        # --------------------------------
        cor_group = QGroupBox("Centre of rotation")
        cor_layout = QVBoxLayout(cor_group)

        self.cor_auto_radio = QRadioButton("Automatic")
        self.cor_manual_radio = QRadioButton("Manual")
        self.cor_set_radio = QRadioButton("Set value")

        # Manual is the initial selection
        self.cor_manual_radio.setChecked(True)

        cor_layout.addWidget(self.cor_auto_radio)
        cor_layout.addWidget(self.cor_manual_radio)
        cor_layout.addWidget(self.cor_set_radio)

        # Detector top and bottom values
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

        self.apply_cor_button.clicked.connect(
            self.apply_cor_values
        )

        self.apply_cor_button.setEnabled(False)

        cor_layout.addWidget(self.apply_cor_button)

        self.cor_top_readout = QLabel(
            "Not loaded"
        )

        self.cor_bottom_readout = QLabel(
            "Not loaded"
        )

        cor_layout.addWidget(self.cor_top_readout)
        cor_layout.addWidget(self.cor_bottom_readout)

        self.cor_auto_radio.toggled.connect(self.update_cor_mode)
        self.cor_manual_radio.toggled.connect(self.update_cor_mode)
        self.cor_set_radio.toggled.connect(self.update_cor_mode)

        layout.addWidget(cor_group)

        # --------------------------------
        # Slice selection
        # --------------------------------
        slice_group = QGroupBox("Slice selection")
        slice_layout = QVBoxLayout(slice_group)

        self.single_slice_radio = QRadioButton("Single")
        self.dual_upper_radio = QRadioButton("Dual upper")
        self.dual_lower_radio = QRadioButton("Dual lower")

        self.single_slice_radio.setChecked(True)

        slice_layout.addWidget(self.single_slice_radio)
        slice_layout.addWidget(self.dual_upper_radio)
        slice_layout.addWidget(self.dual_lower_radio)

        # Slice height
        slice_form = QFormLayout()

        self.slice_height_input = QSpinBox()
        self.slice_height_input.setRange(0, 2047)
        self.slice_height_input.setValue(820)
        self.slice_height_input.setSuffix(" pixels")

        slice_form.addRow(
            "Slice height:",
            self.slice_height_input,
        )

        # Initial slice offset
        self.slice_offset_input = QDoubleSpinBox()
        self.slice_offset_input.setRange(-2048.0, 2048.0)
        self.slice_offset_input.setDecimals(3)
        self.slice_offset_input.setSingleStep(0.25)
        self.slice_offset_input.setSuffix(" px")

        slice_form.addRow(
            "Initial slice offset:",
            self.slice_offset_input,
        )

        slice_layout.addLayout(slice_form)

        layout.addWidget(slice_group)

        # --------------------------------
        # Display options
        # --------------------------------
        self.show_cor_checkbox = QCheckBox(
            "Show centre of rotation"
        )

        layout.addWidget(self.show_cor_checkbox)

        # --------------------------------
        # Status information
        # --------------------------------
        self.cor_status = QLabel(
            "COR settings have not yet been applied."
        )
        self.cor_status.setWordWrap(True)

        layout.addWidget(self.cor_status)

        layout.addStretch()

        return tab

    def update_cor_mode(self):

        set_value_enabled = self.cor_set_radio.isChecked()

        self.cor_top_input.setEnabled(set_value_enabled)
        self.cor_bottom_input.setEnabled(set_value_enabled)
        self.apply_cor_button.setEnabled(set_value_enabled)

        if self.cor_auto_radio.isChecked():
            mode = "Automatic"

        elif self.cor_manual_radio.isChecked():
            mode = "Manual"

        else:
            mode = "Set value"

        self.cor_status.setText(
            f"Selected COR mode: {mode}"
        )

    def update_cor_metadata(self):

        if not hasattr(self, "xtekct_data"):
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

        if not hasattr(self, "xtekct_data"):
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

        self.cor_status.setText(
            "Manual COR values applied successfully."
        )

        self.statusBar().showMessage(
            "Manual COR values applied"
        )


def main():

    app = QApplication.instance()

    if app is None:
        app = QApplication([])

    window = CTScanWindow()
    window.show()

    app.exec()


if __name__ == "__main__":
    main()
