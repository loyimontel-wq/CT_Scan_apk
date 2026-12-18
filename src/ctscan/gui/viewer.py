"""The image viewer on the right-hand side: a real zoomable, pannable canvas
with a toolbar above it and an information strip below it.

The canvas (ZoomLabel) is the same one that shows projections, previews, COR
candidates and reconstructed slices; nothing here is a placeholder.
"""

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ctscan.gui import theme


class ZoomLabel(QLabel):
    """Image canvas. Mouse wheel = zoom towards the cursor, drag = move,
    double-click = fit to window. Zoom and position are kept while you scroll
    through slices of the same size. Pixels are drawn unsmoothed above 150 %
    so fine detail can be judged honestly."""

    MAX_ZOOM = 40.0           # relative to "fit"

    # (percent of real image pixels, is the view fitted to the window)
    viewChanged = Signal(float, bool)

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self._pixmap = None
        self._zoom = 1.0           # 1 = fit to window
        self._pan = QPointF(0.0, 0.0)
        self._drag_start = None
        self.setMinimumSize(240, 240)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    # -- public ----------------------------------------------------------
    def set_source(self, pixmap):

        changed_size = (
            self._pixmap is None or pixmap.size() != self._pixmap.size()
        )

        if changed_size:
            self._zoom = 1.0
            self._pan = QPointF(0.0, 0.0)

        self._pixmap = pixmap
        self.update()

        if changed_size:
            self._emit_view()

    def reset_view(self):

        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.update()
        self._emit_view()

    def set_zoom_percent(self, percent):

        """Zoom to `percent` of the real image size (anchored on the centre)."""

        if self._pixmap is None or self._pixmap.isNull():
            return

        fit = self._fit_scale()

        if fit <= 0:
            return

        self._zoom = min(max((percent / 100.0) / fit, 1.0), self.MAX_ZOOM)

        if self._zoom <= 1.0:
            self._pan = QPointF(0.0, 0.0)
        else:
            self._limit_pan()

        self.update()
        self._emit_view()

    # -- geometry --------------------------------------------------------
    def _fit_scale(self):

        if self._pixmap is None or self._pixmap.isNull():
            return 1.0

        return min(
            self.width() / self._pixmap.width(),
            self.height() / self._pixmap.height(),
        )

    def _scale(self):

        return self._fit_scale() * self._zoom

    def _emit_view(self):

        if self._pixmap is None or self._pixmap.isNull():
            return

        self.viewChanged.emit(self._scale() * 100.0, self._zoom <= 1.0)

    def _top_left(self, scale):

        return QPointF(
            (self.width() - self._pixmap.width() * scale) / 2.0 + self._pan.x(),
            (self.height() - self._pixmap.height() * scale) / 2.0 + self._pan.y(),
        )

    def _limit_pan(self):

        # keep at least part of the image on screen
        scale = self._scale()
        width = self._pixmap.width() * scale
        height = self._pixmap.height() * scale

        limit_x = max(0.0, (width + self.width()) / 2.0 - 40.0)
        limit_y = max(0.0, (height + self.height()) / 2.0 - 40.0)

        self._pan.setX(min(max(self._pan.x(), -limit_x), limit_x))
        self._pan.setY(min(max(self._pan.y(), -limit_y), limit_y))

    # -- events ----------------------------------------------------------
    def resizeEvent(self, event):

        super().resizeEvent(event)
        self._emit_view()

    def paintEvent(self, event):

        if self._pixmap is None or self._pixmap.isNull():
            super().paintEvent(event)
            return

        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme.VIEWER_BACKGROUND))

        scale = self._scale()
        top_left = self._top_left(scale)

        painter.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform,
            scale < 1.5,
        )

        target = QRectF(
            top_left.x(),
            top_left.y(),
            self._pixmap.width() * scale,
            self._pixmap.height() * scale,
        )

        painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))

        if self._zoom > 1.0:
            painter.setPen(QColor(theme.TEXT_SECONDARY))
            painter.drawText(
                10,
                self.height() - 10,
                "wheel: zoom   drag: move   double-click: fit",
            )

        painter.end()

    def wheelEvent(self, event):

        if self._pixmap is None or self._pixmap.isNull():
            return

        steps = event.angleDelta().y() / 120.0

        if steps == 0:
            return

        old_scale = self._scale()
        cursor = event.position()

        image_point = (cursor - self._top_left(old_scale)) / old_scale

        self._zoom = min(max(self._zoom * (1.25 ** steps), 1.0), self.MAX_ZOOM)

        new_scale = self._scale()

        if self._zoom <= 1.0:
            self._pan = QPointF(0.0, 0.0)
        else:
            # keep the point under the cursor where it was
            wanted = cursor - image_point * new_scale
            base = self._top_left(new_scale) - self._pan
            self._pan = wanted - base
            self._limit_pan()

        self.update()
        self._emit_view()
        event.accept()

    def mousePressEvent(self, event):

        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._pixmap is not None
            and self._zoom > 1.0
        ):
            self._drag_start = (event.position(), QPointF(self._pan))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):

        if self._drag_start is None:
            return

        start, pan = self._drag_start
        self._pan = pan + (event.position() - start)
        self._limit_pan()
        self.update()

    def mouseReleaseEvent(self, event):

        self._drag_start = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, event):

        self.reset_view()


class ImageViewer(QWidget):
    """Toolbar + ZoomLabel canvas + information strip."""

    fullscreenToggled = Signal(bool)

    ZOOM_CHOICES = ("Fit", "25 %", "50 %", "100 %", "200 %", "400 %", "800 %")

    def __init__(self, parent=None):
        super().__init__(parent)

        # ---- toolbar ------------------------------------------------------
        toolbar = QFrame()
        toolbar.setObjectName("viewerToolbar")
        bar = QHBoxLayout(toolbar)
        bar.setContentsMargins(10, 8, 10, 8)
        bar.setSpacing(8)

        self.preview_button = QPushButton("Preview slice")
        self.preview_button.setProperty("class", "primary")
        self.preview_button.setIcon(theme.make_icon("play", "#FFFFFF"))
        self.preview_button.setToolTip(
            "Reconstruct the slice at the chosen height with the current settings"
        )

        self.zoom_combo = QComboBox()
        self.zoom_combo.setEditable(True)
        self.zoom_combo.lineEdit().setReadOnly(True)
        self.zoom_combo.addItems(self.ZOOM_CHOICES)
        self.zoom_combo.setMinimumWidth(96)
        self.zoom_combo.setToolTip("Zoom (or use the mouse wheel over the image)")

        self.fit_button = QToolButton()
        self.fit_button.setIcon(theme.make_icon("fit"))
        self.fit_button.setToolTip("Fit to window (or double-click the image)")

        self.fullscreen_button = QToolButton()
        self.fullscreen_button.setIcon(theme.make_icon("fullscreen"))
        self.fullscreen_button.setCheckable(True)
        self.fullscreen_button.setToolTip("Full screen (Esc to leave)")

        bar.addWidget(self.preview_button)
        bar.addStretch(1)
        bar.addWidget(QLabel("Zoom"))
        bar.addWidget(self.zoom_combo)
        bar.addWidget(self.fit_button)
        bar.addWidget(self.fullscreen_button)

        # ---- canvas -------------------------------------------------------
        self.canvas = ZoomLabel("Image and reconstruction viewer\n\nNo image loaded")
        self.canvas.setObjectName("canvas")

        # ---- information strip -------------------------------------------
        strip = QFrame()
        strip.setObjectName("infoStrip")
        info = QHBoxLayout(strip)
        info.setContentsMargins(12, 6, 12, 6)
        info.setSpacing(18)

        self.slice_label = QLabel("")
        self.dims_label = QLabel("")
        self.range_label = QLabel("")
        self.range_label.setAlignment(Qt.AlignmentFlag.AlignRight)

        info.addWidget(self.slice_label)
        info.addWidget(self.dims_label)
        info.addStretch(1)
        info.addWidget(self.range_label)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(toolbar)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(strip)

        # ---- wiring -------------------------------------------------------
        self.zoom_combo.activated.connect(self._zoom_chosen)
        self.fit_button.clicked.connect(self.canvas.reset_view)
        self.canvas.viewChanged.connect(self._view_changed)
        self.fullscreen_button.toggled.connect(self.fullscreenToggled)

    # -- public ---------------------------------------------------------
    def set_info(self, slice_text=None, dims=None, value_text=None):

        """Update the strip below the image. None leaves a field unchanged,
        an empty string clears it."""

        if slice_text is not None:
            self.slice_label.setText(slice_text)
        if dims is not None:
            self.dims_label.setText(dims)
        if value_text is not None:
            self.range_label.setText(value_text)

    def set_fullscreen_checked(self, checked):

        self.fullscreen_button.blockSignals(True)
        self.fullscreen_button.setChecked(checked)
        self.fullscreen_button.blockSignals(False)

    # -- internals ------------------------------------------------------
    def _zoom_chosen(self, index):

        text = self.zoom_combo.itemText(index)

        if text == "Fit":
            self.canvas.reset_view()
            return

        try:
            percent = float(text.replace("%", "").strip())
        except ValueError:
            return

        self.canvas.set_zoom_percent(percent)

    def _view_changed(self, percent, is_fit):

        self.zoom_combo.blockSignals(True)
        self.zoom_combo.setEditText(
            f"Fit ({percent:.0f} %)" if is_fit else f"{percent:.0f} %"
        )
        self.zoom_combo.blockSignals(False)
