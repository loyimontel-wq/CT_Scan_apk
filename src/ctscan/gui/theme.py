"""Dark industrial look for the whole application: colours, one stylesheet and
a small set of line icons drawn in code (no image files needed)."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
)





# NEC-inspired mixed light/dark application theme

# Brand colours
PERSIAN_BLUE = "#1825AA"
CERULEAN = "#008AAB"
ROYAL_BLUE = "#29479B"
DEEP_NAVY = "#0C0033"
PURE_WHITE = "#FFFFFF"

# Light workspace surfaces
BACKGROUND = "#F0F2F7"
PANEL = "#FFFFFF"
PANEL_2 = "#F7F8FB"
INPUT = "#FFFFFF"

# Text
TEXT = "#202B40"
TEXT_SECONDARY = "#66738A"
TEXT_DISABLED = "#929DB0"

# Borders and separators
BORDER = "#DCE2EC"

# Image viewer
VIEWER_BACKGROUND = DEEP_NAVY

# Interactive states
PRIMARY = ROYAL_BLUE
PRIMARY_HOVER = "#3557B0"
ACTIVE = PERSIAN_BLUE
HIGHLIGHT = CERULEAN

# Status colours
SUCCESS = "#23845F"
WARNING = "#B7791F"
ERROR = "#C43D4B"



# --------------------------------------------------------------------------
# Icons
# --------------------------------------------------------------------------
def make_icon(name: str, color: str = TEXT, size: int = 20) -> QIcon:
    """Simple monochrome line icon. Drawn on a 24 x 24 grid, 2x for sharpness."""
    scale = 2
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 24.0, size / 24.0)

    pen = QPen(QColor(color), 1.8)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    if name == "image":
        painter.drawRoundedRect(QRectF(3, 4, 18, 16), 2, 2)
        path = QPainterPath(QPointF(4, 17))
        path.lineTo(9, 11)
        path.lineTo(13, 15)
        path.lineTo(16, 12)
        path.lineTo(20, 17)
        painter.drawPath(path)
        painter.drawEllipse(QPointF(8, 8.5), 1.5, 1.5)
    elif name == "cor":
        painter.drawEllipse(QPointF(12, 12), 7, 7)
        painter.drawLine(QPointF(12, 2), QPointF(12, 22))
        painter.drawLine(QPointF(2, 12), QPointF(22, 12))
    elif name == "setup":
        for y, knob in ((6, 8), (12, 16), (18, 11)):
            painter.drawLine(QPointF(3, y), QPointF(21, y))
            painter.setBrush(QColor(BACKGROUND))
            painter.drawEllipse(QPointF(knob, y), 2.3, 2.3)
            painter.setBrush(Qt.BrushStyle.NoBrush)
    elif name == "calibration":
        painter.drawArc(QRectF(3, 5, 18, 18), 0, 180 * 16)
        painter.drawLine(QPointF(12, 14), QPointF(17, 8))
        painter.drawLine(QPointF(3, 14), QPointF(21, 14))
    elif name == "volume":
        hexagon = QPolygonF([
            QPointF(12, 2.5), QPointF(20.5, 7.2), QPointF(20.5, 16.8),
            QPointF(12, 21.5), QPointF(3.5, 16.8), QPointF(3.5, 7.2),
        ])
        painter.drawPolygon(hexagon)
        painter.drawLine(QPointF(12, 12), QPointF(12, 21.5))
        painter.drawLine(QPointF(12, 12), QPointF(3.5, 7.2))
        painter.drawLine(QPointF(12, 12), QPointF(20.5, 7.2))
    elif name == "play":
        painter.setBrush(QColor(color))
        painter.drawPolygon(QPolygonF([
            QPointF(7, 4.5), QPointF(19, 12), QPointF(7, 19.5),
        ]))
    elif name == "fit":
        for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            x = 12 - sx * 8
            y = 12 - sy * 8
            painter.drawLine(QPointF(x, y), QPointF(x + sx * 5, y))
            painter.drawLine(QPointF(x, y), QPointF(x, y + sy * 5))
    elif name == "fullscreen":
        for sx, sy in ((1, 1), (-1, -1)):
            x = 12 - sx * 8
            y = 12 - sy * 8
            painter.drawLine(QPointF(x, y), QPointF(x + sx * 6, y))
            painter.drawLine(QPointF(x, y), QPointF(x, y + sy * 6))
        painter.drawLine(QPointF(14, 10), QPointF(20, 4))
        painter.drawLine(QPointF(10, 14), QPointF(4, 20))
    elif name == "info":
        painter.drawEllipse(QPointF(12, 12), 9, 9)
        painter.drawLine(QPointF(12, 11), QPointF(12, 17))
        painter.drawPoint(QPointF(12, 7.5))
    elif name == "dot":
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        painter.drawEllipse(QPointF(12, 12), 6, 6)

    painter.end()
    return QIcon(pixmap)


# --------------------------------------------------------------------------
# Palette + stylesheet
# --------------------------------------------------------------------------
def build_palette() -> QPalette:
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: BACKGROUND,
        QPalette.ColorRole.WindowText: TEXT,
        QPalette.ColorRole.Base: INPUT,
        QPalette.ColorRole.AlternateBase: PANEL,
        QPalette.ColorRole.Text: TEXT,
        QPalette.ColorRole.Button: PANEL_2,
        QPalette.ColorRole.ButtonText: TEXT,
        QPalette.ColorRole.BrightText: "#FFFFFF",
        QPalette.ColorRole.Highlight: PRIMARY,
        QPalette.ColorRole.HighlightedText: "#FFFFFF",
        QPalette.ColorRole.ToolTipBase: PANEL_2,
        QPalette.ColorRole.ToolTipText: TEXT,
        QPalette.ColorRole.PlaceholderText: TEXT_DISABLED,
        QPalette.ColorRole.Link: HIGHLIGHT,
    }
    for role, colour in roles.items():
        palette.setColor(role, QColor(colour))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(TEXT_DISABLED))
    return palette


def build_stylesheet() -> str:
    return f"""
* {{
    font-size: 10pt;
}}
QWidget {{
    background-color: {BACKGROUND};
    color: {TEXT};
}}
QLabel, QCheckBox, QRadioButton {{
    background: transparent;
}}
QLabel:disabled, QCheckBox:disabled, QRadioButton:disabled {{
    color: {TEXT_DISABLED};
}}
QToolTip {{
    background-color: {PANEL_2};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 4px;
}}

/* ---- panels ---------------------------------------------------------- */
QGroupBox {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 16px;
    padding: 16px 10px 10px 10px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 3px 10px;
    background-color: {PANEL_2};
    border: 1px solid {BORDER};
    border-radius: 5px;
    color: {TEXT};
}}
QGroupBox QLabel {{
    font-weight: normal;
}}
QScrollArea {{
    border: none;
    background-color: {BACKGROUND};
}}
QScrollArea > QWidget > QWidget {{
    background-color: {BACKGROUND};
}}

/* ---- inputs ---------------------------------------------------------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {INPUT};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 4px 6px;
    selection-background-color: {PRIMARY};
    min-height: 20px;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {HIGHLIGHT};
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {TEXT_DISABLED};
    background-color: {PANEL};
}}
QComboBox QAbstractItemView {{
    background-color: {PANEL_2};
    border: 1px solid {BORDER};
    selection-background-color: {PRIMARY};
    outline: none;
}}

/* ---- buttons --------------------------------------------------------- */
QPushButton, QToolButton {{
    background-color: {PANEL_2};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 14px;
}}
QPushButton:hover, QToolButton:hover {{
    border: 1px solid {HIGHLIGHT};
}}
QPushButton:pressed, QToolButton:pressed {{
    background-color: {PRIMARY};
}}
QPushButton:disabled, QToolButton:disabled {{
    color: {TEXT_DISABLED};
    background-color: {PANEL};
    border: 1px solid {PANEL_2};
}}
QPushButton[class="primary"] {{
    background-color: {PRIMARY};
    border: 1px solid {PRIMARY};
    color: #FFFFFF;
    font-weight: 600;
    padding: 8px 22px;
}}
QPushButton[class="primary"]:hover {{
    background-color: {PRIMARY_HOVER};
    border: 1px solid {HIGHLIGHT};
}}
QPushButton[class="primary"]:disabled {{
    background-color: {PANEL_2};
    border: 1px solid {BORDER};
    color: {TEXT_DISABLED};
}}
QToolButton:checked {{
    background-color: {PRIMARY};
    border: 1px solid {PRIMARY};
}}
QToolButton#sectionHeader:checked {{
    background-color: {PANEL_2};
    border: 1px solid {BORDER};
}}
QToolButton#sectionHeader {{
    background-color: {PANEL_2};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 10px;
    font-weight: 600;
    text-align: left;
}}

/* ---- navigation tabs ------------------------------------------------- */
QTabBar#nav {{
    background-color: {BACKGROUND};
}}
QTabBar#nav::tab {{
    background-color: {INPUT};
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER};
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 9px 20px;
    margin-right: 3px;
}}
QTabBar#nav::tab:hover {{
    background-color: {PANEL_2};
    color: {TEXT};
}}
QTabBar#nav::tab:selected {{
    background-color: {PRIMARY};
    color: #FFFFFF;
    border: 1px solid {PRIMARY};
    font-weight: 600;
}}

/* ---- progress, sliders, scrollbars ----------------------------------- */
QProgressBar {{
    background-color: {INPUT};
    border: 1px solid {BORDER};
    border-radius: 5px;
    min-height: 10px;
    max-height: 10px;
}}
QProgressBar::chunk {{
    background-color: {PRIMARY};
    border-radius: 4px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {BORDER};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {PRIMARY};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {HIGHLIGHT};
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 7px;
}}
QScrollBar:vertical {{
    background: {BACKGROUND};
    width: 11px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {BORDER};
    border-radius: 5px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: {TEXT_DISABLED};
}}
QScrollBar:horizontal {{
    background: {BACKGROUND};
    height: 11px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {BORDER};
    border-radius: 5px;
    min-width: 28px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0px;
    height: 0px;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: none;
}}

/* ---- menus ----------------------------------------------------------- */
QMenuBar {{
    background-color: {PANEL};
    border-bottom: 1px solid {BORDER};
}}
QMenuBar::item {{
    background: transparent;
    padding: 5px 12px;
}}
QMenuBar::item:selected {{
    background-color: {PRIMARY};
}}
QMenu {{
    background-color: {PANEL_2};
    border: 1px solid {BORDER};
}}
QMenu::item {{
    padding: 6px 24px;
}}
QMenu::item:selected {{
    background-color: {PRIMARY};
}}
QSplitter::handle {{
    background-color: {BACKGROUND};
}}

/* ---- viewer ---------------------------------------------------------- */
#viewerToolbar {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}}
#viewerToolbar QPushButton, #viewerToolbar QToolButton, #viewerToolbar QComboBox {{
    background-color: {PANEL_2};
}}
#viewerToolbar QPushButton[class="primary"] {{
    background-color: {PRIMARY};
}}
#canvas {{
    background-color: {VIEWER_BACKGROUND};
    color: {TEXT_SECONDARY};
    border-left: 1px solid {BORDER};
    border-right: 1px solid {BORDER};
    font-size: 12pt;
}}
#infoStrip {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    border-bottom-left-radius: 8px;
    border-bottom-right-radius: 8px;
}}
#infoStrip QLabel {{
    color: {TEXT_SECONDARY};
    background: transparent;
}}

/* ---- bottom action bar ----------------------------------------------- */
#actionBar {{
    background-color: {PANEL};
    border-top: 1px solid {BORDER};
}}
#actionBar QLabel {{
    background: transparent;
}}
#statusText {{
    font-weight: 600;
}}
#progressText {{
    color: {TEXT_SECONDARY};
    font-size: 9pt;
}}


/* ---- workspace and dock panels -------------------------------------- */

QDockWidget {{
    color: #F2F6FC;
    font-weight: 600;
    border: 1px solid #294A73;
    background-color: #12264A;
}}

QDockWidget::title {{
    background-color: #193B68;
    padding: 9px 10px;
    border-bottom: 1px solid #294A73;
}}

QToolBar {{
    background-color: #12264A;
    border: none;
    border-bottom: 1px solid #294A73;
    spacing: 6px;
    padding: 6px;
}}

QToolBar QToolButton {{
    background-color: #193B68;
    color: #F2F6FC;
    border: 1px solid #294A73;
    border-radius: 6px;
    padding: 8px 14px;
}}

QToolBar QToolButton:hover {{
    background-color: #2346B8;
    border-color: #2EA8E6;
}}

QToolBar QToolButton:checked {{
    background-color: #2346B8;
    border: 1px solid #2EA8E6;
    color: white;
}}

QMainWindow::separator {{
    background-color: #294A73;
    width: 4px;
    height: 4px;
}}

QStatusBar {{
    background-color: #12264A;
    color: #AFC1D8;
}}

"""


def apply_theme(app) -> None:
    """Call once, right after creating the QApplication."""
    app.setStyle("Fusion")
    app.setPalette(build_palette())
    app.setStyleSheet(build_stylesheet())
