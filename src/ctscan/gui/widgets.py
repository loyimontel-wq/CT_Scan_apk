"""Small reusable widgets for the main window."""

from PySide6.QtCore import QObject, QSize, Qt
from PySide6.QtWidgets import (
    QFrame,
    QSizePolicy,
    QScrollArea,
    QStackedWidget,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class CollapsibleSection(QWidget):
    """A header button that shows or hides its content. Put widgets or layouts
    into `.body` (a QVBoxLayout)."""

    def __init__(self, title: str, expanded: bool = True, parent=None):
        super().__init__(parent)

        self.header = QToolButton()
        self.header.setObjectName("sectionHeader")
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        self.header.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )

        self.content = QFrame()
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(4, 8, 4, 4)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.header)
        layout.addWidget(self.content)

        self.header.toggled.connect(self._toggled)
        self._toggled(expanded)

    def _toggled(self, expanded: bool) -> None:
        self.header.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self.content.setVisible(expanded)


class NavTabs(QObject):
    """Horizontal navigation bar (`.bar`) plus the pages it switches (`.stack`).

    Offers the three calls the window already used on QTabWidget (addTab,
    indexOf, setCurrentIndex), so the bar can sit across the whole top of the
    window while the pages sit in the left column. Every page is made
    scrollable."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.bar = QTabBar()
        self.bar.setObjectName("nav")
        self.bar.setExpanding(False)
        self.bar.setDrawBase(False)
        self.bar.setIconSize(QSize(18, 18))
        self.bar.setCursor(Qt.CursorShape.PointingHandCursor)

        self.stack = QStackedWidget()

        self._pages = []

        self.bar.currentChanged.connect(self.stack.setCurrentIndex)

    def addTab(self, widget, text, icon=None):

        if isinstance(widget, QScrollArea):
            container = widget
        else:
            container = QScrollArea()
            container.setWidgetResizable(True)
            container.setFrameShape(QFrame.Shape.NoFrame)
            container.setWidget(widget)

        self.stack.addWidget(container)
        self._pages.append((widget, container))

        if icon is not None:
            return self.bar.addTab(icon, text)

        return self.bar.addTab(text)

    def indexOf(self, widget):

        for index, (original, container) in enumerate(self._pages):
            if widget is original or widget is container:
                return index

        return -1

    def setCurrentIndex(self, index):

        self.bar.setCurrentIndex(index)
