"""A small stateful stand-in for the parts of PySide6 that main_window.py uses.

It exists only so the GUI's wiring (attribute names, signal connections, the
load -> estimate -> reconstruct -> save flow) can be exercised on a machine
without Qt or a display. It does NOT test layout, drawing or real threading:
signals are delivered immediately and QThread.start() runs the job inline.
"""
import sys
import types


class _Noop:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Noop()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Noop()


class _BoundSignal:
    def __init__(self):
        self._slots = []

    def connect(self, slot):
        self._slots.append(slot)

    def emit(self, *args):
        import inspect

        for slot in list(self._slots):
            # Like PySide6: a slot may accept fewer arguments than the signal sends.
            try:
                params = inspect.signature(slot).parameters.values()
            except (TypeError, ValueError):
                slot(*args)
                continue
            if any(p.kind == p.VAR_POSITIONAL for p in params):
                slot(*args)
            else:
                slot(*args[:len([p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])])


class Signal:
    def __init__(self, *types_):
        self._name = None

    def __set_name__(self, owner, name):
        self._name = "_signal_" + name

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        if self._name not in obj.__dict__:
            obj.__dict__[self._name] = _BoundSignal()
        return obj.__dict__[self._name]


class _Base(_Noop):
    def __init__(self, *a, **k):
        self._enabled = True

    def setEnabled(self, value):
        self._enabled = bool(value)

    def isEnabled(self):
        return self._enabled

    def deleteLater(self):
        pass


class _Signals:
    @property
    def clicked(self):
        return self._sig("clicked")

    def _sig(self, name):
        key = "_sig_" + name
        if key not in self.__dict__:
            self.__dict__[key] = _BoundSignal()
        return self.__dict__[key]


class QLabel(_Base):
    def __init__(self, text="", *a, **k):
        super().__init__()
        self._text = text

    def setText(self, text):
        self._text = text

    def text(self):
        return self._text


class QLineEdit(QLabel):
    pass


class QPushButton(_Base, _Signals):
    def __init__(self, text="", *a, **k):
        _Base.__init__(self)
        self._text = text

    def click(self):
        if self._enabled:
            self._sig("clicked").emit(False)


class _Checkable(_Base, _Signals):
    def __init__(self, text="", *a, **k):
        _Base.__init__(self)
        self._checked = False

    @property
    def toggled(self):
        return self._sig("toggled")

    def setChecked(self, value):
        value = bool(value)
        if value != self._checked:
            self._checked = value
            self._sig("toggled").emit(value)

    def isChecked(self):
        return self._checked


class QCheckBox(_Checkable):
    pass


class QRadioButton(_Checkable):
    """Radio buttons are only mutually exclusive inside one group box; the GUI creates
    each trio together, so exclusivity is handled by the test helper select_radio."""


class _NumberBox(_Base, _Signals):
    def __init__(self, *a, **k):
        _Base.__init__(self)
        self._min, self._max, self._value = 0, 99, 0

    @property
    def valueChanged(self):
        return self._sig("valueChanged")

    def setRange(self, lo, hi):
        self._min, self._max = lo, hi
        self.setValue(self._value)

    def setValue(self, value):
        value = min(max(value, self._min), self._max)
        if value != self._value:
            self._value = value
            self._sig("valueChanged").emit(value)

    def value(self):
        return self._value


class QSpinBox(_NumberBox):
    def setValue(self, value):
        super().setValue(int(round(value)))


class QDoubleSpinBox(_NumberBox):
    def __init__(self, *a, **k):
        super().__init__()
        self._min, self._max, self._value = 0.0, 99.99, 0.0


class QSlider(_NumberBox):
    def __init__(self, *a, **k):
        super().__init__()
        self._enabled = True


class QComboBox(_Base):
    def __init__(self, *a, **k):
        super().__init__()
        self._items, self._index = [], 0

    def addItems(self, items):
        self._items.extend(items)

    def currentText(self):
        return self._items[self._index] if self._items else ""


class QProgressBar(_Base):
    def __init__(self, *a, **k):
        super().__init__()
        self._min, self._max, self._value = 0, 100, 0

    def setRange(self, lo, hi):
        self._min, self._max = lo, hi

    def setValue(self, v):
        self._value = v

    def value(self):
        return self._value

    def maximum(self):
        return self._max


class QThread(_Base, _Signals):
    def __init__(self, parent=None):
        _Base.__init__(self)

    @property
    def finished(self):
        return self._sig("finished")

    def start(self):
        self.run()
        self.finished.emit()

    def wait(self, ms=0):
        return True

    def isRunning(self):
        return False


class _StatusBar:
    def __init__(self):
        self.messages = []

    def showMessage(self, text, *a):
        self.messages.append(text)


class QMainWindow(_Base):
    def __init__(self, *a, **k):
        super().__init__()
        self._status = _StatusBar()

    def statusBar(self):
        return self._status

    def resizeEvent(self, event):
        pass

    def closeEvent(self, event):
        pass


class QMessageBox(_Noop):
    calls = []

    class StandardButton:
        Yes = "Yes"
        No = "No"

    @classmethod
    def _record(cls, kind, *args):
        cls.calls.append((kind, args))
        return cls.StandardButton.Yes

    @classmethod
    def critical(cls, *a):
        return cls._record("critical", *a)

    @classmethod
    def warning(cls, *a):
        return cls._record("warning", *a)

    @classmethod
    def information(cls, *a):
        return cls._record("information", *a)

    @classmethod
    def question(cls, *a):
        return cls._record("question", *a)


class QFileDialog(_Noop):
    next_open = ""
    next_dir = ""

    @classmethod
    def getOpenFileName(cls, *a):
        return cls.next_open, ""

    @classmethod
    def getExistingDirectory(cls, *a):
        return cls.next_dir


class QImage:
    class Format:
        Format_Grayscale8 = 1

    def __init__(self, data, width, height, stride, fmt):
        self.shape = (height, width)

    def copy(self):
        return self


class QPixmap:
    last = None

    @classmethod
    def fromImage(cls, image):
        cls.last = cls()
        cls.last.shape = image.shape
        return cls.last

    def scaled(self, *a, **k):
        return self


class QApplication(_Noop):
    @staticmethod
    def instance():
        return None


class _Enum(_Noop):
    pass


def install():
    """Register the stand-in modules (only call when real PySide6 is absent)."""
    widgets = types.ModuleType("PySide6.QtWidgets")
    for cls in (QApplication, QFileDialog, QLabel, QMainWindow, QMessageBox, QPushButton, QSlider,
                QDoubleSpinBox, QCheckBox, QRadioButton, QSpinBox, QComboBox, QLineEdit, QProgressBar):
        setattr(widgets, cls.__name__, cls)
    for name in ("QSplitter", "QTabWidget", "QVBoxLayout", "QWidget", "QHBoxLayout", "QGroupBox",
                 "QFormLayout", "QScrollArea"):
        setattr(widgets, name, type(name, (_Base,), {}))

    core = types.ModuleType("PySide6.QtCore")
    core.Qt = _Enum()
    core.QThread = QThread
    core.Signal = Signal

    gui = types.ModuleType("PySide6.QtGui")
    gui.QImage = QImage
    gui.QPixmap = QPixmap

    package = types.ModuleType("PySide6")
    package.QtWidgets, package.QtCore, package.QtGui = widgets, core, gui
    sys.modules.update({
        "PySide6": package,
        "PySide6.QtWidgets": widgets,
        "PySide6.QtCore": core,
        "PySide6.QtGui": gui,
    })
