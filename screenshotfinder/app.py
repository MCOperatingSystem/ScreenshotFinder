"""ScreenshotFinder window: drop a screenshot, press Find."""

from __future__ import annotations

import os
import sys
import traceback

import numpy as np
from PIL import Image
from PyQt6.QtCore import QObject, Qt, QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QGuiApplication, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import __version__, parallel
from .assets import VERSIONS
from .messages import parse_center, plain_error


def open_outside(path):
    """Opens a folder in the file manager as its own app. Opened the plain way,
    the file manager (and its thumbnail makers) would be counted as part of
    ScreenshotFinder in the system monitor, which then shows ScreenshotFinder
    busy long after the search is done."""
    import shutil
    import subprocess

    if shutil.which("systemd-run") and shutil.which("xdg-open"):
        try:
            subprocess.Popen(["systemd-run", "--user", "--scope", "--quiet", "--slice=app.slice",
                              "xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
            return
        except OSError:
            pass
    QDesktopServices.openUrl(QUrl.fromLocalFile(path))


class Worker(QObject):
    progress = pyqtSignal(str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, path, version, fov, center, rng, y_min, y_max, debug_dir=None):
        super().__init__()
        self.args = (path, version, fov, center, rng, y_min, y_max)
        self.debug_dir = debug_dir

    def run(self):
        try:
            from .assets import Assets, find_client_jar
            from .auto import find
            from .solver import algo_for_version

            path, version, fov, (cx, cz), rng, y_min, y_max = self.args
            self.progress.emit(f"Loading Minecraft {version} textures")
            jar = find_client_jar(version)
            assets = Assets(jar)
            real = os.path.basename(jar).removesuffix(".jar") if version == "latest" else version
            img = np.asarray(Image.open(path).convert("RGB"))
            region = None if not rng else {"x_min": cx - rng, "x_max": cx + rng, "y_min": y_min, "y_max": y_max,
                                           "z_min": cz - rng, "z_max": cz + rng}
            self.done.emit(find(img, assets, algo_for_version(real), region, fov=fov, progress=self.progress.emit,
                                y_range=(y_min, y_max), debug_dir=self.debug_dir))
        except Exception as e:
            traceback.print_exc()  # the full story for bug reports, in the terminal
            self.failed.emit(plain_error(e, self.args[1]))
        finally:
            parallel.finish()


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ScreenshotFinder")
        self.setWindowIcon(QIcon.fromTheme("find-location", QIcon.fromTheme("edit-find")))
        self.setAcceptDrops(True)
        self.path = None
        self.thread = None
        self.debug_dir = None

        self.preview = QLabel("Drop a Minecraft screenshot here\n(a screenshot of a Discord screenshare works too)")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(480, 270)
        self.preview.setStyleSheet("QLabel { border: 2px dashed palette(mid); }")
        pick = QPushButton("Choose screenshot…")
        pick.clicked.connect(self.choose)

        self.version = QComboBox()
        self.version.setEditable(True)
        self.version.addItems(VERSIONS)
        self.fov = QDoubleSpinBox()
        self.fov.setRange(0, 110)
        self.fov.setSpecialValueText("find it")
        self.fov.setValue(0)
        self.fov.setToolTip("Leave on \"find it\" unless you know it: Minecraft's FOV slider, ignoring sprint/fly zoom")
        self.center = QLineEdit("0, 0")
        self.range = QSpinBox()
        self.range.setRange(0, 30_000_000)
        self.range.setValue(0)
        self.range.setSpecialValueText("automatic")
        self.range.setSuffix(" blocks")
        self.range.setToolTip("Automatic: the whole world when 5 or more plants (flowers, bamboo, ...) are seen, "
                              "else 2000 blocks around the centre")
        self.y_min = QSpinBox()
        self.y_min.setRange(-64, 320)
        self.y_min.setValue(-64)
        self.y_max = QSpinBox()
        self.y_max.setRange(-64, 320)
        self.y_max.setValue(320)
        ys = QHBoxLayout()
        ys.addWidget(self.y_min)
        ys.addWidget(QLabel("to"))
        ys.addWidget(self.y_max)

        form = QFormLayout()
        form.addRow("Minecraft version", self.version)
        form.addRow("Field of view", self.fov)
        form.addRow("Search around x, z", self.center)
        form.addRow("Search distance", self.range)
        form.addRow("Height", ys)
        self.verify = QCheckBox("Save a verify view (3D rebuild next to the screenshot)")
        self.verify.setChecked(True)
        form.addRow(self.verify)

        self.find_btn = QPushButton("Find")
        self.find_btn.setEnabled(False)
        self.find_btn.clicked.connect(self.start)
        self.results = QListWidget()
        self.results.itemDoubleClicked.connect(lambda it: QGuiApplication.clipboard().setText(it.text().split("   ")[0]))
        self.results.currentRowChanged.connect(self.show_map)
        self.found = None
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)

        side = QVBoxLayout()
        side.addLayout(form)
        side.addWidget(self.find_btn)
        side.addWidget(QLabel("Places that fit (click one to see the blocks read from above; "
                              "double-click copies the /tp command):"))
        side.addWidget(self.results, 1)
        side.addWidget(self.log, 1)
        left = QVBoxLayout()
        left.addWidget(self.preview, 1)
        left.addWidget(pick)
        root = QHBoxLayout()
        root.addLayout(left, 3)
        root.addLayout(side, 2)
        w = QWidget()
        w.setLayout(root)
        self.setCentralWidget(w)
        self.resize(1100, 600)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        urls = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if urls:
            self.load(urls[0])

    def choose(self):
        start = os.path.expanduser("~/.minecraft/screenshots")
        if sys.platform == "win32":
            start = os.path.expandvars(r"%APPDATA%\.minecraft\screenshots")
        elif sys.platform == "darwin":
            start = os.path.expanduser("~/Library/Application Support/minecraft/screenshots")
        path, _ = QFileDialog.getOpenFileName(self, "Screenshot", start if os.path.isdir(start) else "",
                                              "Images (*.png *.jpg *.jpeg *.webp)")
        if path:
            self.load(path)

    def load(self, path):
        if self.thread is not None and self.thread.isRunning():
            self.log.appendPlainText("Still looking at the last screenshot. Wait until it's done.")
            return
        pm = QPixmap(path)
        if pm.isNull():
            self.log.appendPlainText(f"Can't open {os.path.basename(path)}: drop a Minecraft "
                                     "screenshot (.png or .jpg).")
            return
        self.path = path
        self.preview.setPixmap(pm.scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation))
        self.find_btn.setEnabled(True)

    def start(self):
        place = parse_center(self.center.text())
        if place is None:
            self.log.appendPlainText("Type where to search around as x, z (like 100, -250), "
                                     "or paste the X Y Z from F3.")
            return
        cx, cz = place
        self.results.clear()
        self.find_btn.setEnabled(False)
        fov = self.fov.value() or None
        self.debug_dir = None
        if self.verify.isChecked():
            import time
            name = os.path.splitext(os.path.basename(self.path))[0]
            self.debug_dir = os.path.join(os.path.expanduser("~/Pictures/ScreenshotFinder-verify"),
                                          f"{name}-{time.strftime('%Y%m%d-%H%M%S')}")
        self.worker = Worker(self.path, self.version.currentText().strip() or "latest", fov, (cx, cz),
                             self.range.value(), self.y_min.value(), self.y_max.value(), self.debug_dir)
        self.thread = QThread()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.log.appendPlainText)
        self.worker.done.connect(self.finished)
        self.worker.failed.connect(self.failed)
        self.thread.start()

    def _stop(self):
        self.thread.quit()
        self.thread.wait()
        self.find_btn.setEnabled(True)
        if self.debug_dir and os.path.isdir(self.debug_dir):
            self.log.appendPlainText(f"Verify view saved in {self.debug_dir}")
            open_outside(self.debug_dir)

    def finished(self, res):
        self._stop()
        for n in res.notes:
            self.log.appendPlainText(n)
        if not res.candidates:
            self.log.appendPlainText("No place found. Try a larger search distance, the right version, "
                                     "or a screenshot with more flat ground close to the camera.")
        self.found = res
        for c in res.candidates:
            x, y, z = c.eye
            if c.tag == "screen":
                self.results.addItem(f"/tp @s {x:.2f} {y - 1.62:.2f} {z:.2f}   (read from the screen, not checked)")
                continue
            self.results.addItem(f"/tp @s {x:.2f} {y - 1.62:.2f} {z:.2f} {c.yaw:.1f} {c.pitch:.1f}"
                                 f"   ({c.clues} blocks, {c.plants} plants"
                                 + (f", {c.misses} not fitting" if c.misses else "") + ")")

        if res.candidates:
            self.results.setCurrentRow(0)
        elif res.maps:
            self._show_image(next(iter(res.maps.values())))
            self.log.appendPlainText("The picture shows the blocks read from above (north up).")

    def show_map(self, row):
        """Shows the blocks read for that place from above: each in the texture
        rotation recognised, where it sits relative to the camera."""
        if self.found is None or not (0 <= row < len(self.found.candidates)):
            return
        im = self.found.maps.get(self.found.candidates[row].tag)
        if im is not None:
            self._show_image(im)

    def _show_image(self, im):
        import io

        buf = io.BytesIO()
        im.save(buf, "PNG")
        pm = QPixmap()
        pm.loadFromData(buf.getvalue())
        self.preview.setPixmap(pm.scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation))

    def failed(self, msg):
        self._stop()
        self.log.appendPlainText(msg)

    def closeEvent(self, e):
        # closing mid-search: quit at once instead of crashing on a running thread
        if self.thread is not None and self.thread.isRunning():
            self.hide()
            os._exit(0)
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("ScreenshotFinder")
    app.setApplicationVersion(__version__)
    app.setDesktopFileName("io.github.mcoperatingsystem.ScreenshotFinder")
    win = Window()
    if len(sys.argv) > 1:
        win.load(sys.argv[1])
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
