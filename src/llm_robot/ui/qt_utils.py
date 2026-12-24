"""Small Qt helpers: fonts, camera frames and presentation constants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

CJK_FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/mnt/c/Windows/Fonts/simsun.ttc",
    "/mnt/c/Windows/Fonts/Deng.ttf",
]

CJK_FAMILY_CANDIDATES = [
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "DengXian",
]

CAMERA_VIEWS = (
    ("front", "前视 front"),
    ("overhead", "俯视 overhead"),
    ("wrist", "腕部 wrist"),
)


def configure_font(app: QtWidgets.QApplication) -> None:
    """Register a CJK-capable font (WSL has no CJK fonts by default) and set it as the UI default."""
    families: list[str] = []
    for path in CJK_FONT_CANDIDATES:
        if not Path(path).exists():
            continue
        font_id = QtGui.QFontDatabase.addApplicationFont(path)
        if font_id >= 0:
            for family in QtGui.QFontDatabase.applicationFontFamilies(font_id):
                families.append(family)
    available = set(QtGui.QFontDatabase.families())
    chosen = next((family for family in families if family in available), None)
    if chosen is None:
        chosen = next((family for family in CJK_FAMILY_CANDIDATES if family in available), None)
    if chosen is not None:
        font = QtGui.QFont(chosen)
        font.setPointSize(10)
        app.setFont(font)


def frame_to_pixmap(frame: np.ndarray, max_width: int, max_height: int) -> QtGui.QPixmap:
    """Convert an RGB uint8 NumPy frame to a scaled pixmap (GUI thread only)."""
    frame = np.ascontiguousarray(frame)
    height, width, _ = frame.shape
    image = QtGui.QImage(frame.data, width, height, 3 * width, QtGui.QImage.Format_RGB888)
    pixmap = QtGui.QPixmap.fromImage(image.copy())
    return pixmap.scaled(
        max_width,
        max_height,
        QtCore.Qt.KeepAspectRatio,
        QtCore.Qt.SmoothTransformation,
    )


# Historic private spelling used by old scripts/tests.
_frame_to_pixmap = frame_to_pixmap
_configure_font = configure_font

__all__ = [
    "CJK_FONT_CANDIDATES",
    "CJK_FAMILY_CANDIDATES",
    "CAMERA_VIEWS",
    "configure_font",
    "_configure_font",
    "frame_to_pixmap",
    "_frame_to_pixmap",
]
