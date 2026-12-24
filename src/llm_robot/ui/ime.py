"""Input-method detection for the Qt UI (WSLg/Windows compatibility helper)."""

from __future__ import annotations

import os

IME_HINT_TEXT = (
    "未检测到中文输入法（在 WSLg 中，Windows 输入法无法直接输入到 Linux 窗口）："
    "可在 Windows 里打字后 Ctrl+V 或点「粘贴」，或执行 "
    "sudo apt install fcitx5 fcitx5-chinese-addons fcitx5-frontend-qt6 后重启程序。"
)


def ime_module_available() -> str:
    """Return the Qt input-method module a Linux IME can provide, else "".

    WSLg does not forward the Windows IME, so Chinese input inside a WSL GUI
    window needs a Linux-side IME (fcitx / fcitx5 / ibus) plus the matching Qt
    platform input context. Without one the UI falls back to clipboard paste.
    """
    import shutil

    for binary, module in (
        ("fcitx5", "fcitx"),
        ("fcitx5-remote", "fcitx"),
        ("fcitx", "fcitx"),
        ("ibus-daemon", "ibus"),
        ("ibus", "ibus"),
    ):
        if shutil.which(binary):
            return module
    return ""


def configure_ime_environment() -> str:
    """Enable Qt's IME bridge when a Linux input method is installed.

    Must run before the QApplication is created. Returns the module name in
    use (or "" when no IME is available, i.e. text has to be pasted).
    """
    existing = os.environ.get("QT_IM_MODULE", "").strip()
    if existing:
        return existing
    module = ime_module_available()
    if module:
        os.environ["QT_IM_MODULE"] = module
        os.environ.setdefault("GTK_IM_MODULE", module)
        os.environ.setdefault("XMODIFIERS", f"@im={module}")
    return module
