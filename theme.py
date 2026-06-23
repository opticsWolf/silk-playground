# theme.py
"""Palette-aware colours for the native Fusion look.

The application runs the stock Fusion style and inherits whatever palette the
operating system hands it — light or dark. Nothing here forces a palette; these
helpers only pick *accent* colours (role headers, branch stripes, the syntax
theme) that stay legible against the active background, and they recompute on
demand so a runtime switch between light and dark is honoured.

Usage pattern: call these at paint / render time rather than caching the
results, so every repaint reflects the current system scheme. ``on_scheme_change``
wires a callback to the OS light/dark toggle for the parts that bake colours
into a document and therefore must be rebuilt (e.g. the transcript).
"""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


def _app():
    return QApplication.instance()


# ── Scheme detection ────────────────────────────────────────────────────────

def is_dark() -> bool:
    """True when the active palette reads as dark."""
    app = _app()
    if app is not None:
        # Prefer the explicit OS hint when the Qt build exposes it (6.5+).
        try:
            scheme = app.styleHints().colorScheme()
            if scheme == Qt.ColorScheme.Dark:
                return True
            if scheme == Qt.ColorScheme.Light:
                return False
        except Exception:
            pass
        c = app.palette().color(QPalette.Active, QPalette.Window)
    else:
        c = QColor(240, 240, 240)
    # Rec. 601 luma; < 128 ⇒ dark background.
    return (0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()) < 128


def palette_color(role, group=QPalette.Active) -> QColor:
    """A colour straight from the active palette (native, scheme-correct)."""
    app = _app()
    pal = app.palette() if app is not None else QPalette()
    return QColor(pal.color(group, role))


def on_scheme_change(callback):
    """Connect *callback* to the OS light/dark toggle. Returns True if wired.

    Use this for things that bake colours into a document and can't simply
    repaint (e.g. a QTextEdit transcript). Widgets that paint live — custom
    delegates, status text — repaint automatically on the palette change and
    don't need this.
    """
    app = _app()
    if app is None:
        return False
    try:
        app.styleHints().colorSchemeChanged.connect(lambda _scheme: callback())
        return True
    except Exception:
        return False


# ── Derived neutrals ─────────────────────────────────────────────────────────

def muted_text() -> QColor:
    """Dimmed foreground for timestamps / stats, blended from the palette."""
    fg = palette_color(QPalette.WindowText)
    bg = palette_color(QPalette.Window)
    f = 0.45
    return QColor(
        round(fg.red() * (1 - f) + bg.red() * f),
        round(fg.green() * (1 - f) + bg.green() * f),
        round(fg.blue() * (1 - f) + bg.blue() * f),
    )


def text() -> QColor:
    """Primary foreground from the palette."""
    return palette_color(QPalette.WindowText)


# ── Semantic role accents (tuned per scheme so they stay legible) ───────────
_ROLE_LIGHT = {
    "user": "#1f6aa5",
    "assistant": "#2e8b4f",
    "system": "#8a6d1f",
    "error": "#c0392b",
}
_ROLE_DARK = {
    "user": "#5aa9e6",
    "assistant": "#5fcf86",
    "system": "#d8b25c",
    "error": "#e6736a",
}


def role_color(role: str) -> QColor:
    table = _ROLE_DARK if is_dark() else _ROLE_LIGHT
    return QColor(table.get(role, table["assistant"]))


# ── Branch colours ───────────────────────────────────────────────────────────
# Branch 0 is the calm neutral "spine"; each fork takes a vivid hue so
# alternatives pop. Hues are toned per scheme to read on both backgrounds.
_SPINE_LIGHT = "#6b7480"
_SPINE_DARK = "#8a93a0"
_FORK_LIGHT = ("#d2691e", "#8e44ad", "#138d75", "#c2387a",
               "#b7950b", "#117a65", "#c0392b", "#2471a3")
_FORK_DARK = ("#e8924a", "#b07cd6", "#3fc4a8", "#e86fa8",
              "#e6c84e", "#4fd6b8", "#e8736a", "#5aa9e6")


def branch_color(index: int) -> QColor:
    if not index:
        return QColor(_SPINE_DARK if is_dark() else _SPINE_LIGHT)
    table = _FORK_DARK if is_dark() else _FORK_LIGHT
    return QColor(table[(index - 1) % len(table)])


def conversation_accent() -> QColor:
    """Neutral left bar for conversation (folder) rows."""
    return QColor(_SPINE_DARK if is_dark() else _SPINE_LIGHT)


def row_tint(index: int) -> QColor:
    """A very faint full-row wash for a branch, alpha-blended over the base."""
    c = branch_color(index)
    c.setAlpha(40 if is_dark() else 26)
    return c


def conversation_tint() -> QColor:
    """Faint neutral wash behind conversation rows."""
    c = palette_color(QPalette.WindowText)
    c.setAlpha(22 if is_dark() else 16)
    return c


def fork_badge() -> QColor:
    """Accent for the '⑂ N branches' badge."""
    return QColor("#e8924a" if is_dark() else "#d2691e")


# ── Syntax highlighting ──────────────────────────────────────────────────────

def code_style_name() -> str:
    """Pygments/carthamin style name matched to the active scheme."""
    return "monokai" if is_dark() else "default"


def code_background() -> QColor:
    """Code-block backdrop, offset from the text background for contrast."""
    if is_dark():
        return QColor(39, 40, 34)      # monokai canvas (#272822)
    return QColor(245, 246, 248)       # soft light panel


def fence_color() -> QColor:
    """Colour for the ``` fence lines."""
    return muted_text()
