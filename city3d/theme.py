"""Palette, fonts and text helpers for the 3D command centre.

Fonts are rendered at the size they are drawn on screen.  A font atlas that is
much finer than the on-screen text breaks thin glyph strokes into stripes, so
each label asks for the pixels-per-unit that matches its own scale.
"""

from __future__ import annotations

from pathlib import Path

from panda3d.core import (
    CardMaker,
    DynamicTextFont,
    Filename,
    NodePath,
    TextNode,
    TextFont,
    TransparencyAttrib,
    Vec4,
)

# --------------------------------------------------------------------------- #
# Colours (linear RGB, alpha separate)
# --------------------------------------------------------------------------- #
PANEL = (0.045, 0.062, 0.085)
PANEL_ALT = (0.065, 0.086, 0.115)
PANEL_EDGE = (0.14, 0.24, 0.33)
ACCENT = (0.26, 0.72, 0.95)
CYAN = (0.36, 0.86, 0.98)
GREEN = (0.34, 0.82, 0.62)
AMBER = (0.96, 0.68, 0.32)
VIOLET = (0.65, 0.45, 0.95)
TEXT = (0.90, 0.95, 1.0)
TEXT_DIM = (0.70, 0.79, 0.88)
TEXT_MUTED = (0.60, 0.69, 0.78)
WHITE = (1.0, 1.0, 1.0)

FONT_DIR = Path("C:/Windows/Fonts")

# Screen pixels covered by one aspect2d unit.  Updated by ``set_pixel_scale``.
_PIXELS_PER_UNIT = 450.0


def set_pixel_scale(pixels_per_unit: float) -> None:
    """Tell the labels how many screen pixels one aspect2d unit is worth."""
    global _PIXELS_PER_UNIT
    _PIXELS_PER_UNIT = max(1.0, float(pixels_per_unit))


def _pixels_for(scale: float) -> int:
    """Font atlas resolution that matches text drawn at ``scale`` units."""
    pixels = scale * _PIXELS_PER_UNIT * 1.3
    return max(12, min(96, int(round(pixels / 4.0)) * 4))


def _load_font(candidates: list[str], ppu: int) -> TextFont | None:
    for name in candidates:
        path = FONT_DIR / name
        if not path.exists():
            continue
        try:
            font = DynamicTextFont(Filename.fromOsSpecific(str(path)))
        except Exception:
            continue
        if font is None or not font.isValid():
            continue
        font.setPixelsPerUnit(ppu)
        font.setPolyMargin(0.02)
        return font
    return None


_FONTS: dict[tuple[bool, int], TextFont | None] = {}
_REGULAR = ["segoeui.ttf", "arial.ttf", "tahoma.ttf"]
_BOLD = ["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"]


def font(bold: bool = False, scale: float = 0.02) -> TextFont | None:
    key = (bold, _pixels_for(scale))
    if key not in _FONTS:
        _FONTS[key] = _load_font(_BOLD if bold else _REGULAR, key[1])
    return _FONTS[key]


def card(parent: NodePath, x0: float, x1: float, z0: float, z1: float,
         color: tuple[float, float, float, float]) -> NodePath:
    """Flat coloured rectangle in aspect2d coordinates."""
    cm = CardMaker("panel")
    cm.setFrame(x0, x1, z0, z1)
    node = parent.attachNewNode(cm.generate())
    node.setColor(*color)
    node.setTransparency(TransparencyAttrib.MAlpha)
    node.setDepthTest(False)
    node.setDepthWrite(False)
    node.setBin("fixed", 10)
    return node


class Label:
    """Text node wrapper with the position treated as the text baseline.

    ``fit_width`` keeps the text inside its column: the font shrinks first and
    only then does the text lose characters to an ellipsis.
    """

    def __init__(self, parent: NodePath, x: float, z: float, text: str,
                 scale: float, color=TEXT, align: str = "left",
                 bold: bool = False, fit_width: float | None = None) -> None:
        self.base_scale = float(scale)
        self.scale = self.base_scale
        self.max_width = fit_width
        self.min_scale = min(self.base_scale, 0.015)
        tn = TextNode("label")
        tn.setText(text)
        tn.setTextColor(Vec4(color[0], color[1], color[2], 1.0))
        tn.setAlign(getattr(TextNode, "A_" + align))
        f = font(bold, self.base_scale)
        if f is not None:
            tn.setFont(f)
        self.node = parent.attachNewNode(tn)
        self.node.setPos(x, 0, z)
        self.node.setScale(self.scale)
        self.node.setTransparency(TransparencyAttrib.MAlpha)
        self.node.setDepthTest(False)
        self.node.setDepthWrite(False)
        self.node.setBin("fixed", 20)
        self.text_node = tn
        self._text = text
        self._fit_key: tuple[str, float | None] | None = None
        if fit_width is not None:
            self._fit_key = (text, fit_width)
            self._apply_fit()

    # ------------------------------------------------------------------ #
    def width(self) -> float:
        """Rendered width in aspect2d units."""
        return self.text_node.getWidth() * self.scale

    def _set_scale(self, scale: float) -> None:
        self.scale = max(0.004, scale)
        self.node.setScale(self.scale)

    def fit(self, max_width: float) -> None:
        """Shrink, then shorten the text, until it fits ``max_width``."""
        self.max_width = max_width
        self._fit_key = (self._text, max_width)
        self._set_scale(self.base_scale)
        self._apply_fit()

    def set_fit(self, text: str, max_width: float) -> None:
        if (text, max_width) == self._fit_key:
            return
        self._fit_key = (text, max_width)
        self.max_width = max_width
        self.text_node.setText(text)
        self._text = text
        self._set_scale(self.base_scale)
        self._apply_fit()

    def _apply_fit(self) -> None:
        if self.max_width is None:
            return
        current = self.width()
        if current <= self.max_width or current <= 0.0:
            return
        self._set_scale(self.base_scale * self.max_width / current)
        if self.width() <= self.max_width:
            return
        text = self._text.rstrip()
        while len(text) > 4:
            text = text[:-1].rstrip()
            self.text_node.setText(text + "...")
            if self.text_node.getWidth() * self.scale <= self.max_width:
                break
        self._text = self.text_node.getText()

    def set(self, text: str) -> None:
        if text == self._text:
            return
        self.text_node.setText(text)
        self._text = text
        self._fit_key = None
        if self.max_width is not None:
            self._set_scale(self.base_scale)
            self._apply_fit()

    def color(self, rgb) -> None:
        self.text_node.setTextColor(Vec4(rgb[0], rgb[1], rgb[2], 1.0))

    def show(self, visible: bool) -> None:
        if visible:
            self.node.show()
        else:
            self.node.hide()
