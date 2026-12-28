from __future__ import annotations

import struct
import weakref
from pathlib import Path
from typing import Optional

from PySide6.QtCore import (
    Property,
    QBuffer,
    QEasingCurve,
    QEvent,
    QIODevice,
    QObject,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QListView,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QAbstractScrollArea,
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget, QProgressBar,
)

_OVERLAY_REGISTRY: weakref.WeakSet[AppleScrollOverlay] = weakref.WeakSet()


# ---------------------------------------------------------------------------
# App Icon & Crisp Apple-Style Chevron Asset Generator
# ---------------------------------------------------------------------------
def build_ico_bytes(entries: list[tuple[int, bytes]]) -> bytes:
    header = struct.pack("<HHH", 0, 1, len(entries))
    offset = 6 + 16 * len(entries)
    dirs = []
    payload = bytearray()
    for sz, png in entries:
        b = 0 if sz >= 256 else sz
        dirs.append(struct.pack("<BBBBHHII", b, b, 0, 0, 1, 32, len(png), offset))
        payload.extend(png)
        offset += len(png)
    return header + b"".join(dirs) + bytes(payload)


def render_icon_pixmap(size: int) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    s = float(size)
    margin = s * 0.04
    rect = QRectF(margin, margin, s - margin * 2, s - margin * 2)
    radius = s * 0.225

    grad = QLinearGradient(0, 0, s, s)
    grad.setColorAt(0.0, QColor("#0A84FF"))
    grad.setColorAt(0.55, QColor("#4A6CF7"))
    grad.setColorAt(1.0, QColor("#8E5AF7"))

    clip = QPainterPath()
    clip.addRoundedRect(rect, radius, radius)
    p.fillPath(clip, grad)

    gloss = QLinearGradient(0, margin, 0, s * 0.55)
    gloss.setColorAt(0.0, QColor(255, 255, 255, 65))
    gloss.setColorAt(1.0, QColor(255, 255, 255, 0))
    p.fillPath(clip, gloss)

    p.setPen(QPen(QColor(255, 255, 255, 60), max(1.0, s * 0.012)))
    p.drawPath(clip)

    ghost = QRectF(s * 0.22, s * 0.27, s * 0.44, s * 0.34)
    p.setPen(QPen(QColor(255, 255, 255, 130), max(1.2, s * 0.025)))
    p.setBrush(QColor(255, 255, 255, 38))
    p.drawRoundedRect(ghost, s * 0.06, s * 0.06)

    front = QRectF(s * 0.33, s * 0.39, s * 0.46, s * 0.35)
    p.setPen(QPen(QColor(255, 255, 255, 240), max(1.5, s * 0.03)))
    p.setBrush(QColor(255, 255, 255, 225))
    p.drawRoundedRect(front, s * 0.07, s * 0.07)

    tri = QPainterPath()
    cx, cy = front.center().x(), front.center().y()
    tw, th = s * 0.085, s * 0.095
    tri.moveTo(cx - tw * 0.45, cy - th * 0.72)
    tri.lineTo(cx + tw * 0.85, cy)
    tri.lineTo(cx - tw * 0.45, cy + th * 0.72)
    tri.closeSubpath()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#2F6BFF"))
    p.drawPath(tri)

    sx, sy, sr = s * 0.74, s * 0.24, s * 0.085
    sp = QPainterPath()
    sp.moveTo(sx, sy - sr)
    sp.quadTo(sx, sy, sx + sr, sy)
    sp.quadTo(sx, sy, sx, sy + sr)
    sp.quadTo(sx, sy, sx - sr, sy)
    sp.quadTo(sx, sy, sx, sy - sr)
    p.setBrush(QColor(255, 255, 255, 245))
    p.drawPath(sp)
    p.end()
    return pm


def _render_chevron_png(path: Path, direction: str, color_hex: str) -> None:
    pm = QPixmap(20, 20)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color_hex), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    if direction == "up":
        p.drawLine(QPointF(5.5, 12.5), QPointF(10.0, 7.5))
        p.drawLine(QPointF(10.0, 7.5), QPointF(14.5, 12.5))
    else:
        p.drawLine(QPointF(5.5, 7.5), QPointF(10.0, 12.5))
        p.drawLine(QPointF(10.0, 12.5), QPointF(14.5, 7.5))
    p.end()
    pm.save(str(path), "PNG")


def ensure_ui_assets(assets_dir: Path) -> QIcon:
    assets_dir.mkdir(parents=True, exist_ok=True)
    png_path = assets_dir / "celscale_icon.png"
    ico_path = assets_dir / "celscale_icon.ico"
    icon = QIcon()
    ico_entries: list[tuple[int, bytes]] = []
    for sz in (16, 24, 32, 48, 64, 128, 256):
        pm = render_icon_pixmap(sz)
        icon.addPixmap(pm)
        if sz == 256:
            pm.save(str(png_path), "PNG")
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        pm.save(buf, "PNG")
        ico_entries.append((sz, bytes(buf.data())))
        buf.close()
    try:
        ico_path.write_bytes(build_ico_bytes(ico_entries))
    except OSError:
        pass

    for name, direction, col in (
        ("chevron_down_light.png", "down", "#6E6E73"),
        ("chevron_up_light.png", "up", "#6E6E73"),
        ("chevron_down_dark.png", "down", "#A1A1A6"),
        ("chevron_up_dark.png", "up", "#A1A1A6"),
    ):
        try:
            _render_chevron_png(assets_dir / name, direction, col)
        except OSError:
            pass
    return icon


# ---------------------------------------------------------------------------
# Universal macOS / iOS Floating Overlay Scrollbar (Vertical + Horizontal)
# ---------------------------------------------------------------------------

class RoundedProgressBar(QProgressBar):
    """Progress bar with fully rounded chunk (QSS chunk radius clips square)."""
    def paintEvent(self, event):
        from PySide6.QtGui import QPainter, QColor, QLinearGradient, QPainterPath
        from PySide6.QtCore import QRectF, Qt
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = r.height() / 2
        dark = self.palette().window().color().lightness() < 128
        painter.setPen(QColor(255,255,255,40) if dark else QColor(0,0,0,30))
        painter.setBrush(QColor(255,255,255,28) if dark else QColor(120,120,128,45))
        painter.drawRoundedRect(r, radius, radius)
        frac = 0.0
        if self.maximum() > self.minimum():
            frac = (self.value() - self.minimum()) / (self.maximum() - self.minimum())
        if frac > 0:
            clip = QPainterPath(); clip.addRoundedRect(r, radius, radius)
            painter.setClipPath(clip)
            grad = QLinearGradient(r.left(), 0, r.right(), 0)
            grad.setColorAt(0, QColor("#0A84FF")); grad.setColorAt(1, QColor("#64D2FF"))
            painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(grad)
            w = max(r.height(), r.width() * frac)
            painter.drawRoundedRect(QRectF(r.left(), r.top(), w, r.height()), radius, radius)
            painter.setClipping(False)
        if self.isTextVisible():
            # Dark text reads on both the light track and blue chunk;
            # white halo keeps it legible over the gradient.
            painter.setPen(QColor(255,255,255,220))
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                painter.drawText(self.rect().translated(dx,dy), Qt.AlignmentFlag.AlignCenter, self.text())
            painter.setPen(QColor("#1C1C1E"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text())

class AppleOverlayBar(QWidget):
    def __init__(self, area: QAbstractScrollArea, orientation: Qt.Orientation) -> None:
        super().__init__(area)
        self._area = area
        self._orientation = orientation
        self._is_vert = orientation == Qt.Orientation.Vertical
        self._sb = area.verticalScrollBar() if self._is_vert else area.horizontalScrollBar()
        self._dark = False
        self._opacity = 0.0
        self._thickness = 4.0
        self._hovered = False
        self._dragging = False
        self._drag_offset = 0.0

        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        # Start click-through: the 11px strip stays visible to Qt even at
        # opacity 0 and would otherwise eat clicks meant for the content
        # underneath (table rows, inspector controls, combo items).
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setCursor(Qt.CursorShape.ArrowCursor)

        self._fade_anim = QPropertyAnimation(self, b"bar_opacity", self)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._thick_anim = QPropertyAnimation(self, b"pill_thickness", self)
        self._thick_anim.setDuration(120)
        self._thick_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.setInterval(1000)
        self._hide_timer.timeout.connect(self._fade_out)

        self._sb.valueChanged.connect(self.ping)
        self._sb.rangeChanged.connect(self.sync_visibility)
        self.sync_visibility()

    def _get_opacity(self) -> float:
        return self._opacity

    def _set_opacity(self, val: float) -> None:
        self._opacity = val
        self.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents,
            val <= 0.01 and not self._hovered and not self._dragging,
        )
        self.update()

    bar_opacity = Property(float, _get_opacity, _set_opacity)

    def _get_thickness(self) -> float:
        return self._thickness

    def _set_thickness(self, val: float) -> None:
        self._thickness = val
        self.update()

    pill_thickness = Property(float, _get_thickness, _set_thickness)

    def set_dark(self, dark: bool) -> None:
        self._dark = dark
        self.update()

    def has_scroll(self) -> bool:
        return self._sb.maximum() > self._sb.minimum()

    def sync_visibility(self) -> None:
        can_scroll = self.has_scroll()
        self.setVisible(can_scroll)
        if can_scroll:
            self.raise_()
        self.update()

    def ping(self) -> None:
        if not self.has_scroll():
            self.setVisible(False)
            return
        self.setVisible(True)
        self.raise_()
        self._fade_anim.stop()
        self._fade_anim.setDuration(110)
        self._fade_anim.setStartValue(self._opacity)
        self._fade_anim.setEndValue(1.0)
        self._fade_anim.start()
        if not self._hovered and not self._dragging:
            self._hide_timer.start()

    def _fade_out(self) -> None:
        if self._hovered or self._dragging:
            return
        self._fade_anim.stop()
        self._fade_anim.setDuration(380)
        self._fade_anim.setStartValue(self._opacity)
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _animate_thickness(self, target: float) -> None:
        self._thick_anim.stop()
        self._thick_anim.setStartValue(self._thickness)
        self._thick_anim.setEndValue(target)
        self._thick_anim.start()

    def _thumb_metrics(self) -> tuple[float, float, float]:
        full = float(self.height() if self._is_vert else self.width())
        track_len = max(1.0, full - 8.0)
        span = float(self._sb.maximum() - self._sb.minimum())
        if span <= 0.0:
            return 4.0, track_len, track_len
        page = max(1.0, float(self._sb.pageStep()))
        thumb_len = max(28.0, min(track_len, (page / (span + page)) * track_len))
        frac = float(self._sb.value() - self._sb.minimum()) / span
        pos = 4.0 + frac * (track_len - thumb_len)
        return pos, thumb_len, track_len

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self._hide_timer.stop()
        self.ping()
        self._animate_thickness(7.0)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        if not self._dragging:
            self._animate_thickness(4.0)
            self._hide_timer.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self.has_scroll():
            return
        coord = event.position().y() if self._is_vert else event.position().x()
        pos, tlen, track_len = self._thumb_metrics()
        if pos - 4.0 <= coord <= pos + tlen + 4.0:
            self._dragging = True
            self._drag_offset = coord - pos
        else:
            avail = max(1.0, track_len - tlen)
            frac = max(0.0, min(1.0, (coord - 4.0 - tlen * 0.5) / avail))
            val = int(round(self._sb.minimum() + frac * (self._sb.maximum() - self._sb.minimum())))
            self._sb.setValue(val)
            self._dragging = True
            self._drag_offset = tlen * 0.5
        self._hide_timer.stop()
        self._animate_thickness(7.0)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if not self._dragging or not self.has_scroll():
            return
        coord = event.position().y() if self._is_vert else event.position().x()
        _, tlen, track_len = self._thumb_metrics()
        avail = max(1.0, track_len - tlen)
        frac = max(0.0, min(1.0, (coord - 4.0 - self._drag_offset) / avail))
        val = int(round(self._sb.minimum() + frac * (self._sb.maximum() - self._sb.minimum())))
        self._sb.setValue(val)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            if not self._hovered:
                self._animate_thickness(4.0)
                self._hide_timer.start()
            self.update()

    def paintEvent(self, _event) -> None:
        if self._opacity <= 0.01 or not self.has_scroll():
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pos, tlen, _ = self._thumb_metrics()
        t = self._thickness
        if self._dark:
            base_alpha = 185 if (self._hovered or self._dragging) else 112
            col = QColor(255, 255, 255, int(base_alpha * self._opacity))
        else:
            base_alpha = 155 if (self._hovered or self._dragging) else 86
            col = QColor(0, 0, 0, int(base_alpha * self._opacity))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(col)
        if self._is_vert:
            x = float(self.width()) - t - 2.0
            p.drawRoundedRect(QRectF(x, pos, t, tlen), t * 0.5, t * 0.5)
        else:
            y = float(self.height()) - t - 2.0
            p.drawRoundedRect(QRectF(pos, y, tlen, t), t * 0.5, t * 0.5)
        p.end()


class AppleScrollOverlay(QObject):
    """Attaches Apple floating overlay vertical & horizontal scrollbars to any QAbstractScrollArea."""

    def __init__(
        self,
        area: QAbstractScrollArea,
        enable_v: bool = True,
        enable_h: bool = True,
        dark: bool = False,
    ) -> None:
        super().__init__(area)
        self._area = area
        self._enable_v = enable_v
        self._enable_h = enable_h

        # Keep native scrollbars functionally alive (range/wheel/keyboard) but visually 0px
        zero_qss = (
            "QScrollBar { background: transparent; border: none; margin: 0px; width: 0px; height: 0px; }"
            "QScrollBar::handle, QScrollBar::add-line, QScrollBar::sub-line,"
            "QScrollBar::add-page, QScrollBar::sub-page { background: none; border: none; width: 0px; height: 0px; }"
        )
        if enable_v:
            area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            area.verticalScrollBar().setStyleSheet(zero_qss)
            area.verticalScrollBar().setFixedWidth(0)
        else:
            area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        if enable_h:
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            area.horizontalScrollBar().setStyleSheet(zero_qss)
            area.horizontalScrollBar().setFixedHeight(0)
        else:
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.v_bar = AppleOverlayBar(area, Qt.Orientation.Vertical) if enable_v else None
        self.h_bar = AppleOverlayBar(area, Qt.Orientation.Horizontal) if enable_h else None

        area.installEventFilter(self)
        if area.viewport() is not None:
            area.viewport().installEventFilter(self)

        if self.v_bar:
            area.verticalScrollBar().rangeChanged.connect(self._schedule_reposition)
        if self.h_bar:
            area.horizontalScrollBar().rangeChanged.connect(self._schedule_reposition)

        self.set_dark(dark)
        _OVERLAY_REGISTRY.add(self)
        self._schedule_reposition()

    def set_dark(self, dark: bool) -> None:
        if self.v_bar:
            self.v_bar.set_dark(dark)
        if self.h_bar:
            self.h_bar.set_dark(dark)

    def _schedule_reposition(self) -> None:
        QTimer.singleShot(0, self.reposition)

    def reposition(self) -> None:
        vp = self._area.viewport()
        if vp is None:
            return
        r = vp.geometry()
        if r.width() <= 0 or r.height() <= 0:
            return
        bar_t = 11
        v_active = bool(self.v_bar and self.v_bar.has_scroll())
        h_active = bool(self.h_bar and self.h_bar.has_scroll())
        corner_gap = bar_t if (v_active and h_active) else 2

        if self.v_bar:
            self.v_bar.setGeometry(
                max(0, r.x() + r.width() - bar_t),
                r.y() + 2,
                bar_t,
                max(0, r.height() - 2 - corner_gap),
            )
            self.v_bar.sync_visibility()
        if self.h_bar:
            self.h_bar.setGeometry(
                r.x() + 2,
                max(0, r.y() + r.height() - bar_t),
                max(0, r.width() - 2 - corner_gap),
                bar_t,
            )
            self.h_bar.sync_visibility()

    def ping_all(self) -> None:
        if self.v_bar and self.v_bar.has_scroll():
            self.v_bar.ping()
        if self.h_bar and self.h_bar.has_scroll():
            self.h_bar.ping()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        et = event.type()
        if et in (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Move, QEvent.Type.LayoutRequest):
            self.reposition()
        elif et == QEvent.Type.Enter and obj is self._area:
            self.ping_all()
        elif et == QEvent.Type.Wheel:
            delta = event.angleDelta()  # type: ignore[attr-defined]
            shift_held = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)  # type: ignore[attr-defined]
            if self.h_bar and self.h_bar.has_scroll() and (delta.x() != 0 or shift_held):
                self.h_bar.ping()
            elif self.v_bar and self.v_bar.has_scroll() and delta.y() != 0:
                self.v_bar.ping()
            elif self.h_bar and self.h_bar.has_scroll() and not (self.v_bar and self.v_bar.has_scroll()):
                self.h_bar.ping()
        return False


def attach_apple_scrollbars(
    area: QAbstractScrollArea,
    enable_v: bool = True,
    enable_h: bool = True,
    dark: bool = False,
) -> AppleScrollOverlay:
    existing = getattr(area, "_apple_scroll_overlay", None)
    if isinstance(existing, AppleScrollOverlay):
        existing.set_dark(dark)
        return existing
    overlay = AppleScrollOverlay(area, enable_v=enable_v, enable_h=enable_h, dark=dark)
    setattr(area, "_apple_scroll_overlay", overlay)
    return overlay


def set_all_apple_scrollbars_dark(dark: bool) -> None:
    for overlay in list(_OVERLAY_REGISTRY):
        try:
            overlay.set_dark(dark)
        except RuntimeError:
            pass


class AppleOverlayScrollArea(QScrollArea):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.overlay = attach_apple_scrollbars(self, enable_v=True, enable_h=False)

    def set_dark(self, dark: bool) -> None:
        self.overlay.set_dark(dark)


# ---------------------------------------------------------------------------
# Responsive Label & Compact Combo Helpers (with Apple Popup Scrollbar)
# ---------------------------------------------------------------------------
def make_wrap_label(text: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setMinimumWidth(0)
    lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return lbl


class _GlassItemDelegate(QStyledItemDelegate):
    """Rounded-pill selection inside dropdown popups (Liquid Glass menu)."""

    def paint(self, painter, option, index) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(opt.rect).adjusted(4, 2, -4, -2)
        selected = bool(opt.state & opt.state.State_Selected)
        hovered = bool(opt.state & opt.state.State_MouseOver)
        if selected or hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(10, 132, 255, 235) if selected else QColor(120, 120, 128, 46))
            painter.drawRoundedRect(rect, 8, 8)
        painter.setPen(QColor("#FFFFFF") if selected else opt.palette.text().color())
        painter.setFont(opt.font)
        painter.drawText(rect.adjusted(10, 0, -6, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, opt.text)
        painter.restore()

    def sizeHint(self, option, index):
        hint = super().sizeHint(option, index)
        hint.setHeight(max(hint.height(), 30))
        return hint


class GlassComboBox(QComboBox):
    """Combo whose popup is a translucent, rounded glass sheet."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        view = QListView(self)
        view.setItemDelegate(_GlassItemDelegate(view))
        view.setUniformItemSizes(True)
        view.setMouseTracking(True)
        view.setFrameShape(QFrame.Shape.NoFrame)
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setView(view)
        self.setMaxVisibleItems(12)

    def showPopup(self) -> None:
        # Set translucency before the popup is shown when the container
        # already exists; changing window flags on a visible window hides
        # it (Qt semantics), which made the first popup flicker/close.
        pre = self.view().window()
        if pre is not self.view() and not pre.isVisible():
            pre.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            pre.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        super().showPopup()
        popup = self.view().window()
        if not (popup.windowFlags() & Qt.WindowType.FramelessWindowHint):
            popup.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            popup.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
            popup.show()  # flag change hid it; bring it back
            popup.raise_()
        # Round the sheet corners with a mask so translucency reads as glass.
        path = QPainterPath()
        path.addRoundedRect(QRectF(popup.rect()), 14, 14)
        from PySide6.QtGui import QRegion
        popup.setMask(QRegion(path.toFillPolygon().toPolygon()))


def make_compact_combo(popup_min_w: int = 220) -> QComboBox:
    cb = GlassComboBox()
    cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    cb.setMinimumContentsLength(6)
    cb.setMinimumWidth(0)
    cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    cb.view().setMinimumWidth(popup_min_w)
    attach_apple_scrollbars(cb.view(), enable_v=True, enable_h=False)
    return cb


# ---------------------------------------------------------------------------
# iOS Toggle Switch, Cards, DropZone & Before/After Preview Dialog
# ---------------------------------------------------------------------------
class ToggleSwitch(QAbstractButton):
    def __init__(self, checked: bool = False, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(44, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._offset = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"thumb_offset", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._on_toggled)

    def _get_offset(self) -> float:
        return self._offset

    def _set_offset(self, val: float) -> None:
        self._offset = val
        self.update()

    thumb_offset = Property(float, _get_offset, _set_offset)

    def _on_toggled(self, state: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._offset)
        self._anim.setEndValue(1.0 if state else 0.0)
        self._anim.start()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        track = QColor("#34C759") if self.isChecked() else QColor(120, 120, 128, 90)
        if not self.isEnabled():
            track.setAlpha(12)
        p.setPen(Qt.PenStyle.NoPen)
        grad = QLinearGradient(0, 0, 0, self.height())
        grad.setColorAt(0.0, track.lighter(118))
        grad.setColorAt(1.0, track)
        p.setBrush(grad)
        p.drawRoundedRect(QRectF(0, 0, self.width(), self.height()), 12, 12)
        x = 3.0 + self._offset * (self.width() - 24.0)
        thumb = QLinearGradient(0, 3, 0, 21)
        thumb.setColorAt(0.0, QColor(90,90,100,50) if not self.isEnabled() else QColor("#FFFFFF"))
        thumb.setColorAt(1.0, QColor("#E8E8ED"))
        p.setBrush(thumb)
        p.drawEllipse(QRectF(x, 3.0, 18.0, 18.0))
        p.end()


class CardFrame(QFrame):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")


class DropZone(CardFrame):
    paths_dropped = Signal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setObjectName("DropZone")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.setProperty("dragActive", True)
            self.style().unpolish(self)
            self.style().polish(self)

    def dragLeaveEvent(self, _event) -> None:
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setProperty("dragActive", False)
        self.style().unpolish(self)
        self.style().polish(self)
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.paths_dropped.emit(paths)


class PreviewDialog(QDialog):
    def __init__(
        self,
        orig_pm: QPixmap,
        filt_pm: QPixmap,
        title: str,
        orig_label: str,
        filt_label: str,
        dark: bool,
        assets_dir: Path,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        screen = QApplication.primaryScreen()
        if screen is not None:
            ag = screen.availableGeometry()
            self.resize(min(960, int(ag.width() * 0.85)), min(600, int(ag.height() * 0.82)))
        else:
            self.resize(900, 560)
        self.setStyleSheet(build_qss(dark, assets_dir))
        self.orig_pm, self.filt_pm = orig_pm, filt_pm

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        top = QHBoxLayout()
        self.btn_orig = QPushButton(orig_label)
        self.btn_filt = QPushButton(filt_label)
        self.btn_side = QPushButton("Side-by-Side")
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        for b in (self.btn_orig, self.btn_filt, self.btn_side):
            b.setCheckable(True)
            grp.addButton(b)
            top.addWidget(b)
        self.btn_side.setChecked(True)
        top.addStretch(1)
        lay.addLayout(top)

        self.img_row = QHBoxLayout()
        self.lbl_left = QLabel()
        self.lbl_left.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_right = QLabel()
        self.lbl_right.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_row.addWidget(self.lbl_left, 1)
        self.img_row.addWidget(self.lbl_right, 1)
        lay.addLayout(self.img_row, 1)

        for b in (self.btn_orig, self.btn_filt, self.btn_side):
            b.clicked.connect(self._render)
        self._render()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render()

    def _render(self) -> None:
        w = max(200, self.width() - 40)
        h = max(200, self.height() - 156)
        if self.btn_side.isChecked():
            self.lbl_left.setVisible(True)
            self.lbl_right.setVisible(True)
            hw = max(120, w // 2 - 8)
            self.lbl_left.setPixmap(self.orig_pm.scaled(hw, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            self.lbl_right.setPixmap(self.filt_pm.scaled(hw, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        elif self.btn_orig.isChecked():
            self.lbl_left.setVisible(True)
            self.lbl_right.setVisible(False)
            self.lbl_left.setPixmap(self.orig_pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        else:
            self.lbl_left.setVisible(True)
            self.lbl_right.setVisible(False)
            self.lbl_left.setPixmap(self.filt_pm.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))


# ---------------------------------------------------------------------------
# Apple Light / Dark QSS (Zero-Gutter Native Scrollbars + Crisp Chevrons)
# ---------------------------------------------------------------------------
def build_qss(dark: bool, assets_dir: Path) -> str:
    """Apple Liquid Glass design language (v1.3.0).

    Translucent layered surfaces over a soft gradient backdrop, specular
    top highlights, large continuous radii, hairline borders. Qt has no
    backdrop blur, so glass is faked with rgba fills + gradients; the
    dropdown popup additionally gets a translucent rounded mask
    (GlassComboBox)."""
    if dark:
        bg_grad = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #101014, stop:0.55 #0A0A0E, stop:1 #14101C)"
        card = "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 rgba(255,255,255,0.10), stop:0.12 rgba(255,255,255,0.055), stop:1 rgba(255,255,255,0.035))"
        border = "rgba(255,255,255,0.14)"
        fg, sub = "#F5F5F7", "#A1A1A6"
        ctrl = "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 rgba(255,255,255,0.13), stop:1 rgba(255,255,255,0.07))"
        ctrl_hover = "rgba(255,255,255,0.17)"
        accent, accent_hi = "#0A84FF", "#409CFF"
        seg_bg, seg_active = "rgba(118,118,128,0.24)", "rgba(255,255,255,0.22)"
        tip_bg, tip_fg = "rgba(44,44,46,0.92)", "#F5F5F7"
        alt_row = "rgba(255,255,255,0.03)"
        sel_bg = "rgba(10,132,255,0.88)"
        header_bg = "rgba(255,255,255,0.06)"
        popup_bg = "rgba(38,38,42,0.94)"
        sb_pill, sb_hover, sb_press = "rgba(255,255,255,0.28)", "rgba(255,255,255,0.48)", "rgba(255,255,255,0.68)"
        chev_dn = (assets_dir / "chevron_down_dark.png").as_posix()
        chev_up = (assets_dir / "chevron_up_dark.png").as_posix()
    else:
        bg_grad = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #F7F7FC, stop:0.55 #EEF0F7, stop:1 #F3EEF9)"
        card = "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 rgba(255,255,255,0.82), stop:0.12 rgba(255,255,255,0.62), stop:1 rgba(255,255,255,0.48))"
        border = "rgba(60,60,67,0.14)"
        fg, sub = "#1D1D1F", "#6E6E73"
        ctrl = "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 rgba(255,255,255,0.85), stop:1 rgba(255,255,255,0.55))"
        ctrl_hover = "rgba(255,255,255,0.95)"
        accent, accent_hi = "#007AFF", "#0A84FF"
        seg_bg, seg_active = "rgba(118,118,128,0.14)", "rgba(255,255,255,0.92)"
        tip_bg, tip_fg = "rgba(28,28,30,0.92)", "#FFFFFF"
        alt_row = "rgba(60,60,67,0.035)"
        sel_bg = "rgba(0,122,255,0.90)"
        header_bg = "rgba(255,255,255,0.45)"
        popup_bg = "rgba(250,250,252,0.96)"
        sb_pill, sb_hover, sb_press = "rgba(0,0,0,0.24)", "rgba(0,0,0,0.44)", "rgba(0,0,0,0.62)"
        chev_dn = (assets_dir / "chevron_down_light.png").as_posix()
        chev_up = (assets_dir / "chevron_up_light.png").as_posix()

    return f"""
        QMainWindow, QDialog, QWidget#Root {{ background: {bg_grad}; color: {fg}; font-family: "Segoe UI Variable", "Segoe UI", "Malgun Gothic", sans-serif; font-size: 13px; }}
        QLabel {{ color: {fg}; background: transparent; }}
        QLabel#SubLabel {{ color: {sub}; font-size: 11px; }}
        QLabel#CardTitle {{ font-size: 13px; font-weight: 600; color: {fg}; padding-bottom: 1px; }}
        QLabel#Title {{ font-size: 20px; font-weight: 700; color: {fg}; letter-spacing: -0.3px; }}
        QLabel#HwBadge {{ background: {ctrl}; border: 1px solid {border}; border-radius: 13px; padding: 5px 11px; font-size: 11px; color: {sub}; }}
        QLabel#PlanBanner {{ background: {ctrl}; border: 1px solid {border}; border-radius: 14px; padding: 9px 11px; font-size: 11px; color: {fg}; }}
        QFrame#Card, QFrame#DropZone {{ background: {card}; border: 1px solid {border}; border-radius: 20px; }}
        QFrame#DropZone[dragActive="true"] {{ border: 2px dashed {accent}; background: rgba(10,132,255,0.08); }}
        QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
        QAbstractScrollArea::corner {{ background: transparent; border: none; }}
        QSplitter::handle {{ background: transparent; width: 6px; }}
        QSplitter::handle:hover {{ background: {accent}; border-radius: 3px; }}
        QPushButton {{ background: {ctrl}; color: {fg}; border: 1px solid {border}; border-radius: 12px; padding: 6px 11px; font-weight: 500; }}
        QPushButton:hover {{ background: {ctrl_hover}; }}
        QPushButton:pressed {{ background: rgba(120,120,128,0.28); }}
        QPushButton:disabled {{ color: {sub}; }}
        QPushButton#MiniBtn {{ padding: 4px 10px; border-radius: 10px; font-size: 11px; min-height: 20px; }}
        QPushButton#ChipBtn {{ padding: 3px 4px; border-radius: 9px; font-size: 11px; min-height: 18px; }}
        QPushButton#PrimaryBtn {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {accent_hi}, stop:1 {accent}); color: #FFFFFF; border: 1px solid rgba(255,255,255,0.35); border-radius: 16px; padding: 12px 16px; font-size: 14px; font-weight: 600; }}
        QPushButton#PrimaryBtn:hover {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #5EACFF, stop:1 {accent_hi}); }}
        QPushButton#DangerBtn {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #FF6961, stop:1 #FF3B30); color: #FFFFFF; border: 1px solid rgba(255,255,255,0.35); border-radius: 16px; padding: 12px 16px; font-size: 14px; font-weight: 600; }}
        QPushButton#SegBtn {{ background: transparent; border: none; border-radius: 10px; padding: 5px 6px; color: {sub}; font-size: 12px; font-weight: 500; }}
        QPushButton#SegBtn:checked {{ background: {seg_active}; color: {fg}; font-weight: 600; border: 1px solid {border}; }}
        QFrame#SegBox {{ background: {seg_bg}; border-radius: 12px; padding: 2px; border: 1px solid {border}; }}

        QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
            background: {ctrl}; color: {fg}; border: 1px solid {border}; border-radius: 11px; padding: 4px 9px; min-height: 23px;
        }}
        QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border: 1px solid {accent}; }}
        QComboBox::drop-down {{
            subcontrol-origin: padding; subcontrol-position: top right; width: 24px; border: none; background: transparent;
        }}
        QComboBox::down-arrow {{ image: url("{chev_dn}"); width: 12px; height: 12px; }}
        QSpinBox::up-button, QDoubleSpinBox::up-button {{
            subcontrol-origin: border; subcontrol-position: top right; width: 20px; border: none; background: transparent; border-top-right-radius: 10px;
        }}
        QSpinBox::down-button, QDoubleSpinBox::down-button {{
            subcontrol-origin: border; subcontrol-position: bottom right; width: 20px; border: none; background: transparent; border-bottom-right-radius: 10px;
        }}
        QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
        QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {ctrl_hover}; }}
        QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{chev_up}"); width: 10px; height: 10px; }}
        QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{chev_dn}"); width: 10px; height: 10px; }}

        /* Dropdown popup: translucent glass sheet, rounded-pill items */
        QComboBox QAbstractItemView {{
            background: {popup_bg}; color: {fg}; border: 1px solid {border}; border-radius: 14px; padding: 5px;
            selection-background-color: transparent; selection-color: {fg}; outline: 0;
        }}
        QComboBox QAbstractItemView::item {{ min-height: 30px; padding: 2px 8px; border-radius: 8px; }}

        /* File queue: glass surface, hairline rows, pill selection */
        QTableWidget {{
            background: rgba(255,255,255,0.04); alternate-background-color: {alt_row}; color: {fg};
            border: 1px solid {border}; border-radius: 16px; gridline-color: rgba(120,120,128,0.14);
            selection-background-color: {sel_bg}; selection-color: #FFFFFF; outline: 0;
        }}
        QTableWidget::item {{ padding: 5px 7px; border: none; }}
        QTableWidget::item:hover {{ background: rgba(120,120,128,0.10); }}
        QHeaderView {{ background: transparent; border: none; }}
        QHeaderView::section {{
            background: {header_bg}; color: {sub}; border: none;
            border-bottom: 1px solid {border};
            padding: 7px 8px; font-size: 11px; font-weight: 600;
        }}
        QHeaderView::section:first {{ border-top-left-radius: 15px; }}
        QHeaderView::section:last {{ border-top-right-radius: 15px; }}
        QTableCornerButton::section {{ background: {header_bg}; border: none; border-top-left-radius: 15px; }}
        QProgressBar {{ background: rgba(120,120,128,0.20); border: none; border-radius: 6px; height: 9px; text-align: center; color: transparent; }}
        QProgressBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {accent}, stop:1 {accent_hi}); border-radius: 6px; }}
        QProgressBar#CellProgBar {{ background: rgba(120,120,128,0.22); border: 1px solid {border}; border-radius: 10px; color: {fg}; font-size: 11px; font-weight: 600; text-align: center; }}
        QProgressBar#CellProgBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {accent}, stop:1 {accent_hi}); border-radius: 9px; }}
        QPlainTextEdit {{ background: rgba(120,120,128,0.10); color: {fg}; border: 1px solid {border}; border-radius: 14px; font-family: "Consolas", monospace; font-size: 11px; padding: 5px; }}
        QToolTip {{ background: {tip_bg}; color: {tip_fg}; border: 1px solid {border}; border-radius: 10px; padding: 7px 10px; font-size: 12px; }}
        QMessageBox {{ background: {popup_bg}; }}
        QMessageBox QLabel {{ color: {fg}; }}

        QScrollBar:vertical {{ background: transparent; width: 8px; margin: 3px 1px 3px 1px; border: none; }}
        QScrollBar::handle:vertical {{ background: {sb_pill}; min-height: 28px; border-radius: 3px; margin: 0px 1px 0px 1px; }}
        QScrollBar::handle:vertical:hover {{ background: {sb_hover}; }}
        QScrollBar::handle:vertical:pressed {{ background: {sb_press}; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
        QScrollBar::up-arrow:vertical, QScrollBar::down-arrow:vertical {{ height: 0px; width: 0px; border: none; background: none; }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
        QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 1px 3px 1px 3px; border: none; }}
        QScrollBar::handle:horizontal {{ background: {sb_pill}; min-width: 28px; border-radius: 3px; margin: 1px 0px 1px 0px; }}
        QScrollBar::handle:horizontal:hover {{ background: {sb_hover}; }}
        QScrollBar::handle:horizontal:pressed {{ background: {sb_press}; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
        QScrollBar::left-arrow:horizontal, QScrollBar::right-arrow:horizontal {{ width: 0px; height: 0px; border: none; background: none; }}
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; }}
    """
