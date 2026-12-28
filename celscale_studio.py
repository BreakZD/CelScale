from __future__ import annotations

import ctypes
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime
from dataclasses import replace
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QProcess, QMimeData, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QDrag, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar, QProgressDialog, QSlider,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from celscale_adaptive import vs_providers, VS_RIFE_VERSION
from celscale_temporal import source_script
from celscale_apple_ui import (
    AppleOverlayScrollArea,
    GlassComboBox,
    CardFrame,
    DropZone,
    PreviewDialog,
    ToggleSwitch,
    attach_apple_scrollbars,
    build_qss,
    ensure_ui_assets,
    make_compact_combo,
    make_wrap_label,
    render_icon_pixmap,
    set_all_apple_scrollbars_dark, RoundedProgressBar)
from celscale_core import (
    APP_VERSION,
    APP_VERSION_FULL,
    APP_DIR,
    ASSETS_DIR,
    BIN_DIR,
    I18N,
    VIDEO_EXTS,
    CalibrationResult,
    CalibrationThread,
    EncodePlan,
    EnginePath,
    interpolation_name,
    EngineInstallerThread,
    HardwareInfo,
    JobSettings,
    MediaInfo,
    ProcessingWorker,
    build_encode_plan,
    build_full_vf,
    build_look_filters,
    cleanup_work_junk,
    compute_hw_fingerprint,
    compute_output_dims,
    compute_output_fps,
    fmt_duration,
    fmt_size_mb,
    get_missing_recommended_engines,
    install_bfrc_archive,
    launch_realtime_player,
    load_hw_state,
    measure_reusable_chunks_mb,
    probe_hardware,
    probe_media,
    register_windows_file_associations,
    resolve_effective_player_plan,
    run_cmd,
    save_hw_state,
    unregister_windows_file_associations,
)

from celscale_player import anime4k_effective_tier, bfrc_playback_status

ARCHIVE_EXTS = {".zip", ".7z"}


class DraggableQueueTable(QTableWidget):
    row_moved = Signal(int, int)
    MIME_TYPE = "application/x-celscale-row"

    def __init__(self, rows: int, cols: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(rows, cols, parent)
        self._drag_src_row: int = -1
        self._drop_indicator_row: int = -1
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setDragDropOverwriteMode(False)
        self.setDropIndicatorShown(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)

    def startDrag(self, supportedActions) -> None:
        rows = sorted({idx.row() for idx in self.selectedIndexes()})
        if not rows:
            return
        self._drag_src_row = rows[0]
        mime = QMimeData()
        mime.setData(self.MIME_TYPE, str(self._drag_src_row).encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.MoveAction)
        self._drag_src_row = -1
        self._drop_indicator_row = -1
        self.viewport().update()

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasFormat(self.MIME_TYPE):
            event.acceptProposedAction()
        else:
            event.ignore()

    def _insertion_row(self, pos) -> int:
        """Insertion index 0..rowCount from a drop position (row midpoint)."""
        idx = self.indexAt(pos)
        if not idx.isValid():
            return self.rowCount()
        rect = self.visualRect(idx)
        return idx.row() + (1 if pos.y() > rect.center().y() else 0)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasFormat(self.MIME_TYPE):
            self._drop_indicator_row = self._insertion_row(event.position().toPoint())
            self.viewport().update()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._drop_indicator_row = -1
        self.viewport().update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        if not event.mimeData().hasFormat(self.MIME_TYPE):
            event.ignore()
            return
        raw = bytes(event.mimeData().data(self.MIME_TYPE)).decode("utf-8", "ignore").strip()
        try:
            src_row = int(raw)
        except ValueError:
            src_row = self._drag_src_row
        ins = self._insertion_row(event.position().toPoint())
        # Convert insertion index to the final row after removal: dropping
        # below the source shifts everything up one (the old code landed
        # one row too far when dragging down).
        dst_row = ins - 1 if src_row < ins else ins
        self._drop_indicator_row = -1
        self.viewport().update()
        event.acceptProposedAction()
        if src_row != dst_row and 0 <= src_row < self.rowCount() and 0 <= dst_row < self.rowCount():
            QTimer.singleShot(0, lambda s=src_row, d=dst_row: self.row_moved.emit(s, d))

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._drop_indicator_row >= 0 and self.rowCount() > 0:
            painter = QPainter(self.viewport())
            painter.setPen(QPen(QColor("#0A84FF"), 2))
            if self._drop_indicator_row < self.rowCount():
                rect = self.visualRect(self.model().index(self._drop_indicator_row, 0))
                y = rect.top()
            else:
                rect = self.visualRect(self.model().index(self.rowCount() - 1, 0))
                y = rect.bottom()
            painter.drawLine(4, y, self.viewport().width() - 4, y)
            painter.end()


class PlayerLaunch(QThread):
    result = Signal(bool, str)

    def run(self):
        try:
            info, hw, settings, hz = self.args
            result = launch_realtime_player(info.path, hw, settings, src_w=info.width, src_h=info.height,
                                            src_fps=info.fps, display_hz=hz, duration=info.duration,
                                            cancelled=self.isInterruptionRequested)
            if not self.isInterruptionRequested():
                self.result.emit(*result)
        except Exception as exc:
            self.result.emit(False, str(exc))


class CelScaleWindow(QMainWindow):
    _launch_thread = None
    def __init__(self, app_icon: QIcon, startup_paths: Optional[list[Path]] = None) -> None:
        super().__init__()
        self.lang = "en"
        self.dark_mode = False
        self.hw = HardwareInfo()
        self._hw_state: dict = load_hw_state()
        self._auto_install_attempted: bool = False
        self._active_install_is_auto: bool = False
        self._pending_autoplay_path: Optional[Path] = None

        self.queue: list[MediaInfo] = []
        self.queue_uids: list[str] = []
        self.status_states: list[str] = []
        self.status_notes: list[str] = []
        self.cal_cache: dict[str, CalibrationResult] = {}
        self.worker: Optional[ProcessingWorker] = None
        self.installer: Optional[EngineInstallerThread] = None
        self.calibrator: Optional[CalibrationThread] = None
        self._hw_thread: Optional[QThread] = None

        self._running_pct: int = 0
        self._running_label: str = "0%"
        self._done_geometry = {}

        self._lock_reason: str = ""
        self._locked_settings: Optional[JobSettings] = None
        self._probe_pending: bool = False
        self._pending_hw: Optional[HardwareInfo] = None
        self._pending_restore: dict = {}
        self._routes: dict[str, EnginePath] = {}
        self._probed = False
        self._retired_vendors: set[str] = set()
        self._restoring: bool = False
        self._target_unit: str = "MB"
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(800)
        self._save_timer.timeout.connect(self._save_ui_settings)
        self._lockable_cards: list[QWidget] = []
        self._lockable_queue_btns: list[QPushButton] = []

        self.setWindowIcon(app_icon)
        self.setAcceptDrops(True)  # whole window: videos + BFRC zip anywhere
        self.setMinimumSize(820, 580)
        init_w, init_h = 1180, 750
        screen = QApplication.primaryScreen()
        if screen is not None:
            ag = screen.availableGeometry()
            init_w = min(1240, max(820, int(ag.width() * 0.92)))
            init_h = min(790, max(580, int(ag.height() * 0.90)))
            self.resize(init_w, init_h)
            self.move(
                ag.x() + max(0, (ag.width() - init_w) // 2),
                ag.y() + max(0, (ag.height() - init_h) // 2),
            )
        else:
            self.resize(init_w, init_h)

        self._build_ui(init_w)
        self._restore_ui_settings()
        self._apply_theme()
        self._on_setting_changed()
        self._retranslate()
        self._update_estimates()
        QTimer.singleShot(0, self._auto_balance_columns)

        cleaned_cnt, freed_mb = cleanup_work_junk("", keep_resume_chunks=False, clean_downloads=True)
        if cleaned_cnt > 0:
            self._log(f"[Startup Cleanup] Removed {cleaned_cnt} stale temp item(s), freed {fmt_size_mb(freed_mb)}.")

        if startup_paths:
            self._add_paths(startup_paths)
            if self.queue:
                self.table.selectRow(0)
                self._pending_autoplay_path = self.queue[0].path

        self._start_hw_probe()

    def _tr(self, key: str) -> str:
        return I18N[self.lang].get(key, key)

    def _is_busy(self) -> bool:
        return bool(self._lock_reason)

    def _set_controls_locked(self, locked: bool, reason: str = "") -> None:
        self._lock_reason = reason if locked else ""
        if locked:
            self.prog_bar.show()
        if not locked:
            self._locked_settings = None

        for card in self._lockable_cards:
            card.setEnabled(not locked)

        lock_add_clear = locked and reason in {"encoding", "installing", "calibrating"}
        for btn in (self.btn_add_files, self.btn_add_folder, self.btn_clear):
            btn.setEnabled(not lock_add_clear)
        # Removing pending rows stays available while encoding (worker
        # syncs), but not while calibrating/installing.
        self.btn_remove.setEnabled(not (locked and reason in {"installing", "calibrating"}))
        self.drop_zone.setAcceptDrops(True)  # BFRC zip drop must work during install
        self.table.setDragEnabled(not (locked and reason in {"installing", "calibrating"}))
        # Playing during install can launch a half-installed mpv/MPC-HC.
        play_locked = locked and reason == "installing"
        self.btn_play_sel.setEnabled(not play_locked)
        if hasattr(self, "btn_play_now"):
            self.btn_play_now.setEnabled(not play_locked)

        if locked and reason in {"calibrating", "installing"}:
            self.btn_start.setEnabled(False)
        else:
            self.btn_start.setEnabled(True)

        if locked and reason:
            self.lbl_lock_banner.setText(self._tr(f"lock_{reason}"))
            self.lbl_lock_banner.setVisible(True)
        else:
            self.lbl_lock_banner.setVisible(False)
            if self._pending_hw is not None:
                pending, self._pending_hw = self._pending_hw, None
                QTimer.singleShot(0, lambda hw=pending: self._on_hw_probed(hw))
            elif self._probe_pending:
                self._probe_pending = False
                QTimer.singleShot(0, self._start_hw_probe)

    def _make_seg(self, items: list[tuple[str, str]], default: str) -> tuple[QFrame, QButtonGroup, dict[str, QPushButton]]:
        box = QFrame()
        box.setObjectName("SegBox")
        box.setMinimumWidth(0)
        lay = QHBoxLayout(box)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        btns: dict[str, QPushButton] = {}
        for key, label in items:
            b = QPushButton(label)
            b.setObjectName("SegBtn")
            b.setCheckable(True)
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            if key == default:
                b.setChecked(True)
            grp.addButton(b)
            lay.addWidget(b)
            btns[key] = b
        return box, grp, btns

    def _make_inspector_scroll(self) -> tuple[AppleOverlayScrollArea, QVBoxLayout]:
        sc = AppleOverlayScrollArea()
        wrap = QWidget()
        wrap.setMinimumWidth(0)
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 0, 10, 0)
        lay.setSpacing(10)
        sc.setWidget(wrap)
        return sc, lay

    def _configure_grid(self, grid: QGridLayout) -> None:
        grid.setContentsMargins(12, 12, 12, 12)
        grid.setVerticalSpacing(7)
        grid.setHorizontalSpacing(8)
        grid.setColumnStretch(0, 4)
        grid.setColumnStretch(1, 5)

    def _build_look_card(
        self,
        title_attr: str,
        preset_default: str,
        show_denoise: bool,
        on_preset,
        on_change,
        on_preview,
        on_reset,
    ) -> tuple[CardFrame, dict]:
        card = CardFrame()
        lk = QGridLayout(card)
        self._configure_grid(lk)
        t_lbl = QLabel()
        t_lbl.setObjectName("CardTitle")
        setattr(self, title_attr, t_lbl)
        lk.addWidget(t_lbl, 0, 0, 1, 2)

        l_preset = make_wrap_label()
        cmb_preset = make_compact_combo(210)
        if show_denoise:
            cmb_preset.addItem("Auto", "auto")
        for code in ("off", "anime", "vivid", "cinema", "clean"):
            cmb_preset.addItem(code, code)
        idx_p = cmb_preset.findData(preset_default)
        if idx_p >= 0:
            cmb_preset.setCurrentIndex(idx_p)
        cmb_preset.currentIndexChanged.connect(on_preset)
        lk.addWidget(l_preset, 1, 0)
        lk.addWidget(cmb_preset, 1, 1)

        l_dn = make_wrap_label()
        cmb_dn = make_compact_combo(210)
        for code in ("off", "light", "med"):
            cmb_dn.addItem(code, code)
        cmb_dn.currentIndexChanged.connect(on_change)
        l_dn.setVisible(show_denoise)
        cmb_dn.setVisible(show_denoise)
        lk.addWidget(l_dn, 2, 0)
        lk.addWidget(cmb_dn, 2, 1)

        l_sh = make_wrap_label()
        cmb_sh = make_compact_combo(210)
        for code in ("off", "cas", "unsharp"):
            cmb_sh.addItem(code, code)
        lk.addWidget(l_sh, 3, 0)
        lk.addWidget(cmb_sh, 3, 1)

        l_sa = make_wrap_label()
        sp_sa = QDoubleSpinBox()
        sp_sa.setRange(0.0, 1.0)
        sp_sa.setSingleStep(0.05)
        sp_sa.setValue(0.28 if preset_default == "anime" else 0.0)
        sp_sa.setMinimumWidth(0)
        sp_sa.valueChanged.connect(on_change)

        def _on_sharpen_mode_changed(_idx: int = 0) -> None:
            # Manually picking CAS/Unsharp with strength 0 was a no-op the
            # UI presented as active; seed a sensible default. Presets set
            # both widgets with signals blocked, so they are unaffected.
            if str(cmb_sh.currentData()) != "off" and sp_sa.value() <= 0.01:
                sp_sa.blockSignals(True)
                sp_sa.setValue(0.28)
                sp_sa.blockSignals(False)
            on_change()

        cmb_sh.currentIndexChanged.connect(_on_sharpen_mode_changed)
        lk.addWidget(l_sa, 4, 0)
        lk.addWidget(sp_sa, 4, 1)

        l_br = make_wrap_label()
        sp_br = QDoubleSpinBox()
        sp_br.setRange(-0.30, 0.30)
        sp_br.setSingleStep(0.02)
        sp_br.setValue(0.0)
        sp_br.setMinimumWidth(0)
        sp_br.valueChanged.connect(on_change)
        lk.addWidget(l_br, 5, 0)
        lk.addWidget(sp_br, 5, 1)

        l_ct = make_wrap_label()
        sp_ct = QDoubleSpinBox()
        sp_ct.setRange(0.70, 1.50)
        sp_ct.setSingleStep(0.02)
        sp_ct.setValue(1.04 if preset_default == "anime" else 1.00)
        sp_ct.setMinimumWidth(0)
        sp_ct.valueChanged.connect(on_change)
        lk.addWidget(l_ct, 6, 0)
        lk.addWidget(sp_ct, 6, 1)

        l_sat = make_wrap_label()
        sp_sat = QDoubleSpinBox()
        sp_sat.setRange(0.50, 1.80)
        sp_sat.setSingleStep(0.03)
        sp_sat.setValue(1.08 if preset_default == "anime" else 1.00)
        sp_sat.setMinimumWidth(0)
        sp_sat.valueChanged.connect(on_change)
        lk.addWidget(l_sat, 7, 0)
        lk.addWidget(sp_sat, 7, 1)

        l_gm = make_wrap_label()
        sp_gm = QDoubleSpinBox()
        sp_gm.setRange(0.60, 1.50)
        sp_gm.setSingleStep(0.02)
        sp_gm.setValue(1.00)
        sp_gm.setMinimumWidth(0)
        sp_gm.valueChanged.connect(on_change)
        lk.addWidget(l_gm, 8, 0)
        lk.addWidget(sp_gm, 8, 1)

        lk_btns = QHBoxLayout()
        lk_btns.setSpacing(6)
        btn_prev = QPushButton()
        btn_rst = QPushButton()
        btn_prev.setMinimumWidth(0)
        btn_rst.setMinimumWidth(0)
        btn_prev.clicked.connect(on_preview)
        btn_rst.clicked.connect(on_reset)
        lk_btns.addWidget(btn_prev, 1)
        lk_btns.addWidget(btn_rst)
        l_temporal = make_wrap_label()
        sw_temporal = ToggleSwitch(False)
        sw_temporal.toggled.connect(on_change)
        lk.addWidget(l_temporal, 10, 0)
        lk.addWidget(sw_temporal, 10, 1, Qt.AlignmentFlag.AlignRight)
        l_dpir = make_wrap_label()
        sw_dpir = ToggleSwitch(False)
        if title_attr=="t_enc_look":
            lk.addWidget(l_dpir,11,0)
            lk.addWidget(sw_dpir,11,1,Qt.AlignmentFlag.AlignRight)
            sw_dpir.toggled.connect(lambda on: on and sw_temporal.setChecked(True))
            sw_temporal.toggled.connect(lambda on: not on and sw_dpir.setChecked(False))
            sw_dpir.toggled.connect(on_change)
        # Burned-in subtitle removal + AI correction/translation.
        l_sub = make_wrap_label()
        sw_sub = ToggleSwitch(False)
        sw_sub.toggled.connect(on_change)
        lk.addWidget(l_sub, 12, 0)
        lk.addWidget(sw_sub, 12, 1, Qt.AlignmentFlag.AlignRight)
        l_sublang = make_wrap_label()
        cmb_sublang = QComboBox()
        for code in ("auto", "en", "ko", "ja", "zh"):
            cmb_sublang.addItem(code, code)
        cmb_sublang.currentIndexChanged.connect(on_change)
        lk.addWidget(l_sublang, 13, 0)
        lk.addWidget(cmb_sublang, 13, 1)
        l_subtr = make_wrap_label()
        cmb_subtr = QComboBox()
        for code in ("", "ko", "en", "ja", "zh"):
            cmb_subtr.addItem(code or "-", code)
        cmb_subtr.currentIndexChanged.connect(on_change)
        lk.addWidget(l_subtr, 14, 0)
        lk.addWidget(cmb_subtr, 14, 1)
        hint = make_wrap_label()
        lk.addWidget(hint, 15, 0, 1, 2)
        lk.addLayout(lk_btns, 16, 0, 1, 2)

        return card, {
            "l_preset": l_preset, "cmb_preset": cmb_preset,
            "l_dn": l_dn, "cmb_dn": cmb_dn,
            "l_sh": l_sh, "cmb_sh": cmb_sh,
            "l_sa": l_sa, "sp_sa": sp_sa,
            "l_br": l_br, "sp_br": sp_br,
            "l_ct": l_ct, "sp_ct": sp_ct,
            "l_sat": l_sat, "sp_sat": sp_sat,
            "l_temporal": l_temporal, "sw_temporal": sw_temporal,
            "hint": hint, "l_dpir":l_dpir, "sw_dpir":sw_dpir,
            "l_sub": l_sub, "sw_sub": sw_sub, "l_sublang": l_sublang,
            "cmb_sublang": cmb_sublang, "l_subtr": l_subtr, "cmb_subtr": cmb_subtr,
            "l_gm": l_gm, "sp_gm": sp_gm,
            "btn_prev": btn_prev, "btn_rst": btn_rst,
        }

    def _build_ui(self, init_w: int) -> None:
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(14, 10, 14, 12)
        outer.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(8)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(render_icon_pixmap(36))
        icon_lbl.setFixedSize(36, 36)
        header.addWidget(icon_lbl)

        tcol = QVBoxLayout()
        tcol.setSpacing(0)
        self.lbl_title = QLabel(f"CelScale v{APP_VERSION_FULL}")
        self.lbl_title.setObjectName("Title")
        self.lbl_sub = QLabel()
        self.lbl_sub.setObjectName("SubLabel")
        self.lbl_sub.setMinimumWidth(0)
        tcol.addWidget(self.lbl_title)
        tcol.addWidget(self.lbl_sub)
        header.addLayout(tcol)
        header.addStretch(1)

        self.lbl_hw_badge = QLabel()
        self.lbl_hw_badge.setObjectName("HwBadge")
        self.lbl_hw_badge.setMaximumWidth(280)
        header.addWidget(self.lbl_hw_badge)

        lang_box, _, self.lang_btns = self._make_seg([("en", "EN"), ("ko", "한국어")], "en")
        lang_box.setFixedWidth(104)
        self.lang_btns["en"].clicked.connect(lambda: self._set_lang("en"))
        self.lang_btns["ko"].clicked.connect(lambda: self._set_lang("ko"))
        header.addWidget(lang_box)

        self.btn_theme = QPushButton("Dark")
        self.btn_theme.setFixedWidth(60)
        self.btn_theme.clicked.connect(self._toggle_theme)
        header.addWidget(self.btn_theme)
        outer.addLayout(header)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.splitterMoved.connect(lambda *_: self._auto_balance_columns())

        left_w = QWidget()
        left_w.setMinimumWidth(380)
        left = QVBoxLayout(left_w)
        left.setContentsMargins(0, 0, 2, 0)
        left.setSpacing(10)

        self.drop_zone = DropZone()
        self.drop_zone.paths_dropped.connect(self._add_paths)
        dz_lay = QVBoxLayout(self.drop_zone)
        dz_lay.setContentsMargins(14, 12, 14, 12)
        dz_lay.setSpacing(8)

        self.lbl_drop_title = QLabel()
        self.lbl_drop_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_drop_title.setStyleSheet("font-size: 14px; font-weight: 600;")
        self.lbl_drop_sub = QLabel()
        self.lbl_drop_sub.setObjectName("SubLabel")
        self.lbl_drop_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_drop_sub.setWordWrap(True)
        dz_lay.addWidget(self.lbl_drop_title)
        dz_lay.addWidget(self.lbl_drop_sub)

        qbtn_row = QHBoxLayout()
        qbtn_row.setSpacing(6)
        self.btn_add_files = QPushButton()
        self.btn_add_folder = QPushButton()
        self.btn_play_sel = QPushButton()
        self.btn_remove = QPushButton()
        self.btn_clear = QPushButton()
        self.btn_fit = QPushButton()
        self.btn_fit.setObjectName("MiniBtn")
        self.btn_add_files.clicked.connect(self._browse_files)
        self.btn_add_folder.clicked.connect(self._browse_folder)
        self.btn_play_sel.clicked.connect(self._play_selected)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_clear.clicked.connect(self._clear_queue)
        self.btn_fit.clicked.connect(self._fit_table_columns)
        self._lockable_queue_btns = [self.btn_add_files, self.btn_add_folder, self.btn_remove, self.btn_clear]
        for b in (self.btn_add_files, self.btn_add_folder, self.btn_play_sel, self.btn_remove, self.btn_clear):
            b.setMinimumWidth(0)
            qbtn_row.addWidget(b)
        qbtn_row.addStretch(1)
        qbtn_row.addWidget(self.btn_fit)
        dz_lay.addLayout(qbtn_row)

        self.table = DraggableQueueTable(0, 5)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setWordWrap(False)
        self.table.setMouseTracking(True)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(36)
        hdr = self.table.horizontalHeader()
        hdr.setStretchLastSection(False)
        for col, width in enumerate((220, 162, 162, 92, 112)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(col, width)
        self.table.itemSelectionChanged.connect(self._update_estimates)
        self.table.cellDoubleClicked.connect(lambda _r, _c: self._play_selected())
        self.table.row_moved.connect(self._on_rows_reordered)
        self.table_overlay = attach_apple_scrollbars(self.table, enable_v=True, enable_h=True)
        hdr.sectionResized.connect(lambda *_: self.table_overlay.reposition())
        dz_lay.addWidget(self.table, 1)
        left.addWidget(self.drop_zone, 1)

        prog_card = CardFrame()
        pc_lay = QVBoxLayout(prog_card)
        pc_lay.setContentsMargins(14, 10, 14, 10)
        pc_lay.setSpacing(6)
        top_p = QHBoxLayout()
        self.lbl_prog = QLabel()
        self.lbl_prog.setObjectName("SubLabel")
        self.lbl_prog.setMinimumWidth(0)
        self.btn_toggle_log = QPushButton()
        self.btn_toggle_log.setObjectName("MiniBtn")
        self.btn_toggle_log.clicked.connect(self._toggle_log)
        top_p.addWidget(self.lbl_prog, 1)
        top_p.addWidget(self.btn_toggle_log)
        pc_lay.addLayout(top_p)

        self.prog_bar = QProgressBar()
        self.prog_bar.setRange(0, 100)
        pc_lay.addWidget(self.prog_bar)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(130)
        self.log_view.setVisible(False)
        self.log_overlay = attach_apple_scrollbars(self.log_view, enable_v=True, enable_h=True)
        pc_lay.addWidget(self.log_view)
        left.addWidget(prog_card)
        self.splitter.addWidget(left_w)

        right_w = QWidget()
        right_w.setMinimumWidth(350)
        right_outer = QVBoxLayout(right_w)
        right_outer.setContentsMargins(2, 0, 0, 0)
        right_outer.setSpacing(8)

        tab_box, _, self.tab_btns = self._make_seg(
            [("enc", "Encode"), ("play", "Player"), ("set", "Settings")],
            "enc",
        )
        self.tab_btns["enc"].clicked.connect(lambda: self.inspector_stack.setCurrentIndex(0))
        self.tab_btns["play"].clicked.connect(lambda: self.inspector_stack.setCurrentIndex(1))
        self.tab_btns["set"].clicked.connect(lambda: self.inspector_stack.setCurrentIndex(2))
        right_outer.addWidget(tab_box)

        self.lbl_lock_banner = QLabel()
        self.lbl_lock_banner.setObjectName("LockBanner")
        self.lbl_lock_banner.setWordWrap(True)
        self.lbl_lock_banner.setVisible(False)
        right_outer.addWidget(self.lbl_lock_banner)

        self.inspector_stack = QStackedWidget()

        # ---------------- TAB 0: ENCODE ----------------
        p0_scroll, p0_lay = self._make_inspector_scroll()

        c_out = CardFrame()
        lo = QGridLayout(c_out)
        self._configure_grid(lo)
        self.t_out = QLabel()
        self.t_out.setObjectName("CardTitle")
        lo.addWidget(self.t_out, 0, 0, 1, 2)

        self.l_content = make_wrap_label()
        c_seg, _, self.content_btns = self._make_seg([("auto", "Auto"), ("anime", "Anime"), ("live", "Live-Action")], "auto")
        for b in self.content_btns.values():
            b.clicked.connect(self._on_content_changed)
        lo.addWidget(self.l_content, 1, 0)
        lo.addWidget(c_seg, 1, 1)

        self.l_strategy = make_wrap_label()
        self.cmb_strategy = make_compact_combo(250)
        for code in ("auto", "fast_hw", "quality_ai", "max_comp"):
            self.cmb_strategy.addItem(code, code)
        self.cmb_strategy.currentIndexChanged.connect(self._update_estimates)
        lo.addWidget(self.l_strategy, 2, 0)
        lo.addWidget(self.cmb_strategy, 2, 1)

        self.l_res = make_wrap_label()
        self.cmb_res = make_compact_combo(180)
        for code in ("1080p", "1440p", "4K", "2x", "source", "custom"):
            self.cmb_res.addItem(code, code)
        self.cmb_res.currentIndexChanged.connect(self._on_setting_changed)
        lo.addWidget(self.l_res, 3, 0)
        lo.addWidget(self.cmb_res, 3, 1)

        self.custom_res_row = QWidget()
        cr_l = QHBoxLayout(self.custom_res_row)
        cr_l.setContentsMargins(0, 0, 0, 0)
        cr_l.setSpacing(4)
        self.spin_cw, self.spin_ch = QSpinBox(), QSpinBox()
        for sp, val, mx in ((self.spin_cw, 1920, 7680), (self.spin_ch, 1080, 4320)):
            sp.setRange(128, mx)
            sp.setSingleStep(16)
            sp.setValue(val)
            sp.setMinimumWidth(0)
            sp.valueChanged.connect(self._update_estimates)
            # Encoders need even dimensions; snap typed odd values.
            sp.editingFinished.connect(lambda w=sp: w.setValue(w.value() + (w.value() % 2)))
        cr_l.addWidget(self.spin_cw, 1)
        cr_l.addWidget(QLabel("×"))
        cr_l.addWidget(self.spin_ch, 1)
        lo.addWidget(self.custom_res_row, 4, 1)

        self.l_fps = make_wrap_label()
        self.cmb_fps = make_compact_combo(180)
        for code in ("60", "48", "2x", "off", "custom"):
            self.cmb_fps.addItem(code, code)
        self.cmb_fps.currentIndexChanged.connect(self._on_setting_changed)
        lo.addWidget(self.l_fps, 5, 0)
        lo.addWidget(self.cmb_fps, 5, 1)

        self.spin_cfps = QDoubleSpinBox()
        self.spin_cfps.setRange(1.0, 240.0)
        self.spin_cfps.setDecimals(3)
        self.spin_cfps.setSingleStep(1.0)
        self.spin_cfps.setValue(48.0)
        self.spin_cfps.setMinimumWidth(0)
        self.spin_cfps.valueChanged.connect(self._update_estimates)
        lo.addWidget(self.spin_cfps, 6, 1)

        self.l_container = make_wrap_label()
        cont_seg, _, self.cont_btns = self._make_seg([("mkv", "MKV"), ("mp4", "MP4")], "mp4")
        for b in self.cont_btns.values():
            b.clicked.connect(self._update_estimates)
        lo.addWidget(self.l_container, 7, 0)
        lo.addWidget(cont_seg, 7, 1)
        p0_lay.addWidget(c_out)

        c_sz = CardFrame()
        ls = QGridLayout(c_sz)
        self._configure_grid(ls)
        self.t_size = QLabel()
        self.t_size.setObjectName("CardTitle")
        ls.addWidget(self.t_size, 0, 0, 1, 2)

        mode_seg, _, self.mode_btns = self._make_seg([("auto", "Auto"), ("target", "Target"), ("cq", "Fixed CQ")], "target")
        for b in self.mode_btns.values():
            b.clicked.connect(self._on_setting_changed)
        ls.addWidget(mode_seg, 1, 0, 1, 2)

        self.l_target = make_wrap_label()
        self.target_row = QWidget()
        tr_l = QHBoxLayout(self.target_row)
        tr_l.setContentsMargins(0, 0, 0, 0)
        tr_l.setSpacing(4)
        self.spin_target = QDoubleSpinBox()
        self.spin_target.setRange(0.1, 50000)
        self.spin_target.setDecimals(1)
        self.spin_target.setValue(500)
        self.spin_target.setSingleStep(50)
        self.spin_target.setMinimumWidth(0)
        self.spin_target.valueChanged.connect(self._update_estimates)
        self.cmb_unit = GlassComboBox()
        self.cmb_unit.addItems(["MB", "GB", "%"])
        self.cmb_unit.setFixedWidth(72)
        attach_apple_scrollbars(self.cmb_unit.view(), enable_v=True, enable_h=False)
        self.cmb_unit.currentIndexChanged.connect(self._on_target_unit_changed)
        tr_l.addWidget(self.spin_target, 1)
        tr_l.addWidget(self.cmb_unit)
        ls.addWidget(self.l_target, 2, 0)
        ls.addWidget(self.target_row, 2, 1)

        self.presets_row = QWidget()
        pr_l = QHBoxLayout(self.presets_row)
        pr_l.setContentsMargins(0, 0, 0, 0)
        pr_l.setSpacing(3)
        for lbl, val, unit in [("500M", 500, "MB"), ("750M", 750, "MB"), ("1.2G", 1.2, "GB"), ("2G", 2.0, "GB"), ("4G", 4.0, "GB"), ("50%", 50, "%")]:
            cb = QPushButton(lbl)
            cb.setObjectName("ChipBtn")
            cb.setMinimumWidth(0)
            cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            cb.clicked.connect(lambda _chk=False, v=val, u=unit: self._apply_size_preset(v, u))
            pr_l.addWidget(cb)
        ls.addWidget(self.presets_row, 3, 0, 1, 2)

        self.l_action_safe = make_wrap_label()
        self.sw_action_safe = ToggleSwitch(False)
        self.sw_action_safe.toggled.connect(self._update_estimates)
        ls.addWidget(self.l_action_safe, 4, 0)
        ls.addWidget(self.sw_action_safe, 4, 1, Qt.AlignmentFlag.AlignRight)

        self.l_vmaf_auto = make_wrap_label()
        self.sw_vmaf_auto = ToggleSwitch(True)
        self.sw_vmaf_auto.toggled.connect(self._on_setting_changed)
        ls.addWidget(self.l_vmaf_auto, 5, 0)
        ls.addWidget(self.sw_vmaf_auto, 5, 1, Qt.AlignmentFlag.AlignRight)

        self.l_vmaf_target = make_wrap_label()
        self.spin_vmaf = QDoubleSpinBox()
        self.spin_vmaf.setRange(85.0, 99.0)
        self.spin_vmaf.setSingleStep(0.5)
        self.spin_vmaf.setValue(95.0)
        self.spin_vmaf.setMinimumWidth(0)
        self.spin_vmaf.valueChanged.connect(self._update_estimates)
        ls.addWidget(self.l_vmaf_target, 6, 0)
        ls.addWidget(self.spin_vmaf, 6, 1)

        self.l_cq = make_wrap_label()
        self.spin_cq = QSpinBox()
        self.spin_cq.setRange(12, 48)
        self.spin_cq.setValue(32)
        self.spin_cq.setMinimumWidth(0)
        self.spin_cq.valueChanged.connect(self._update_estimates)
        ls.addWidget(self.l_cq, 7, 0)
        ls.addWidget(self.spin_cq, 7, 1)

        self.l_codec = make_wrap_label()
        self.cmb_codec = make_compact_combo(200)
        for lbl, code in [("Auto Optimal Codec", "auto"), ("AV1", "av1"), ("HEVC (H.265)", "hevc"), ("H.264 (AVC)", "h264")]:
            self.cmb_codec.addItem(lbl, code)
        self.cmb_codec.currentIndexChanged.connect(self._update_estimates)
        ls.addWidget(self.l_codec, 8, 0)
        ls.addWidget(self.cmb_codec, 8, 1)

        self.l_10bit = make_wrap_label()
        self.sw_10bit = ToggleSwitch(True)
        self.sw_10bit.toggled.connect(self._update_estimates)
        ls.addWidget(self.l_10bit, 9, 0)
        ls.addWidget(self.sw_10bit, 9, 1, Qt.AlignmentFlag.AlignRight)

        self.lbl_plan_banner = QLabel()
        self.lbl_plan_banner.setObjectName("PlanBanner")
        self.lbl_plan_banner.setWordWrap(True)
        self.lbl_plan_banner.setMinimumWidth(0)
        ls.addWidget(self.lbl_plan_banner, 10, 0, 1, 2)

        self.btn_measure = QPushButton()
        self.btn_measure.setObjectName("MiniBtn")
        self.btn_measure.setMinimumWidth(0)
        self.btn_measure.clicked.connect(self._run_calibrate)
        ls.addWidget(self.btn_measure, 11, 0, 1, 2)
        p0_lay.addWidget(c_sz)

        self.c_enc_lk, self.enc_lk = self._build_look_card(
            "t_enc_look",
            preset_default="auto",
            show_denoise=True,
            on_preset=self._apply_enc_look_preset,
            on_change=self._on_setting_changed,
            on_preview=lambda: self._open_preview("encode"),
            on_reset=self._reset_enc_look,
        )
        p0_lay.addWidget(self.c_enc_lk)
        p0_lay.addStretch(1)
        self.inspector_stack.addWidget(p0_scroll)

        # ---------------- TAB 1: PLAYER & INDEPENDENT LOOK FILTER ----------------
        p1_scroll, p1_lay = self._make_inspector_scroll()

        c_pl = CardFrame()
        lpl = QGridLayout(c_pl)
        self._configure_grid(lpl)
        self.t_player = QLabel()
        self.t_player.setObjectName("CardTitle")
        lpl.addWidget(self.t_player, 0, 0, 1, 2)

        self.l_player_content = make_wrap_label()
        pc_seg, _, self.player_content_btns = self._make_seg([("auto", "Auto"), ("anime", "Anime"), ("live", "Live-Action")], "auto")
        for b in self.player_content_btns.values():
            b.clicked.connect(self._update_estimates)
        lpl.addWidget(self.l_player_content, 1, 0)
        lpl.addWidget(pc_seg, 1, 1)

        self.l_player_mode = make_wrap_label()
        self.cmb_player_mode = make_compact_combo(230)
        for code in ("auto", "both", "upscale_only", "interp_only", "lightweight"):
            self.cmb_player_mode.addItem(code, code)
        self.cmb_player_mode.currentIndexChanged.connect(self._update_estimates)
        lpl.addWidget(self.l_player_mode, 2, 0)
        lpl.addWidget(self.cmb_player_mode, 2, 1)

        self.lbl_player_banner = QLabel()
        self.lbl_player_banner.setObjectName("PlanBanner")
        self.lbl_player_banner.setWordWrap(True)
        self.lbl_player_banner.setMinimumWidth(0)
        lpl.addWidget(self.lbl_player_banner, 3, 0, 1, 2)

        self.btn_play_now = QPushButton()
        self.btn_play_now.setObjectName("PrimaryBtn")
        self.btn_play_now.clicked.connect(self._play_selected)
        lpl.addWidget(self.btn_play_now, 4, 0, 1, 2)
        p1_lay.addWidget(c_pl)

        c_sc = CardFrame()
        lsc = QVBoxLayout(c_sc)
        lsc.setContentsMargins(12, 12, 12, 12)
        lsc.setSpacing(6)
        self.t_shortcuts = QLabel()
        self.t_shortcuts.setObjectName("CardTitle")
        self.lbl_shortcuts = QLabel()
        self.lbl_shortcuts.setWordWrap(True)
        self.lbl_shortcuts.setObjectName("SubLabel")
        self.lbl_shortcuts.setStyleSheet("line-height: 1.45;")
        lsc.addWidget(self.t_shortcuts)
        lsc.addWidget(self.lbl_shortcuts)
        p1_lay.addWidget(c_sc)

        self.c_pl_lk, self.pl_lk = self._build_look_card(
            "t_pl_look",
            preset_default="off",
            show_denoise=False,
            on_preset=self._apply_pl_look_preset,
            on_change=self._on_setting_changed,
            on_preview=lambda: self._open_preview("player"),
            on_reset=self._reset_pl_look,
        )
        p1_lay.addWidget(self.c_pl_lk)
        p1_lay.addStretch(1)
        self.inspector_stack.addWidget(p1_scroll)

        # ---------------- TAB 2: SETTINGS (ENGINES & TOOLS) ----------------
        p2_scroll, p2_lay = self._make_inspector_scroll()

        c_en = CardFrame()
        le = QGridLayout(c_en)
        self._configure_grid(le)
        self.t_eng = QLabel()
        self.t_eng.setObjectName("CardTitle")
        le.addWidget(self.t_eng, 0, 0, 1, 2)

        self.lbl_advisor_banner = QLabel()
        self.lbl_advisor_banner.setObjectName("PlanBanner")
        self.lbl_advisor_banner.setWordWrap(True)
        self.lbl_advisor_banner.setMinimumWidth(0)
        self.lbl_advisor_banner.setMinimumHeight(85)
        le.addWidget(self.lbl_advisor_banner, 1, 0, 1, 2)

        self.l_pipeline = make_wrap_label()
        self.cmb_pipeline = make_compact_combo(230)
        for code in ("auto", "zero_disk", "vspipe", "ncnn"):
            self.cmb_pipeline.addItem(code, code)
        self.cmb_pipeline.currentIndexChanged.connect(self._update_estimates)
        le.addWidget(self.l_pipeline, 2, 0)
        le.addWidget(self.cmb_pipeline, 2, 1)

        self.l_encoder = make_wrap_label()
        self.cmb_encoder = make_compact_combo(230)
        self.cmb_encoder.addItem("Auto", "auto")
        self.cmb_encoder.currentIndexChanged.connect(self._update_estimates)
        le.addWidget(self.l_encoder, 3, 0)
        le.addWidget(self.cmb_encoder, 3, 1)

        self.l_upscaler = make_wrap_label()
        self.cmb_upscaler = make_compact_combo(250)
        for code in ("auto", "ngx-vsr", "anime4k", "realesrgan", "realcugan", "off"):
            self.cmb_upscaler.addItem(code, code)
        self.cmb_upscaler.currentIndexChanged.connect(self._on_setting_changed)
        le.addWidget(self.l_upscaler, 4, 0)
        le.addWidget(self.cmb_upscaler, 4, 1)

        self.l_rife = make_wrap_label()
        self.cmb_rife = make_compact_combo(200)
        self.cmb_rife.currentIndexChanged.connect(self._update_estimates)
        le.addWidget(self.l_rife, 5, 0)
        engine_box = QVBoxLayout()
        self.lbl_interpolation = make_wrap_label()
        self.lbl_interpolation.setTextFormat(Qt.TextFormat.PlainText)
        engine_box.addWidget(self.lbl_interpolation)
        engine_box.addWidget(self.cmb_rife)
        le.addLayout(engine_box, 5, 1)

        self.l_cugan_dn = make_wrap_label()
        self.cmb_cugan_dn = make_compact_combo(180)
        for val, lbl in [(-1, "Off (-1)"), (0, "Conservative (0)"), (1, "Light (1)"), (2, "Medium (2)"), (3, "Strong (3)")]:
            self.cmb_cugan_dn.addItem(lbl, val)
        self.cmb_cugan_dn.setCurrentIndex(1)
        self.cmb_cugan_dn.currentIndexChanged.connect(self._update_estimates)
        le.addWidget(self.l_cugan_dn, 6, 0)
        le.addWidget(self.cmb_cugan_dn, 6, 1)

        self.l_gpu = make_wrap_label()
        self.cmb_gpu = make_compact_combo(290)
        self.cmb_gpu.addItem("Auto", -1)
        self.cmb_gpu.currentIndexChanged.connect(self._update_estimates)
        le.addWidget(self.l_gpu, 7, 0)
        le.addWidget(self.cmb_gpu, 7, 1)

        self.lbl_gpu_note = make_wrap_label()
        self.lbl_gpu_note.setObjectName("SubLabel")
        le.addWidget(self.lbl_gpu_note, 8, 0, 1, 2)

        self.l_tile = make_wrap_label()
        self.cmb_tile = make_compact_combo(220)
        for val in (-1, 0, 400, 200, 100):
            self.cmb_tile.addItem(str(val), val)
        self.cmb_tile.setCurrentIndex(0)
        self.cmb_tile.currentIndexChanged.connect(self._update_estimates)
        le.addWidget(self.l_tile, 9, 0)
        le.addWidget(self.cmb_tile, 9, 1)

        self.l_chunk = make_wrap_label()
        self.spin_chunk = QSpinBox()
        self.spin_chunk.setRange(0, 300)
        self.spin_chunk.setSingleStep(15)
        self.spin_chunk.setValue(0)
        self.spin_chunk.setMinimumWidth(0)
        self.spin_chunk.valueChanged.connect(self._update_estimates)
        le.addWidget(self.l_chunk, 10, 0)
        le.addWidget(self.spin_chunk, 10, 1)

        self.l_resume = make_wrap_label()
        self.sw_resume = ToggleSwitch(False)
        le.addWidget(self.l_resume, 11, 0)
        le.addWidget(self.sw_resume, 11, 1, Qt.AlignmentFlag.AlignRight)

        self.l_auto_sync = make_wrap_label()
        self.sw_auto_sync = ToggleSwitch(bool(self._hw_state.get("auto_sync_engines", True)))
        self.sw_auto_sync.toggled.connect(self._on_auto_sync_toggled)
        le.addWidget(self.l_auto_sync, 12, 0)
        le.addWidget(self.sw_auto_sync, 12, 1, Qt.AlignmentFlag.AlignRight)
        p2_lay.addWidget(c_en)

        c_pa = CardFrame()
        lp = QVBoxLayout(c_pa)
        lp.setContentsMargins(12, 12, 12, 12)
        lp.setSpacing(7)
        self.t_paths = QLabel()
        self.t_paths.setObjectName("CardTitle")
        lp.addWidget(self.t_paths)

        self.l_out_dir = QLabel()
        lp.addWidget(self.l_out_dir)
        orow = QHBoxLayout()
        orow.setSpacing(6)
        self.edit_out, self.btn_out = QLineEdit(), QPushButton()
        self.edit_out.setMinimumWidth(0)
        self.btn_out.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_out.clicked.connect(lambda: self._pick_dir(self.edit_out))
        orow.addWidget(self.edit_out, 1)
        orow.addWidget(self.btn_out)
        lp.addLayout(orow)

        self.l_work_dir = QLabel()
        lp.addWidget(self.l_work_dir)
        wrow = QHBoxLayout()
        wrow.setSpacing(6)
        self.edit_work, self.btn_work = QLineEdit(), QPushButton()
        self.edit_work.setMinimumWidth(0)
        self.btn_work.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_work.clicked.connect(lambda: self._pick_dir(self.edit_work))
        wrow.addWidget(self.edit_work, 1)
        wrow.addWidget(self.btn_work)
        lp.addLayout(wrow)

        urow = QHBoxLayout()
        urow.setSpacing(6)
        self.btn_install, self.btn_open_bin = QPushButton(), QPushButton()
        self.btn_install.setMinimumWidth(0)
        self.btn_open_bin.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_install.clicked.connect(lambda _chk=False: self._run_installer(auto_triggered=False))
        self.btn_open_bin.clicked.connect(self._open_bin_dir)
        urow.addWidget(self.btn_install, 1)
        urow.addWidget(self.btn_open_bin)
        lp.addLayout(urow)

        self.btn_bfrc_guide = QPushButton()
        self.btn_bfrc_guide.setMinimumWidth(0)
        self.btn_bfrc_guide.clicked.connect(lambda _chk=False: self._show_bfrc_guide())
        lp.addWidget(self.btn_bfrc_guide)

        trow = QHBoxLayout()
        trow.setSpacing(6)
        self.btn_rescan = QPushButton()
        self.btn_clean_temp = QPushButton()
        self.btn_rescan.setMinimumWidth(0)
        self.btn_clean_temp.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_rescan.clicked.connect(self._start_hw_probe)
        self.btn_clean_temp.clicked.connect(self._clean_temp_now)
        trow.addWidget(self.btn_rescan, 1)
        trow.addWidget(self.btn_clean_temp)
        lp.addLayout(trow)

        prow = QHBoxLayout()
        prow.setSpacing(6)
        self.btn_reg_player = QPushButton()
        self.btn_unreg_player = QPushButton()
        self.btn_reg_player.setMinimumWidth(0)
        self.btn_unreg_player.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_reg_player.clicked.connect(self._register_player)
        self.btn_unreg_player.clicked.connect(self._unregister_player)
        prow.addWidget(self.btn_reg_player, 1)
        prow.addWidget(self.btn_unreg_player)
        lp.addLayout(prow)

        p2_lay.addWidget(c_pa)
        p2_lay.addStretch(1)
        self.inspector_stack.addWidget(p2_scroll)

        # Keep Player Look Filter card unlocked even while encoding
        self._lockable_cards = [c_out, c_sz, self.c_enc_lk, c_en, c_pa]

        right_outer.addWidget(self.inspector_stack, 1)

        self.btn_start = QPushButton()
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.clicked.connect(self._toggle_start)
        right_outer.addWidget(self.btn_start)

        self.splitter.addWidget(right_w)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        right_init = max(395, min(455, int(init_w * 0.37)))
        self.splitter.setSizes([max(400, init_w - right_init - 36), right_init])
        outer.addWidget(self.splitter, 1)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._auto_balance_columns()

    def _auto_balance_columns(self) -> None:
        vw = self.table.viewport().width()
        if vw <= 100:
            return
        fixed_cols = {1: 162, 2: 162, 3: 92, 4: 112}
        # Shrink the fixed columns on narrow windows so Status never clips off.
        avail = vw - 170 - 2
        used = sum(fixed_cols.values())
        if avail < used:
            scale = max(0.55, avail / used)
            fixed_cols = {c: max(64, int(w * scale)) for c, w in fixed_cols.items()}
            used = sum(fixed_cols.values())
        file_w = max(140, vw - used - 2)
        self.table.setColumnWidth(0, file_w)
        for col, w in fixed_cols.items():
            self.table.setColumnWidth(col, w)
        self.table_overlay.reposition()

    def _make_inline_progress_widget(self, pct: int, label: str, tip: str) -> QWidget:
        wrap = QWidget()
        wrap.setStyleSheet("background: transparent;")
        wrap.setToolTip(tip)
        lay = QHBoxLayout(wrap)
        lay.setContentsMargins(5, 5, 5, 5)
        bar = RoundedProgressBar()
        bar.setObjectName("CellProgBar")
        bar.setRange(0, 100)
        bar.setValue(max(0, min(100, pct)))
        bar.setFormat(label)
        bar.setTextVisible(True)
        bar.setFixedHeight(20)
        bar.setToolTip(tip)
        lay.addWidget(bar)
        return wrap

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        self.prog_bar.setValue(pct)
        self.lbl_prog.setText(msg)
        self._running_pct = max(0, min(100, pct))
        m_chunk = re.search(r"(?:Chunk|청크)\s+(\d+/\d+)", msg)
        if m_chunk:
            self._running_label = f"{m_chunk.group(1)} · {self._running_pct}%"
        else:
            self._running_label = f"{self._running_pct}%"

        if self.worker and self.worker.isRunning():
            uid = self.worker.current_running_uid()
            if uid and uid in self.queue_uids:
                row = self.queue_uids.index(uid)
                cw = self.table.cellWidget(row, 4)
                if cw is not None:
                    bar = cw.findChild(QProgressBar, "CellProgBar")
                    if bar is not None:
                        bar.setValue(self._running_pct)
                        bar.setFormat(self._running_label)

    def _on_auto_sync_toggled(self, checked: bool) -> None:
        self._hw_state["auto_sync_engines"] = bool(checked)
        save_hw_state(self._hw_state)

    def _on_rows_reordered(self, src_row: int, dst_row: int) -> None:
        if self._lock_reason in {"installing", "calibrating"}:
            return
        if not (0 <= src_row < len(self.queue) and 0 <= dst_row < len(self.queue)):
            return
        for lst in (self.queue, self.queue_uids, self.status_states, self.status_notes):
            item = lst.pop(src_row)
            lst.insert(dst_row, item)
        if self.worker and self.worker.isRunning():
            self.worker.reorder_pending(list(self.queue_uids))
            self._log(f"[Queue] Reordered row {src_row + 1} -> {dst_row + 1} (applied to pending items).")
        self._update_estimates()
        self.table.selectRow(dst_row)

    def _prompt_chunk_action(self, is_exit: bool) -> Optional[bool]:
        chunk_mb = measure_reusable_chunks_mb(self.edit_work.text())
        size_str = fmt_size_mb(chunk_mb) if chunk_mb > 0.05 else "0 MB"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        if is_exit:
            box.setWindowTitle(self._tr("msg_exit_title"))
            box.setText(self._tr("msg_exit_body").format(size=size_str))
            btn_keep = box.addButton(self._tr("btn_keep_chunks_exit"), QMessageBox.ButtonRole.AcceptRole)
            btn_del = box.addButton(self._tr("btn_del_chunks_exit"), QMessageBox.ButtonRole.DestructiveRole)
        else:
            box.setWindowTitle(self._tr("msg_stop_title"))
            box.setText(self._tr("msg_stop_body").format(size=size_str))
            btn_keep = box.addButton(self._tr("btn_keep_chunks_stop"), QMessageBox.ButtonRole.AcceptRole)
            btn_del = box.addButton(self._tr("btn_del_chunks_stop"), QMessageBox.ButtonRole.DestructiveRole)
        btn_cont = box.addButton(self._tr("btn_continue_work"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_cont)
        box.exec()
        clicked = box.clickedButton()
        if clicked == btn_keep:
            return True
        if clicked == btn_del:
            return False
        return None

    def _display_hz(self) -> float:
        screen = self.screen()
        return (screen.refreshRate() if screen else 0) or 60.0

    def _play_selected(self) -> None:
        if self._lock_reason == "installing":
            return
        if not self.queue:
            QMessageBox.information(self, self._tr("app_title"), self._tr("msg_no_files"))
            return
        info = self._active_ref_info()
        self._start_player(info)

    def _start_player(self, info):
        if self._launch_thread and self._launch_thread.isRunning():
            return
        msg = ("재생 준비 중 · 영상과 처리 속도 확인 중입니다. 첫 엔진 준비에는 몇 분 걸릴 수 있습니다."
               if self.lang == "ko" else "Preparing playback · First engine setup may take several minutes.")
        self.lbl_player_banner.setText(msg)
        self._log(f"[Player] {msg}")
        worker = self._launch_thread = PlayerLaunch(self)
        worker.args = info, self.hw, replace(self._effective_settings()), self._display_hz()
        worker.result.connect(self._player_result)
        worker.start()

    def _player_result(self, ok, msg):
        if not ok:
            self.lbl_player_banner.setText(msg)
            if msg == "mpv_missing":
                QMessageBox.warning(self, self._tr("app_title"), self._tr("msg_no_mpv"))
            else:
                QMessageBox.warning(self, self._tr("app_title"), msg)
            return
        self._log(f"[Player] {msg}")
        self.lbl_player_banner.setText(msg)

    def _register_player(self) -> None:
        ok, msg = register_windows_file_associations()
        if ok:
            self._log("[Shell] Registered CelScale as Windows video player (HKCU).")
            QMessageBox.information(self, self._tr("app_title"), self._tr("msg_reg_ok"))
        else:
            QMessageBox.warning(self, self._tr("app_title"), msg)

    def _unregister_player(self) -> None:
        ok, msg = unregister_windows_file_associations()
        if ok:
            self._log("[Shell] Removed CelScale Windows video file associations.")
            QMessageBox.information(self, self._tr("app_title"), self._tr("msg_unreg_ok"))
        else:
            QMessageBox.warning(self, self._tr("app_title"), msg)

    def _apply_look_preset_to_card(self, lk_widgets: dict, include_denoise: bool) -> None:
        code = str(lk_widgets["cmb_preset"].currentData())
        presets = {
            "off": ("off", "off", 0.0, 0.0, 1.00, 1.00, 1.00),
            "anime": ("off", "cas", 0.28, 0.0, 1.04, 1.08, 1.00),
            "vivid": ("off", "cas", 0.35, 0.01, 1.08, 1.18, 0.96),
            "cinema": ("off", "cas", 0.18, 0.0, 1.06, 1.06, 1.03),
            "clean": ("light", "cas", 0.22, 0.0, 1.03, 1.04, 1.00),
        }
        dn, sh, sa, br, ct, sat, gm = presets.get(code, presets["off"])
        widgets = [
            lk_widgets["cmb_sh"], lk_widgets["sp_sa"],
            lk_widgets["sp_br"], lk_widgets["sp_ct"], lk_widgets["sp_sat"], lk_widgets["sp_gm"],
        ]
        if include_denoise:
            widgets.append(lk_widgets["cmb_dn"])
        for w in widgets:
            w.blockSignals(True)
        if include_denoise:
            lk_widgets["cmb_dn"].setCurrentIndex(lk_widgets["cmb_dn"].findData(dn))
        lk_widgets["cmb_sh"].setCurrentIndex(lk_widgets["cmb_sh"].findData(sh))
        lk_widgets["sp_sa"].setValue(sa)
        lk_widgets["sp_br"].setValue(br)
        lk_widgets["sp_ct"].setValue(ct)
        lk_widgets["sp_sat"].setValue(sat)
        lk_widgets["sp_gm"].setValue(gm)
        for w in widgets:
            w.blockSignals(False)
        self._on_setting_changed()

    def _apply_enc_look_preset(self) -> None:
        self._apply_look_preset_to_card(self.enc_lk, include_denoise=True)

    def _reset_enc_look(self) -> None:
        self.enc_lk["sw_temporal"].setChecked(False)
        self.enc_lk["cmb_preset"].setCurrentIndex(0)
        self._apply_enc_look_preset()

    def _apply_pl_look_preset(self) -> None:
        self._apply_look_preset_to_card(self.pl_lk, include_denoise=False)

    def _reset_pl_look(self) -> None:
        self.pl_lk["sw_temporal"].setChecked(False)
        self.pl_lk["cmb_preset"].setCurrentIndex(0)
        self._apply_pl_look_preset()

    def _temporal_preview(self, info, s, ts, scan, alternate=False):
        ep = self.hw.engines
        gpu = s.gpu_id if s.gpu_id >= 0 else self.hw.best_gpu_index
        provider = next(vs_providers(self.hw, gpu, APP_DIR), None)
        if not ep.vspipe or not provider:
            raise RuntimeError("VapourSynth / RIFE 엔진이 필요합니다." if self.lang == "ko"
                               else "A VapourSynth / RIFE engine is required.")
        label, backend = provider
        if alternate:
            from celscale_adaptive import engine_cache
            backend = backend.replace(repr(str(engine_cache(APP_DIR))),repr(str(engine_cache(APP_DIR,True))))
        fps = max(1, info.fps)
        with tempfile.TemporaryDirectory(prefix="cs_compare_") as tmp:
            folder = Path(tmp)
            script, pair, err = folder/"preview.vpy", folder/"pair.y4m", folder/"preview.log"
            script.write_text(source_script(ep, info.path, backend, VS_RIFE_VERSION,
                                            (round(ts*fps), scan),restore=s.dpir), encoding="utf8")
            title = f"{self._tr('temporal')} · RIFE {VS_RIFE_VERSION} {label}"
            wait = QProgressDialog(title, "취소" if self.lang=="ko" else "Cancel", 0, 0, self)
            wait.setMinimumDuration(0)
            timer = QTimer(wait)
            with err.open("wb") as log, subprocess.Popen(
                    [str(ep.vspipe), "-c", "y4m", str(script), str(pair)],
                    stderr=log, stdout=subprocess.DEVNULL, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
                timer.timeout.connect(lambda: wait.accept() if proc.poll() is not None else None)
                timer.start(80)
                try:
                    accepted = wait.exec()
                finally:
                    timer.stop()
                    wait.deleteLater()
                    if proc.poll() is None:
                        proc.kill()
                if not accepted:
                    return
            report = err.read_text(encoding="utf8", errors="replace")
            match = re.search(r"CS_PREVIEW (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)", report)
            if proc.returncode or not match:
                if not alternate and label=="TensorRT" and "is not writable" in report:
                    return self._temporal_preview(info,s,ts,scan,True)
                raise RuntimeError(report[-850:] or "VSPipe preview failed")
            n, area, total, changed, pixels, mode = map(int, match.groups())
            rc, msg = run_cmd([str(ep.ffmpeg), "-v", "error", "-i", str(pair), "-frames:v", "2",
                               str(folder/"view%d.png")], timeout=20)
            pics = [QPixmap(str(folder/f"view{i}.png")) for i in (1,2)]
            if rc or any(pic.isNull() for pic in pics):
                raise RuntimeError(msg or "Preview failed")
            metrics = (f"격자 후보 {100*area/total:.2f}% · 밝기 변화 {100*changed/pixels:.3f}%"
                       if self.lang=="ko" else f"Grid candidate {100*area/total:.2f}% · Luma changed {100*changed/pixels:.3f}%")
            modes = (["", "원본 유지", "앞뒤 프레임 추정", "주변도 가려져 제한적 완화"] if self.lang=="ko"
                     else ["", "Unchanged", "Temporal estimate", "Limited · nearby frames obscured"])
            return pics, f"{n/fps:.3f}s · {modes[mode]} · {metrics}"

    def _open_preview(self, scope: str = "encode") -> None:
        if self._lock_reason == "installing":
            return
        if not self.queue:
            QMessageBox.information(self, self._tr("app_title"), self._tr("msg_no_files"))
            return
        if not self.hw.engines.ffmpeg:
            QMessageBox.warning(self, self._tr("app_title"), self._tr("msg_no_ffmpeg"))
            return
        info = self._active_ref_info()
        s = self._effective_settings()
        out_w, out_h = compute_output_dims(info.width, info.height, s)
        lk = self.enc_lk if scope == "encode" else self.pl_lk
        ko = self.lang == "ko"
        ai = lk["sw_temporal"].isChecked()
        dlg = PreviewDialog(QPixmap(), QPixmap(), self._tr("prev_title"), self._tr("before"),
                            self._tr("after"), self.dark_mode, ASSETS_DIR, self)
        dlg.btn_side.setText(self._tr("side"))
        dlg.btn_orig.setChecked(True)
        bar = QHBoxLayout()
        slider = QSlider(Qt.Orientation.Horizontal)
        fps = max(1,info.fps)
        slider.setRange(0,max(0,round(info.duration*fps)-1))
        slider.setPageStep(round(5*fps))
        clock = QLabel()
        status = QLabel()
        status.setWordWrap(True)
        compare = QPushButton("이 장면 비교" if ko else "Compare this frame")
        prev = QPushButton("−1")
        nxt = QPushButton("+1")
        prev.clicked.connect(lambda: slider.setValue(slider.value()-1))
        nxt.clicked.connect(lambda: slider.setValue(slider.value()+1))
        for widget in (prev,slider,nxt,clock,compare):
            bar.addWidget(widget,1 if widget is slider else 0)
        dlg.layout().addWidget(status)
        dlg.layout().addLayout(bar)
        timer = QTimer(dlg)
        timer.setSingleShot(True)
        proc = QProcess(dlg)
        ff = str(self.hw.engines.ffmpeg)
        def stop():
            timer.stop()
            if proc.state()!=QProcess.ProcessState.NotRunning:
                proc.kill()
                proc.waitForFinished(1500)
        def seek():
            stop()
            clock.setText(f"{slider.value()/fps:.3f} / {info.duration:.2f} s")
            dlg.btn_orig.setChecked(True)
            dlg.btn_side.setEnabled(False)
            dlg.btn_filt.setEnabled(False)
            dlg.orig_pm = QPixmap()
            dlg.filt_pm = QPixmap()
            dlg.lbl_right.hide()
            dlg.lbl_left.clear()
            status.setText(("슬라이더로 장면을 고른 뒤 비교하세요. " if ko else "Choose a frame and compare. ")+
                           (self._tr("temporal") if ai else self._tr("prev_filt")))
            timer.start(140)
        def fetch():
            proc.readAllStandardOutput()
            proc.start(ff,["-v","error","-ss",f"{slider.value()/fps:.7f}","-i",str(info.path),
                           "-frames:v","1","-vf","scale=min(1440\\,iw):-2","-f","image2pipe","-vcodec","png","-"])
        def loaded(code):
            if code==0:
                pm=QPixmap()
                if pm.loadFromData(proc.readAllStandardOutput()):
                    dlg.orig_pm=pm
                    dlg._render()
        def render():
            stop()
            ts=slider.value()/fps
            try:
                if ai:
                    result=self._temporal_preview(info,replace(s,dpir=scope=="encode" and s.dpir),ts,False)
                    if not result:
                        return
                    pics,note=result
                    if scope=="encode" and s.dpir:
                        note += " · DRUNet"
                    note += " · AI 효과만 표시" if ko else " · AI only"
                else:
                    pics=[]
                    filters=[f"scale={out_w}:{out_h}:flags=lanczos",build_full_vf(out_w,out_h,s,self.hw.engines,scope=scope)]
                    with tempfile.TemporaryDirectory() as folder:
                        for i,vf in enumerate(filters):
                            path=str(Path(folder)/f"{i}.png")
                            rc,msg=run_cmd([ff,"-v","error","-ss",f"{ts:.7f}","-i",str(info.path),
                                            "-frames:v","1","-vf",vf,path],timeout=20)
                            if rc or QPixmap(path).isNull():
                                raise RuntimeError(msg[-400:])
                            pics.append(QPixmap(path))
                    same=pics[0].toImage()==pics[1].toImage()
                    note=("변화 없음" if ko else "No change") if same else self._tr("prev_filt")
                dlg.orig_pm,dlg.filt_pm=pics
                dlg.btn_side.setEnabled(True)
                dlg.btn_filt.setEnabled(True)
                dlg.btn_side.setChecked(True)
                status.setText(("왼쪽 원본 · 오른쪽 적용 후   " if ko else "Left original · Right processed   ")+note)
                dlg._render()
            except Exception as exc:
                QMessageBox.warning(dlg,dlg.windowTitle(),str(exc))
        timer.timeout.connect(fetch)
        proc.finished.connect(loaded)
        slider.valueChanged.connect(seek)
        compare.clicked.connect(render)
        seek()
        dlg.exec()
        stop()
        dlg.deleteLater()

    def _configure_target_spin(self, unit: str) -> None:
        # Range/step/decimals per unit: step 50 is right for MB and absurd
        # for GB (one click = +50GB) or %.
        cfg = {"MB": (0.1, 50000.0, 50.0, 2), "GB": (0.1, 50.0, 0.1, 2), "%": (1.0, 100.0, 5.0, 1)}
        lo, hi, step, dec = cfg.get(unit, cfg["MB"])
        self.spin_target.setDecimals(dec)
        self.spin_target.setRange(lo, hi)
        self.spin_target.setSingleStep(step)

    def _on_target_unit_changed(self) -> None:
        new_unit = self.cmb_unit.currentText()
        old_unit = self._target_unit
        if new_unit == old_unit:
            self._update_estimates()
            return
        # Convert through MB (core uses 1GB = 1024MB); % needs the
        # reference file size, else fall back to a sane default.
        ref = self._active_ref_info()
        ref_mb = ref.file_size_bytes / (1024.0 * 1024.0) if ref.file_size_bytes else 0.0
        val = self.spin_target.value()
        if old_unit == "GB":
            mb = val * 1024.0
        elif old_unit == "%":
            mb = ref_mb * val / 100.0 if ref_mb > 0 else 750.0
        else:
            mb = val
        if new_unit == "GB":
            new_val = mb / 1024.0
        elif new_unit == "%":
            new_val = mb / ref_mb * 100.0 if ref_mb > 0 else 50.0
        else:
            new_val = mb
        self._target_unit = new_unit
        self.spin_target.blockSignals(True)
        self._configure_target_spin(new_unit)
        self.spin_target.setValue(new_val)
        self.spin_target.blockSignals(False)
        self._update_estimates()

    def _apply_size_preset(self, val: float, unit: str) -> None:
        self.cmb_unit.blockSignals(True)
        self.spin_target.blockSignals(True)
        self.cmb_unit.setCurrentText(unit)
        self._target_unit = unit
        self._configure_target_spin(unit)
        self.spin_target.setValue(val)
        self.cmb_unit.blockSignals(False)
        self.spin_target.blockSignals(False)
        self._update_estimates()

    def _apply_theme(self) -> None:
        # Liquid Glass tokens live in build_qss; only state-specific extras here.
        if self.dark_mode:
            extra_qss = """
                QLabel#LockBanner {
                    background: rgba(255, 159, 10, 0.16); color: #FFD60A;
                    border: 1px solid rgba(255, 159, 10, 0.42); border-radius: 14px;
                    padding: 7px 11px; font-size: 11px; font-weight: 600;
                }
                QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {
                    color: #636366; background: rgba(255,255,255,0.04); border-color: rgba(255,255,255,0.08);
                }
                QPushButton#SegBtn:disabled { color: #636366; }
                QPushButton#SegBtn:checked:disabled { background: rgba(255,255,255,0.10); color: #8E8E93; }
                QLabel:disabled { color: #7C7C82; }
            """
        else:
            extra_qss = """
                QLabel#LockBanner {
                    background: rgba(255, 149, 0, 0.12); color: #B25000;
                    border: 1px solid rgba(255, 149, 0, 0.38); border-radius: 14px;
                    padding: 7px 11px; font-size: 11px; font-weight: 600;
                }
                QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {
                    color: #9A9AA0; background: rgba(255,255,255,0.35); border-color: rgba(60,60,67,0.10);
                }
                QPushButton#SegBtn:disabled { color: #A1A1A6; }
                QPushButton#SegBtn:checked:disabled { background: rgba(255,255,255,0.55); color: #8E8E93; }
                QLabel:disabled { color: #8E8E93; }
            """
        self.setStyleSheet(build_qss(self.dark_mode, ASSETS_DIR) + extra_qss)
        set_all_apple_scrollbars_dark(self.dark_mode)
        self.btn_theme.setText("Light" if self.dark_mode else "Dark")

    def _toggle_theme(self) -> None:
        self.dark_mode = not self.dark_mode
        self._apply_theme()

    def _set_lang(self, lang: str) -> None:
        self.lang = lang
        self._retranslate()
        self._update_estimates()

    def _refresh_upscaler_labels(self) -> None:
        t, ep = self._tr, self.hw.engines
        working = set(self.hw.working_encoders)
        has_a4k = (
            ((ep.nvencc_has_anime4k or ep.nvencc_anime_shader) and "nvencc" in working)
            or (ep.qsvenc_has_anime4k and "qsvenc" in working)
            or (ep.vceenc_has_anime4k and "vceenc" in working)
        )
        labels = {
            "auto": t("up_auto"),
            "ngx-vsr": t("up_vsr") + ("" if (ep.nvencc_has_vsr and "nvencc" in working) else f" {t('not_installed')}"),
            "anime4k": t("up_anime4k") + ("" if has_a4k else f" {t('not_installed')}"),
            "realesrgan": t("up_esrgan") + ("" if ep.realesrgan or "realesrgan" in ep.vs_upscalers else f" {t('not_installed')}"),
            "realcugan": t("up_cugan") + ("" if ep.realcugan or "realcugan" in ep.vs_upscalers else f" {t('not_installed')}"),
            "off": t("up_off"),
        }
        for i in range(self.cmb_upscaler.count()):
            self.cmb_upscaler.setItemText(i, labels[self.cmb_upscaler.itemData(i)])

    def _retranslate_look_card(self, title_attr: str, lk_widgets: dict, title_key: str) -> None:
        t = self._tr
        getattr(self, title_attr).setText(t(title_key))
        lk_widgets["l_preset"].setText(t("lbl_look_preset"))
        lp_map = {"auto": t("chunk_auto"), "off": t("look_off"), "anime": t("look_anime"), "vivid": t("look_vivid"), "cinema": t("look_cinema"), "clean": t("look_clean")}
        cmb_p = lk_widgets["cmb_preset"]
        for i in range(cmb_p.count()):
            cmb_p.setItemText(i, lp_map[cmb_p.itemData(i)])
        lk_widgets["l_dn"].setText(t("lbl_denoise"))
        dn_map = {"off": t("dn_off"), "light": t("dn_light"), "med": t("dn_med")}
        cmb_d = lk_widgets["cmb_dn"]
        for i in range(cmb_d.count()):
            cmb_d.setItemText(i, dn_map[cmb_d.itemData(i)])
        lk_widgets["l_sh"].setText(t("lbl_sharpen_mode"))
        sh_map = {"off": t("sh_off"), "cas": t("sh_cas"), "unsharp": t("sh_unsharp")}
        cmb_s = lk_widgets["cmb_sh"]
        for i in range(cmb_s.count()):
            cmb_s.setItemText(i, sh_map[cmb_s.itemData(i)])
        lk_widgets["l_sa"].setText(t("lbl_sharpen_amt"))
        lk_widgets["l_br"].setText(t("lbl_brightness"))
        lk_widgets["l_ct"].setText(t("lbl_contrast"))
        lk_widgets["l_sat"].setText(t("lbl_saturation"))
        lk_widgets["l_gm"].setText(t("lbl_gamma"))
        lk_widgets["l_temporal"].setText(t("temporal"))
        lk_widgets["l_dpir"].setText("DRUNet 블록 노이즈 복원" if self.lang=="ko" else "DRUNet deblocking")
        lk_widgets["l_sub"].setText("자막 제거 + AI 교정" if self.lang=="ko" else "Remove subtitles + AI fix")
        lk_widgets["l_sublang"].setText("자막 언어" if self.lang=="ko" else "Subtitle language")
        lk_widgets["l_subtr"].setText("번역" if self.lang=="ko" else "Translate to")
        for key in ("l_sub", "sw_sub"):
            lk_widgets[key].setToolTip(
                "번인 자막을 OCR로 읽어 SRT로 만들고 영상에서 지웁니다. 부품·모델·Ollama는 자동 설치됩니다."
                if self.lang=="ko" else
                "OCR burned-in subtitles to SRT and erase them. Components auto-install.")
        for key in ("sw_dpir","l_dpir"):
            lk_widgets[key].setToolTip("원본의 격자 후보 영역에 AI 복원을 추가합니다. 처리 시간이 늘며 원본 세부 묘사를 보장하지 않습니다." if self.lang=="ko" else "Apply extra restoration to suspected blocks before interpolation. Slower. Lost details cannot be verified.")
        lk_widgets["hint"].setText(("AI는 앞뒤 장면을 참고하며 계속 가려진 부분은 복원할 수 없습니다." if self.lang=="ko" else "AI uses nearby frames. Details hidden throughout cannot be recovered."))
        for key in ("l_temporal", "sw_temporal"):
            lk_widgets[key].setToolTip(t("temporal_tip"))
        lk_widgets["btn_prev"].setText(t("btn_preview"))
        lk_widgets["btn_rst"].setText(t("btn_reset_look"))

    def _retranslate(self) -> None:
        t = self._tr
        self.setWindowTitle(f"CelScale v{APP_VERSION_FULL} — {t('app_sub')}")
        self.lbl_sub.setText(t("app_sub"))
        self.tab_btns["enc"].setText(t("tab_encode"))
        self.tab_btns["play"].setText(t("tab_player"))
        self.tab_btns["set"].setText(t("tab_settings"))
        if self._lock_reason:
            self.lbl_lock_banner.setText(t(f"lock_{self._lock_reason}"))
        self.lbl_drop_title.setText(t("drop_title"))
        self.lbl_drop_sub.setText(t("drop_sub"))
        self.btn_add_files.setText(t("add_files"))
        self.btn_add_folder.setText(t("add_folder"))
        self.btn_play_sel.setText(t("play_selected"))
        self.btn_remove.setText(t("remove"))
        self.btn_clear.setText(t("clear"))
        self.btn_fit.setText(t("fit_cols"))
        self.table.setHorizontalHeaderLabels([t("col_file"), t("col_src"), t("col_target"), t("col_est"), t("col_status")])

        self.t_out.setText(t("sec_output"))
        self.l_content.setText(t("lbl_content"))
        self.content_btns["auto"].setText(t("chunk_auto"))
        self.content_btns["anime"].setText(t("opt_anime"))
        self.content_btns["live"].setText(t("opt_live"))
        self.l_strategy.setText(t("lbl_strategy"))
        s_map = {"auto": t("strat_auto"), "fast_hw": t("strat_fast"), "quality_ai": t("strat_quality"), "max_comp": t("strat_max")}
        for i in range(self.cmb_strategy.count()):
            self.cmb_strategy.setItemText(i, s_map[self.cmb_strategy.itemData(i)])
        self.l_res.setText(t("lbl_res"))
        r_map = {"1080p": "1080p (FHD)", "1440p": "1440p (QHD)", "4K": "4K (UHD)", "2x": t("res_2x"), "source": t("res_source"), "custom": t("res_custom")}
        for i in range(self.cmb_res.count()):
            self.cmb_res.setItemText(i, r_map[self.cmb_res.itemData(i)])
        self.l_fps.setText(t("lbl_fps"))
        f_map = {"48": t("fps_48"), "2x": t("fps_2x"), "60": t("fps_60"), "off": t("fps_off"), "custom": t("fps_custom")}
        for i in range(self.cmb_fps.count()):
            self.cmb_fps.setItemText(i, f_map[self.cmb_fps.itemData(i)])
        self.l_container.setText(t("lbl_container"))

        self.t_size.setText(t("sec_size"))
        self.mode_btns["auto"].setText(t("mode_auto"))
        self.mode_btns["target"].setText(t("mode_target"))
        self.mode_btns["cq"].setText(t("mode_cq"))
        self.l_target.setText(t("lbl_target_size"))
        self.l_action_safe.setText(t("lbl_action_safe"))
        self.l_vmaf_auto.setText(t("lbl_vmaf_auto"))
        self.l_vmaf_target.setText(t("lbl_vmaf_target"))
        self.l_cq.setText(t("lbl_cq"))
        self.l_codec.setText(t("lbl_codec"))
        self.cmb_codec.setItemText(0, t("codec_auto"))
        self.l_10bit.setText(t("lbl_10bit"))
        cal_running = self.calibrator is not None and self.calibrator.isRunning()
        self.btn_measure.setText(t("btn_measuring") if cal_running else t("btn_measure"))

        self.t_player.setText(t("sec_player"))
        self.l_player_content.setText(t("lbl_player_content"))
        self.player_content_btns["auto"].setText(t("chunk_auto"))
        self.player_content_btns["anime"].setText(t("opt_anime"))
        self.player_content_btns["live"].setText(t("opt_live"))
        self.l_player_mode.setText(t("lbl_player_mode"))
        pm_map = {"auto": t("pm_auto"), "both": t("pm_both"), "upscale_only": t("pm_up"), "interp_only": t("pm_interp"), "lightweight": t("pm_light")}
        for i in range(self.cmb_player_mode.count()):
            self.cmb_player_mode.setItemText(i, pm_map[self.cmb_player_mode.itemData(i)])
        self.btn_play_now.setText(t("btn_play_now"))
        self.t_shortcuts.setText(t("sec_shortcuts"))
        self.lbl_shortcuts.setText(t("shortcuts_html"))

        self._retranslate_look_card("t_enc_look", self.enc_lk, "sec_enc_look")
        self._retranslate_look_card("t_pl_look", self.pl_lk, "sec_pl_look")

        self.t_eng.setText(t("sec_engine"))
        self.l_pipeline.setText(t("lbl_pipeline"))
        p_map = {"auto": t("pipe_auto"), "zero_disk": t("pipe_zero_disk"), "vspipe": t("pipe_vspipe"), "ncnn": t("pipe_ncnn")}
        for i in range(self.cmb_pipeline.count()):
            self.cmb_pipeline.setItemText(i, p_map[self.cmb_pipeline.itemData(i)])
        self.l_encoder.setText(t("lbl_encoder"))
        self.cmb_encoder.setItemText(0, t("enc_auto"))
        self.l_upscaler.setText(t("lbl_upscaler"))
        self._refresh_upscaler_labels()
        self.l_rife.setText(t("lbl_interpolation"))
        self.l_cugan_dn.setText(t("lbl_cugan_dn"))
        self.l_gpu.setText(t("lbl_gpu"))
        if self.cmb_gpu.count() > 0:
            self.cmb_gpu.setItemText(0, t("gpu_auto"))
        self.lbl_gpu_note.setText(t("gpu_note_vulkan") if self.hw.vulkan_order_verified else t("gpu_note_wmi"))
        self.l_tile.setText(t("lbl_tile"))
        tl_map = {-1: t("tile_auto_vram"), 0: t("tile_0"), 400: t("tile_400"), 200: t("tile_200"), 100: t("tile_100")}
        for i in range(self.cmb_tile.count()):
            self.cmb_tile.setItemText(i, tl_map[self.cmb_tile.itemData(i)])
        self.l_chunk.setText(t("lbl_chunk"))
        self.spin_chunk.setSpecialValueText(t("chunk_auto"))
        self.l_resume.setText(t("lbl_resume"))
        self.l_auto_sync.setText(t("lbl_auto_sync"))

        self.t_paths.setText(t("sec_paths"))
        self.l_out_dir.setText(t("lbl_out_dir"))
        self.l_work_dir.setText(t("lbl_work_dir"))
        self.btn_out.setText(t("browse"))
        self.btn_work.setText(t("browse"))
        self.edit_out.setPlaceholderText(t("out_same_placeholder"))
        self.edit_work.setPlaceholderText(t("work_default_placeholder"))
        self.btn_install.setText(t("btn_install"))
        self.btn_open_bin.setText(t("btn_open_bin"))
        self.btn_bfrc_guide.setText(t("btn_bfrc_guide"))
        self.btn_rescan.setText(t("btn_rescan"))
        self.btn_clean_temp.setText(t("btn_clean_temp"))
        self.btn_reg_player.setText(t("btn_reg_player"))
        self.btn_unreg_player.setText(t("btn_unreg_player"))
        running = self.worker is not None and self.worker.isRunning()
        self.btn_start.setText(t("btn_stop") if running else t("btn_start"))
        self.btn_toggle_log.setText(t("btn_log_hide") if self.log_view.isVisible() else t("btn_log_show"))
        if not running and not self._is_busy() and self.prog_bar.value() == 0:
            self.lbl_prog.setText(t("lbl_idle"))
        self._refresh_hw_badge()

    def _on_content_changed(self) -> None:
        is_anime = self.content_btns["anime"].isChecked()
        # Only swap the untouched per-content default; a user-set VMAF
        # target must survive toggling Anime/Live.
        cur = self.spin_vmaf.value()
        if (is_anime and cur == 94.0) or (not is_anime and cur == 95.0):
            self.spin_vmaf.blockSignals(True)
            self.spin_vmaf.setValue(95.0 if is_anime else 94.0)
            self.spin_vmaf.blockSignals(False)
        self._update_estimates()

    def _on_setting_changed(self) -> None:
        if self.cmb_res.currentData() == "custom" and self.queue:
            if (self.spin_cw.value(), self.spin_ch.value()) == (1920, 1080):
                ref = self._active_ref_info()
                if ref.valid and (ref.width, ref.height) != (1920, 1080):
                    for sp, v in ((self.spin_cw, ref.width), (self.spin_ch, ref.height)):
                        sp.blockSignals(True)
                        sp.setValue(v + (v % 2))
                        sp.blockSignals(False)
        if self.cmb_fps.currentData() == "custom" and self.queue and self.spin_cfps.value() == 48.0:
            ref = self._active_ref_info()
            if ref.valid and ref.fps > 0 and abs(ref.fps * 2 - 48.0) > 0.01:
                self.spin_cfps.blockSignals(True)
                self.spin_cfps.setValue(min(240.0, ref.fps * 2))
                self.spin_cfps.blockSignals(False)
        self.custom_res_row.setVisible(self.cmb_res.currentData() == "custom")
        self.spin_cfps.setVisible(self.cmb_fps.currentData() == "custom")
        mode = self._get_size_mode()
        is_target, is_auto, is_cq = (mode == "target"), (mode == "auto"), (mode == "cq")
        for w in (self.l_target, self.target_row, self.presets_row, self.l_action_safe, self.sw_action_safe):
            w.setVisible(is_target)
        has_vmaf = self.hw.engines.ffmpeg_has_libvmaf
        self.l_vmaf_auto.setVisible(is_auto and has_vmaf)
        self.sw_vmaf_auto.setVisible(is_auto and has_vmaf)
        self.l_vmaf_target.setVisible(is_auto and has_vmaf and self.sw_vmaf_auto.isChecked())
        self.spin_vmaf.setVisible(is_auto and has_vmaf and self.sw_vmaf_auto.isChecked())
        self.l_cq.setVisible(is_cq)
        self.spin_cq.setVisible(is_cq)

        enc_sh_on = self.enc_lk["cmb_sh"].currentData() != "off"
        self.enc_lk["l_sa"].setVisible(enc_sh_on)
        self.enc_lk["sp_sa"].setVisible(enc_sh_on)

        pl_sh_on = self.pl_lk["cmb_sh"].currentData() != "off"
        self.pl_lk["l_sa"].setVisible(pl_sh_on)
        self.pl_lk["sp_sa"].setVisible(pl_sh_on)

        self._update_estimates()

    def _get_size_mode(self) -> str:
        for k, b in self.mode_btns.items():
            if b.isChecked():
                return k
        return "target"

    def _selected_gpu_id(self) -> int:
        val = self.cmb_gpu.currentData()
        return int(val) if val is not None else -1

    def _sync_player_live_fields(self, s: JobSettings) -> None:
        s.player_temporal = self.pl_lk["sw_temporal"].isChecked()
        s.auto_player_content = self.player_content_btns["auto"].isChecked()
        s.player_content = "live" if self.player_content_btns["live"].isChecked() else "anime"
        s.player_mode = str(self.cmb_player_mode.currentData())
        s.player_denoise_level = str(self.pl_lk["cmb_dn"].currentData())
        s.player_sharpen_mode = str(self.pl_lk["cmb_sh"].currentData())
        s.player_sharpen_amt = self.pl_lk["sp_sa"].value()
        s.player_brightness = self.pl_lk["sp_br"].value()
        s.player_contrast = self.pl_lk["sp_ct"].value()
        s.player_saturation = self.pl_lk["sp_sat"].value()
        s.player_gamma = self.pl_lk["sp_gm"].value()

    def _collect_settings(self) -> JobSettings:
        s = JobSettings(
            dpir=self.enc_lk["sw_dpir"].isChecked(),
            temporal=self.enc_lk["sw_temporal"].isChecked(),
            subtitle_remove=self.enc_lk["sw_sub"].isChecked(),
            subtitle_lang=str(self.enc_lk["cmb_sublang"].currentData()),
            subtitle_translate_to=str(self.enc_lk["cmb_subtr"].currentData()),
            auto_filters=self.enc_lk["cmb_preset"].currentData() == "auto",
            auto_content=self.content_btns["auto"].isChecked(),
            content_type="live" if self.content_btns["live"].isChecked() else "anime",
            strategy=str(self.cmb_strategy.currentData()),
            res_preset=str(self.cmb_res.currentData()),
            custom_w=self.spin_cw.value(),
            custom_h=self.spin_ch.value(),
            fps_preset=str(self.cmb_fps.currentData()),
            custom_fps=self.spin_cfps.value(),
            container="mkv" if self.cont_btns["mkv"].isChecked() else "mp4",
            size_mode=self._get_size_mode(),
            target_value=self.spin_target.value(),
            size_unit=self.cmb_unit.currentText(),
            action_safe_cq=self.sw_action_safe.isChecked(),
            vmaf_auto=self.sw_vmaf_auto.isChecked(),
            vmaf_target=self.spin_vmaf.value(),
            manual_cq=self.spin_cq.value(),
            codec=str(self.cmb_codec.currentData()),
            use_10bit=self.sw_10bit.isChecked(),
            denoise_level=str(self.enc_lk["cmb_dn"].currentData()),
            sharpen_mode=str(self.enc_lk["cmb_sh"].currentData()),
            sharpen_amt=self.enc_lk["sp_sa"].value(),
            brightness=self.enc_lk["sp_br"].value(),
            contrast=self.enc_lk["sp_ct"].value(),
            saturation=self.enc_lk["sp_sat"].value(),
            gamma=self.enc_lk["sp_gm"].value(),
            pipeline_mode=str(self.cmb_pipeline.currentData()),
            encoder_choice=str(self.cmb_encoder.currentData()),
            upscaler=str(self.cmb_upscaler.currentData()),
            rife_model=self.cmb_rife.currentText().strip(),
            cugan_denoise=int(self.cmb_cugan_dn.currentData() or 0),
            gpu_id=self._selected_gpu_id(),
            tile_size=int(self.cmb_tile.currentData()),
            chunk_sec=self.spin_chunk.value(),
            keep_resume=self.sw_resume.isChecked(),
            output_dir=self.edit_out.text().strip(),
            work_dir=self.edit_work.text().strip(),
        )
        self._sync_player_live_fields(s)
        return s

    def _effective_settings(self) -> JobSettings:
        if self._locked_settings is not None:
            self._sync_player_live_fields(self._locked_settings)
            return self._locked_settings
        return self._collect_settings()


    # --- UI settings persistence (stored inside hw_state.json) ---
    def _save_ui_settings(self) -> None:
        if self._restoring or not hasattr(self, "cmb_strategy"):
            return
        try:
            # Save machine and interface preferences, never the previous movie's grade.
            data = {
                "lang": self.lang, "dark": self.dark_mode,
                "pipeline": self.cmb_pipeline.currentData(),
                "upscaler": self.cmb_upscaler.currentData(),
                "tile": self.cmb_tile.currentData(), "chunk": self.spin_chunk.value(),
                "resume": self.sw_resume.isChecked(), "work_dir": self.edit_work.text(),
                "out_dir": self.edit_out.text(),
            }
            if self._probed:
                data.update(encoder=self.cmb_encoder.currentData(), gpu_id=self._selected_gpu_id(),
                            rife_model=self.cmb_rife.currentText())
            else:
                data.update(self._pending_restore)
            self._hw_state["ui_settings"] = data
            save_hw_state(self._hw_state)
        except (OSError, RuntimeError) as exc:
            self._log(f"[Preferences] {exc}")

    def _restore_ui_settings(self) -> None:
        data = self._hw_state.get("ui_settings", {})
        if not isinstance(data, dict):
            data = {}
        self._restoring = True
        try:
            if data.get("lang") in ("en", "ko"):
                self.lang = data["lang"]
                self.lang_btns[self.lang].setChecked(True)
            self.dark_mode = bool(data.get("dark", False))
            self._configure_target_spin("MB")
            for combo, key in ((self.cmb_pipeline, "pipeline"), (self.cmb_upscaler, "upscaler"),
                               (self.cmb_tile, "tile")):
                index = combo.findData(data.get(key))
                if index >= 0:
                    combo.setCurrentIndex(index)
            if isinstance(data.get("chunk"), int):
                self.spin_chunk.setValue(data["chunk"])
            self.sw_resume.setChecked(bool(data.get("resume", False)))
            for edit, key in ((self.edit_out, "out_dir"), (self.edit_work, "work_dir")):
                if isinstance(data.get(key), str):
                    edit.setText(data[key])
            self._pending_restore = {key: data.get(key) for key in ("encoder", "gpu_id", "rife_model")}
        finally:
            self._restoring = False

    def _settings_sig(self, s: JobSettings) -> str:
        return (
            f"{s.content_type}|{s.strategy}|{s.pipeline_mode}|{s.upscaler}|{s.res_preset}|{s.custom_w}x{s.custom_h}|"
            f"{s.fps_preset}|{s.custom_fps}|{s.size_mode}|{s.target_value}{s.size_unit}|{s.action_safe_cq}|"
            f"{s.vmaf_auto}|{s.vmaf_target}|{s.manual_cq}|{s.codec}|{s.use_10bit}|{s.encoder_choice}|"
            f"{s.mosaic}|{s.temporal}|{s.dpir}|{s.auto_content}|{s.auto_filters}|{s.denoise_level}|{s.sharpen_mode}:{s.sharpen_amt:.2f}|"
            f"{s.brightness:.2f}:{s.contrast:.2f}:{s.saturation:.2f}:{s.gamma:.2f}|"
            f"{s.container}|rife={s.rife_model}|cugan={s.cugan_denoise}|"
            f"gpu={s.gpu_id}|tile={s.tile_size}|chunk={s.chunk_sec}"
        )

    def _active_ref_info(self) -> MediaInfo:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        if rows and 0 <= rows[0] < len(self.queue):
            return self.queue[rows[0]]
        if self.queue:
            return self.queue[0]
        return MediaInfo(path=Path("sample.mkv"), width=1280, height=720, fps=23.976, duration=1440.0)

    def _start_hw_probe(self) -> None:
        if self._hw_thread is not None and self._hw_thread.isRunning():
            # Coalesce: one follow-up probe after the current one, instead
            # of parallel probes racing to overwrite self.hw/combos.
            self._probe_pending = True
            return
        if self._is_busy():
            self._probe_pending = True
            return
        self._probe_pending = False
        self.lbl_hw_badge.setText(self._tr("hw_probing"))

        class ProbeThread(QThread):
            done = Signal(object)

            def run(self_inner) -> None:
                self_inner.done.emit(probe_hardware())

        self._hw_thread = ProbeThread(self)
        self._hw_thread.done.connect(self._on_hw_probed)
        self._hw_thread.start()

    def _on_hw_probed(self, hw: HardwareInfo) -> None:
        if self._lock_reason in {"encoding", "calibrating"}:
            # Applying new HW mid-run would swap combos/cache under the
            # worker; defer until unlock (see _set_controls_locked).
            self._pending_hw = hw
            return
        self.hw = hw
        self._probed = True

        fp_info = compute_hw_fingerprint(hw)
        prev_fp = str(self._hw_state.get("hw_fingerprint") or "")
        hw_changed = bool(prev_fp and prev_fp != fp_info["hw_fingerprint"])
        prev_gpus = self._hw_state.get("gpu_names") or []

        # An incomplete probe must not reset overrides or retire a GPU.
        if fp_info["vendors"] and all(g.vendor != "unknown" for g in hw.gpus):
            previous = set(self._hw_state.get("vendors") or [])
            self._retired_vendors = previous - set(fp_info["vendors"])
            self._hw_state.update(fp_info)
        else:
            self._retired_vendors = set()
            hw_changed = False
        self._hw_state["auto_sync_engines"] = self.sw_auto_sync.isChecked()
        save_hw_state(self._hw_state)

        if hw_changed:
            self._pending_restore.clear()
            self.cmb_upscaler.setCurrentIndex(0)
            self.spin_chunk.setValue(0)
            self._auto_install_attempted = False
            self.cal_cache.clear()
            for cb in (self.cmb_pipeline, self.cmb_encoder, self.cmb_gpu, self.cmb_tile):
                cb.blockSignals(True)
            self.cmb_pipeline.setCurrentIndex(0)
            self.cmb_tile.setCurrentIndex(0)
            for cb in (self.cmb_pipeline, self.cmb_encoder, self.cmb_gpu, self.cmb_tile):
                cb.blockSignals(False)
            self.lbl_prog.setText(self._tr("msg_hw_changed"))
            self._log(
                f"[HW Change Detected] Previous GPUs: {', '.join(prev_gpus) or 'N/A'} -> "
                f"Current GPUs: {', '.join(fp_info['gpu_names']) or 'N/A'} (reset overrides & calibration cache)."
            )

        _pend_enc = self._pending_restore.pop("encoder", None)
        cur_enc = "auto" if hw_changed else (_pend_enc or self.cmb_encoder.currentData())
        self.cmb_encoder.blockSignals(True)
        self.cmb_encoder.clear()
        self.cmb_encoder.addItem(self._tr("enc_auto"), "auto")
        sa_labels = {"nvencc": "NVEncC64 (NVIDIA)", "qsvenc": "QSVEncC64 (Intel)", "vceenc": "VCEEncC64 (AMD)"}
        for e in hw.working_encoders:
            tag = " [UHQ]" if e in hw.uhq_encoders else ""
            lbl = sa_labels.get(e, f"{e}{tag}")
            self.cmb_encoder.addItem(lbl, e)
        idx = self.cmb_encoder.findData(cur_enc)
        self.cmb_encoder.setCurrentIndex(idx if idx >= 0 else 0)
        self.cmb_encoder.blockSignals(False)

        _pend_gpu = self._pending_restore.pop("gpu_id", None)
        cur_gpu = -1 if hw_changed else (_pend_gpu if isinstance(_pend_gpu, int) else self.cmb_gpu.currentData())
        self.cmb_gpu.blockSignals(True)
        self.cmb_gpu.clear()
        self.cmb_gpu.addItem(self._tr("gpu_auto"), -1)
        for g in hw.gpus:
            vram_tag = f" ({g.vram_mb // 1024}GB)" if g.vram_mb >= 1024 else ""
            self.cmb_gpu.addItem(f"[{g.index}] {g.name}{vram_tag}", g.index)
        g_idx = self.cmb_gpu.findData(cur_gpu)
        self.cmb_gpu.setCurrentIndex(g_idx if g_idx >= 0 else 0)
        self.cmb_gpu.blockSignals(False)
        self.lbl_gpu_note.setText(self._tr("gpu_note_vulkan") if hw.vulkan_order_verified else self._tr("gpu_note_wmi"))

        want_rife = self._pending_restore.pop("rife_model", None) or self.cmb_rife.currentText()
        self.cmb_rife.blockSignals(True)
        self.cmb_rife.clear()
        if hw.engines.rife_models:
            self.cmb_rife.addItems(hw.engines.rife_models)
            want_rife = None if hw_changed else want_rife
            picked = False
            for i, m in enumerate(hw.engines.rife_models):
                if want_rife and m == want_rife:
                    self.cmb_rife.setCurrentIndex(i)
                    picked = True
                    break
            if not picked:
                for i, m in enumerate(hw.engines.rife_models):
                    if "v4" in m.lower():
                        self.cmb_rife.setCurrentIndex(i)
                        break
        else:
            self.cmb_rife.addItem("(not installed)")
        self.cmb_rife.blockSignals(False)

        self._refresh_upscaler_labels()

        if hw.engines.ffprobe:
            for i, item in enumerate(self.queue):
                if not item.valid:
                    self.queue[i] = probe_media(item.path, hw.engines.ffprobe)

        self._on_setting_changed()
        ts = datetime.now().strftime("%H:%M:%S")
        ep = hw.engines
        gpu_log = ", ".join(
            f"[{g.index}] {g.name} ({g.arch_tier}, {g.vram_mb // 1024}GB)" if g.vram_mb >= 1024 else f"[{g.index}] {g.name} ({g.arch_tier})"
            for g in hw.gpus
        ) or "N/A"
        zd_caps = [
            k for k, ok in [
                ("NVEncC-FG", ep.nvencc_has_framegen),
                ("NVEncC-VSR", ep.nvencc_has_vsr),
                ("NVEncC-A4K", ep.nvencc_has_anime4k),
                ("QSVEncC", bool(ep.qsvenc)),
                ("VCEEncC", bool(ep.vceenc)),
                ("BFRC", bool(ep.bfrc_dll and ep.ffmpeg)),
                ("mpv+Anime4K", bool(ep.mpv_exe and ep.anime4k_dir)),
                (f"vspipe({','.join(sorted(ep.vsmlrt_backends))})", bool(ep.vspipe and ep.vsmlrt_backends)),
            ]
            if ok
        ]
        self._log(
            f"[{ts}] CPU: {hw.cpu.name} ({hw.cpu.physical_cores}C/{hw.cpu.logical_cores}T, {hw.cpu.ram_gb:.0f}GB RAM)\n"
            f"  Tier: {hw.tier_label} | UHQ: {', '.join(sorted(hw.uhq_encoders)) or 'No'} | VMAF: {ep.ffmpeg_has_libvmaf} | CAS: {ep.ffmpeg_has_cas}\n"
            f"  GPUs ({'Vulkan' if hw.vulkan_order_verified else 'WMI'}): {gpu_log}\n"
            f"  Zero-Disk / Player Backends: {', '.join(zd_caps) or 'None'}\n"
            f"  Encoders: {', '.join(hw.working_encoders) or 'None'}"
        )

        # BFRC-only PCs: only BFRC-supported frame rates are selectable.
        bfrc_only = bool(ep.bfrc_dll and ep.ffmpeg) and not ep.vsmlrt_backends
        for i in range(self.cmb_fps.count()):
            code = self.cmb_fps.itemData(i)
            item = self.cmb_fps.model().item(i)
            if item is not None:
                item.setEnabled(not (bfrc_only and code in {"custom"}))
        if bfrc_only and self.cmb_fps.currentData() in {"custom"}:
            _i = self.cmb_fps.findData("60")
            if _i >= 0:
                self.cmb_fps.setCurrentIndex(_i)

        self._refresh_hw_badge()
        if self._pending_autoplay_path is not None and ep.mpv_exe:
            target_p = self._pending_autoplay_path
            self._pending_autoplay_path = None
            ref_item = self.queue[0] if self.queue else MediaInfo(path=target_p)
            self._start_player(replace(ref_item, path=target_p))

        if self._probe_pending and not self._is_busy():
            self._probe_pending = False
            QTimer.singleShot(0, self._start_hw_probe)
            return
        self._probe_pending = False
        missing = get_missing_recommended_engines(hw)
        if (missing or self._retired_vendors) and self.sw_auto_sync.isChecked() and not self._auto_install_attempted and not self._is_busy() and os.name == "nt":
            self._auto_install_attempted = True
            reason_tag = "hardware change" if hw_changed else "startup check"
            self._log(f"[Auto-Setup] Triggered by {reason_tag}; missing recommended engines: {', '.join(missing)}")
            self._run_installer(auto_triggered=True, missing_items=missing)

    def _refresh_hw_badge(self) -> None:
        if not self.hw.working_encoders:
            self.lbl_hw_badge.setText(self._tr("hw_none"))
            self.lbl_hw_badge.setToolTip("")
            return
        s = self._effective_settings()
        plan = build_encode_plan(self._active_ref_info(), s, self.hw)
        route = plan.route
        uhq = " UHQ" if plan.use_uhq else ""
        vmaf = " · VMAF" if self.hw.engines.ffmpeg_has_libvmaf else ""
        full = f"{self.hw.tier_label} · {plan.encoder}{uhq}{vmaf}"
        short = full if len(full) <= 36 else full[:34] + "…"
        self.lbl_hw_badge.setText(short)
        gpu = self.hw.get_gpu(route.gpu_index)
        gname = f"{gpu.name} ({gpu.vram_mb // 1024}GB)" if (gpu and gpu.vram_mb >= 1024) else (gpu.name if gpu else "Default GPU")
        self.lbl_hw_badge.setToolTip(
            f"{full}\nCPU: {self.hw.cpu.name} ({self.hw.cpu.physical_cores}C, {self.hw.cpu.ram_gb:.0f}GB RAM)\n"
            f"Compute GPU [{route.gpu_index}]: {gname}\n"
            f"Auto Route: {route.route_label_ko if self.lang == 'ko' else route.route_label_en}"
        )

    def _build_tooltip(self, info: MediaInfo, s: JobSettings, plan: EncodePlan, tw: int, th: int, tfps: float, note: str, cal: Optional[CalibrationResult]) -> str:
        ep = self.hw.engines
        route = plan.route
        look_txt = ", ".join(build_look_filters(s, ep, scope="encode")) or "Off"
        if s.temporal:
            look_txt += " + " + self._tr("temporal") + (" + DRUNet" if s.dpir else "")
        src_mb = info.file_size_bytes / (1024 * 1024) if info.file_size_bytes else 0.0
        r_lbl = route.route_label_ko if self.lang == "ko" else route.route_label_en
        r_why = route.reason_ko if self.lang == "ko" else route.reason_en
        if cal:
            v_str = f" • VMAF {cal.vmaf_score:.2f}" if cal.vmaf_score else ""
            est_line = f"Calibrated: ✓ CQ {cal.cq} -> {fmt_size_mb(cal.est_total_mb)} (~{cal.video_kbps / 1000:.2f} Mbps{v_str})"
        elif plan.rate_mode == "cq_search":
            est_line = f"Target: {fmt_size_mb(plan.est_low_mb)}–{fmt_size_mb(plan.est_high_mb)} (CQ)"
        elif plan.rate_mode == "vbr_wide":
            est_line = f"VBR · {plan.video_kbps:,} kb/s · {fmt_size_mb(plan.est_low_mb)}–{fmt_size_mb(plan.est_high_mb)}"
        elif plan.rate_mode == "vmaf_search":
            est_line = f"Target: VMAF {s.vmaf_target:.1f} auto-search (~{fmt_size_mb(plan.est_low_mb)}–{fmt_size_mb(plan.est_high_mb)})"
        else:
            est_line = f"Mode {plan.rate_mode} (CQ {plan.cq_value}): ~{fmt_size_mb(plan.est_low_mb)}–{fmt_size_mb(plan.est_high_mb)}"
        lines = [
            f"File: {info.path.name}",
            f"Path: {info.path.parent}",
            f"Source: {info.width}×{info.height} @{info.fps:.3f} fps • {fmt_duration(info.duration)} • {fmt_size_mb(src_mb)}",
            f"Target: {tw}×{th} @{tfps:.3f} fps • {plan.codec.upper()}{' 10-bit' if plan.use_10bit else ''} via {plan.encoder}{' [UHQ]' if plan.use_uhq else ''}",
            f"Auto Route: {r_lbl} ({r_why})",
            f"Engine Details: Interp={route.interp_backend} • Up={route.upscale_backend} • Look={look_txt} • ComputeGPU[{route.gpu_index}] EncGPU[{route.encode_gpu_index}] Tile={route.tile_size}",
            est_line,
        ]
        if note:
            lines.append(f"Note: {note}")
        return "\n".join(lines)

    def _fit_table_columns(self) -> None:
        self._auto_balance_columns()

    def _update_estimates(self) -> None:
        if not self._restoring and hasattr(self, "_save_timer"):
            self._save_timer.start()
        s = self._effective_settings()
        sig = self._settings_sig(s)
        selected = self._active_ref_info()
        active = next((self.queue_uids[i] for i, state in enumerate(self.status_states)
                       if state == "running" and i < len(self.queue_uids)), None)
        ref = self.queue[self.queue_uids.index(active)] if active else selected
        plan = build_encode_plan(ref, s, self.hw)
        route = plan.route
        rw, rh = compute_output_dims(ref.width, ref.height, s)
        rfps = compute_output_fps(ref.fps, s)
        runtime = self._routes.get(active)
        backend = runtime.interpolation if runtime else route.interp_backend
        model = runtime.model if runtime else s.rife_model
        name = interpolation_name(backend, model, self.lang)
        if not self._probed:
            name = self._tr("hw_probing")
        self.lbl_interpolation.setText(name)
        self.cmb_rife.setVisible(self._probed and not active and backend == "rife_ncnn"
                                 and bool(self.hw.engines.rife_models))
        self.cmb_rife.setToolTip(self._tr("lbl_ncnn_model"))

        can_sample_cq = rfps <= ref.fps + 0.5
        self.sw_action_safe.setEnabled(can_sample_cq and not self._is_busy())
        self.l_action_safe.setText(self._tr("lbl_action_safe" if can_sample_cq else "lbl_motion_vbr"))
        show_cugan_dn = (s.upscaler == "realcugan") or (s.upscaler == "auto" and route.upscale_backend == "realcugan")
        self.l_cugan_dn.setVisible(show_cugan_dn)
        self.cmb_cugan_dn.setVisible(show_cugan_dn)

        cal = self.cal_cache.get(str(ref.path.resolve())) if self.queue else None
        if cal and cal.settings_sig != sig:
            cal = None

        uhq_badge = " UHQ" if plan.use_uhq else ""
        r_lbl = route.route_label_ko if self.lang == "ko" else route.route_label_en
        r_why = route.reason_ko if self.lang == "ko" else route.reason_en
        r_hint = route.upgrade_hint_ko if self.lang == "ko" else route.upgrade_hint_en

        if cal:
            v_str = f" · VMAF {cal.vmaf_score:.1f}" if cal.vmaf_score else ""
            dot = "#34C759"
            desc = self._tr("plan_calibrated").format(cq=cal.cq, size=fmt_size_mb(cal.est_total_mb), mbps=cal.video_kbps / 1000.0, vmaf=v_str)
        elif plan.rate_mode == "cq_search":
            dot, desc = "#0A84FF", f"{fmt_size_mb(plan.est_low_mb)}–{fmt_size_mb(plan.est_high_mb)} — {self._tr('plan_cq_search')}"
        elif plan.rate_mode == "vbr_wide":
            dot, desc = "#5856D6", f"{fmt_size_mb(plan.est_low_mb)}–{fmt_size_mb(plan.est_high_mb)} — {self._tr('plan_vbr_wide')}"
        elif plan.rate_mode == "vmaf_search":
            dot, desc = "#34C759", self._tr("plan_vmaf_auto").format(vmaf=s.vmaf_target)
        elif s.size_mode == "auto":
            dot, desc = "#34C759", f"CQ {plan.cq_value} — {self._tr('plan_cal_cq')}"
        else:
            dot, desc = "#FF9500", f"CQ {plan.cq_value} — {self._tr('plan_manual_cq')}"

        enc_look_cnt = len(build_look_filters(s, self.hw.engines, scope="encode"))
        enc_look_tag = f" · +{enc_look_cnt} look" if enc_look_cnt else ""
        hint_html = f"<br><span style='color:#0A84FF;opacity:0.9;'>{r_hint}</span>" if r_hint else ""
        if runtime:
            r_lbl = self._tr("engine_running")
            uhq_badge = ""
        self.lbl_plan_banner.setText(
            f"<span style='color:{dot};font-weight:700;'>●</span> "
            f"<b>{r_lbl}</b> · {(runtime or plan).codec.upper()}{' 10-bit' if (runtime.tenbit if runtime else plan.use_10bit) else ''} ({(runtime or plan).encoder}{uhq_badge}) • "
            f"{rw}×{rh} @{rfps:.2f}{enc_look_tag}<br>"
            f"<span style='opacity:0.88;'>{desc}</span>{hint_html}"
        )

        p_plan = resolve_effective_player_plan(
            self.hw, content_type=s.player_content, gpu_override=s.gpu_id,
            player_mode=s.player_mode, src_w=selected.width, src_h=selected.height, src_fps=selected.fps, display_hz=self._display_hz(),
        )
        p_lbl = p_plan.mode_label_ko if self.lang == "ko" else p_plan.mode_label_en
        p_why = p_plan.reason_ko if self.lang == "ko" else p_plan.reason_en
        if p_plan.live_hq_scaler:
            p_up = "EWA LanczosSharp + Deband"
        elif p_plan.shader_tier != "off":
            eff_tier = anime4k_effective_tier(self.hw.engines.anime4k_dir, p_plan.shader_tier)
            p_up = f"Anime4K {eff_tier.upper()}" if eff_tier != "off" else "Off (Anime4K shaders incomplete)"
        else:
            p_up = "Off"
        p_in = "ON (display-resample)" if p_plan.interpolation else "OFF"
        if s.player_mode=="auto" and self.hw.engines.vspipe and 0 < selected.fps*2 <= self._display_hz()*1.015:
            p_in = "재생 시 실측" if self.lang == "ko" else "Test on play"
        if s.auto_player_content and s.player_mode == "auto":
            p_lbl = "자동 영상 분석" if self.lang == "ko" else "Automatic video analysis"
            p_up = "Auto"
            p_why = p_plan.gpu_name
        pl_look_cnt = len(build_look_filters(s, self.hw.engines, scope="player"))
        pl_look_tag = f" · +{pl_look_cnt} look" if pl_look_cnt else ""
        if s.player_temporal:
            pl_look_tag += " · " + self._tr("temporal")
        bfrc_status = bfrc_playback_status(self.hw, s.player_mode, s.gpu_id, selected.fps, self._display_hz())
        if bfrc_status == "bfrc_unregistered" and s.player_mode == "auto" and self.hw.engines.mpv_exe:
            bfrc_status = None
        if not s.auto_player_content and s.player_mode == "auto" and p_plan.shader_tier in ("hq", "balanced"):
            p_up += " + Deband"
        if bfrc_status == "bfrc":
            # Play actually opens MPC-HC + BFRC, not the mpv plan above.
            self.lbl_player_banner.setText(
                f"<span style='color:#34C759;font-weight:700;'>●</span> <b>BFRC Fluid Motion (MPC-HC)</b><br>"
                f"<span style='opacity:0.88;'>Bluesky FRC Prefer · EVR · LAV DXVA2 Native</span><br>"
                f"<span style='opacity:0.78;'>GPU: {p_plan.gpu_name} · Upscale: Off (MPC-HC) · Interp: BFRC</span>"
            )
        elif bfrc_status == "bfrc_unregistered":
            self.lbl_player_banner.setText(
                f"<span style='color:#FF9500;font-weight:700;'>●</span> <b>BFRC not registered</b><br>"
                f"<span style='opacity:0.88;'>Play will fail until the BFRC filter is registered "
                f"(Install Engines or BlueskyFRCUtil).</span>"
            )
        else:
            self.lbl_player_banner.setText(
                f"<span style='color:#34C759;font-weight:700;'>●</span> <b>{p_lbl}</b><br>"
                f"<span style='opacity:0.88;'>{p_why}</span><br>"
                f"<span style='opacity:0.78;'>GPU: {p_plan.gpu_name} · Upscale: {p_up} · Interp: {p_in}{pl_look_tag}</span>"
            )

        gpu = self.hw.get_gpu(route.gpu_index)
        gpu_txt = f"[{route.gpu_index}] {gpu.name}" if gpu else "CPU"
        if gpu and gpu.vram_mb >= 1024:
            gpu_txt += f" ({gpu.vram_mb // 1024}GB)"
        if runtime:
            self.lbl_advisor_banner.setText(f"<b>{self._tr('engine_running')}</b><br>{runtime.summary(self.lang)}")
        elif not self._probed:
            self.lbl_advisor_banner.setText(self._tr("hw_probing"))
        else:
            self.lbl_advisor_banner.setText(
                f"<b>{self._tr('engine_planned')} · {r_lbl}</b><br>"
                f"{name} → {route.upscale_backend} → {plan.encoder}<br>"
                f"<span style='opacity:0.78;'>GPU {gpu_txt}</span>{hint_html}"
            )
        self._refresh_hw_badge()
        if not active and selected in self.queue:
            pos = self.queue.index(selected)
            previous = self._routes.get(self.queue_uids[pos])
            if previous and self.status_states[pos] == "done":
                self.lbl_advisor_banner.setText(self.lbl_advisor_banner.text() +
                    f"<br><b>{self._tr('status_done')}</b> · {previous.summary(self.lang)}")
        if runtime:
            self.lbl_hw_badge.setText(f"{runtime.encoder} · {runtime.codec.upper()}")
            self.lbl_hw_badge.setToolTip(runtime.summary(self.lang))

        self.table.blockSignals(True)
        self.table.setRowCount(len(self.queue))
        st_labels = {
            "ready": self._tr("status_ready"),
            "queued": self._tr("status_queued"),
            "running": "",
            "done": self._tr("status_done"),
            "error": self._tr("status_error"),
            "canceled": self._tr("status_canceled"),
        }
        for row, info in enumerate(self.queue):
            tw, th = compute_output_dims(info.width, info.height, s)
            tfps = compute_output_fps(info.fps, s)
            pl = build_encode_plan(info, s, self.hw)
            st_c = self.status_states[row] if row < len(self.status_states) else "ready"
            st_n = self.status_notes[row] if row < len(self.status_notes) else ""
            c_row = self.cal_cache.get(str(info.path.resolve()))
            if c_row and c_row.settings_sig != sig:
                c_row = None
            actual = self._routes.get(self.queue_uids[row]) if row < len(self.queue_uids) else None
            if actual:
                tw, th, tfps = self._done_geometry.get(self.queue_uids[row], (tw, th, tfps))
                tip = f"{info.path.name}\n{actual.summary(self.lang)}\n{tw}×{th} @{tfps:.2f}\n{st_n}"
            else:
                tip = self._build_tooltip(info, s, pl, tw, th, tfps, st_n, c_row)
            src_txt = f"{info.width}×{info.height} @{info.fps:.2f} · {fmt_duration(info.duration)}" if info.valid else "—"
            tgt_txt = f"{tw}×{th} @{tfps:.2f} · {(actual or pl).codec.upper()}"
            saved_size = re.search(r"\(([\d.]+ [MG]B)\)$", st_n) if st_c == "done" else None
            if saved_size:
                est_txt = saved_size.group(1)
            elif c_row:
                est_txt = f"✓ {fmt_size_mb(c_row.est_total_mb)} (CQ{c_row.cq})"
            elif pl.rate_mode in {"cq_search", "vbr_wide"}:
                est_txt = f"≈ {fmt_size_mb(pl.target_mb)}"
            elif pl.rate_mode == "vmaf_search":
                est_txt = f"VMAF {s.vmaf_target:.0f}"
            else:
                est_txt = f"CQ {pl.cq_value} (~{fmt_size_mb(pl.est_low_mb)}–{fmt_size_mb(pl.est_high_mb)})"

            if st_c != "running":
                widget = self.table.cellWidget(row, 4)
                if widget is not None:
                    widget.hide()
                    self.table.removeCellWidget(row, 4)
            for col, txt in enumerate([info.path.name, src_txt, tgt_txt, est_txt, st_labels.get(st_c, st_c)]):
                it = self.table.item(row, col)
                if it is None:
                    it = QTableWidgetItem(txt)
                    self.table.setItem(row, col, it)
                else:
                    it.setText(txt)
                it.setToolTip(tip)

            if st_c == "running":
                cw = self.table.cellWidget(row, 4)
                if cw is None:
                    self.table.setCellWidget(row, 4, self._make_inline_progress_widget(self._running_pct, self._running_label, tip))
                else:
                    cw.setToolTip(tip)

        self.table.blockSignals(False)
        self.table_overlay.reposition()

    def _run_calibrate(self) -> None:
        if self._is_busy():
            return
        if not self.queue:
            QMessageBox.information(self, self._tr("app_title"), self._tr("msg_no_files"))
            return
        if not self.hw.engines.ffmpeg:
            QMessageBox.warning(self, self._tr("app_title"), self._tr("msg_no_ffmpeg"))
            return
        if self.calibrator and self.calibrator.isRunning():
            return
        info = self._active_ref_info()
        if not info.valid and self.hw.engines.ffprobe:
            info = probe_media(info.path, self.hw.engines.ffprobe)
        s = self._collect_settings()
        self._locked_settings = s
        self._set_controls_locked(True, reason="calibrating")
        self.btn_measure.setText(self._tr("btn_measuring"))
        self.calibrator = CalibrationThread(info, s, self.hw, self._settings_sig(s), self)
        self.calibrator.step_msg.connect(lambda m: self.btn_measure.setText(f"{self._tr('btn_measuring')} ({m})"))
        self.calibrator.log_msg.connect(self._log)
        self.calibrator.done_cal.connect(self._on_calibrated)
        self.calibrator.failed.connect(self._on_cal_failed)
        self.calibrator.start()

    def _on_calibrated(self, path_str: str, res: CalibrationResult) -> None:
        self._set_controls_locked(False)
        self.btn_measure.setText(self._tr("btn_measure"))
        self.cal_cache[path_str] = res
        self._update_estimates()

    def _on_cal_failed(self, err: str) -> None:
        self._set_controls_locked(False)
        self.btn_measure.setText(self._tr("btn_measure"))
        self._log(f"[Calibration ERR] {err}")

    def _clean_temp_now(self) -> None:
        if self._is_busy():
            return
        cnt, freed_mb = cleanup_work_junk(self.edit_work.text(), keep_resume_chunks=False, clean_downloads=True)
        msg = self._tr("msg_cleaned_temp").format(size=fmt_size_mb(freed_mb), count=cnt)
        self._log(f"[Clean Temp] {msg}")
        QMessageBox.information(self, self._tr("app_title"), msg)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self._add_paths(paths)
        else:
            event.ignore()

    def _handle_bfrc_archive_drop(self, archive_path: Path) -> None:
        self.log_view.setVisible(True)
        self.btn_toggle_log.setText(self._tr("btn_log_hide"))
        self._log(f"[BFRC Drop] Installing archive: {archive_path.name}")
        ok, msg = install_bfrc_archive(archive_path)
        self._log(f"[BFRC Drop] {msg}")
        if ok:
            self._auto_install_attempted = False
            self._start_hw_probe()
            QMessageBox.information(self, self._tr("msg_engine_title"), msg)
        else:
            QMessageBox.warning(self, self._tr("msg_engine_title"), msg)

    def _add_paths(self, paths: list[Path]) -> None:
        # BFRC archive drop works even while installing (the installer is
        # waiting for exactly that zip); video adds stay locked.
        if self._lock_reason in {"encoding", "installing", "calibrating"}:
            # BFRC archive only while installing (installer waits for it)
            # or unlocked; installing it mid-encode/calibration would
            # probe/replace HW under the running worker.
            if self._lock_reason == "installing":
                for p in paths:
                    if p.is_file() and p.suffix.lower() in ARCHIVE_EXTS:
                        low = p.name.lower()
                        if "bluesky" in low or "bfrc" in low:
                            self._handle_bfrc_archive_drop(p)
            return
        existing = {q.path.resolve() for q in self.queue}
        added = 0
        for p in paths:
            if p.is_file() and p.suffix.lower() in ARCHIVE_EXTS:
                low = p.name.lower()
                if "bluesky" in low or "bfrc" in low:
                    self._handle_bfrc_archive_drop(p)
                    continue
            targets = sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in VIDEO_EXTS) if p.is_dir() else ([p] if p.is_file() and p.suffix.lower() in VIDEO_EXTS else [])
            for f in targets:
                if f.resolve() in existing:
                    continue
                existing.add(f.resolve())
                self.queue.append(probe_media(f, self.hw.engines.ffprobe))
                self.queue_uids.append(uuid.uuid4().hex[:10])
                self.status_states.append("ready")
                self.status_notes.append("")
                added += 1
        if added:
            self._update_estimates()

    def _browse_files(self) -> None:
        if self._lock_reason in {"encoding", "installing", "calibrating"}:
            return
        files, _ = QFileDialog.getOpenFileNames(self, self._tr("add_files"), "", f"Video Files ({' '.join('*' + e for e in sorted(VIDEO_EXTS))});;All Files (*)")
        if files:
            self._add_paths([Path(f) for f in files])

    def _browse_folder(self) -> None:
        if self._lock_reason in {"encoding", "installing", "calibrating"}:
            return
        d = QFileDialog.getExistingDirectory(self, self._tr("add_folder"), "")
        if d:
            self._add_paths([Path(d)])

    def _remove_selected(self) -> None:
        if self._lock_reason in {"installing", "calibrating"}:
            return
        running_uid = self.worker.current_running_uid() if (self.worker and self.worker.isRunning()) else None
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        removed_uids: set[str] = set()
        for r in rows:
            if 0 <= r < len(self.queue):
                uid = self.queue_uids[r]
                if uid == running_uid or self.status_states[r] == "running":
                    continue
                removed_uids.add(uid)
                self.queue.pop(r)
                self.queue_uids.pop(r)
                self.status_states.pop(r)
                self.status_notes.pop(r)
        if removed_uids and self.worker and self.worker.isRunning():
            self.worker.remove_pending_uids(removed_uids)
            self._log(f"[Queue] Removed {len(removed_uids)} pending item(s) while encoding.")
        self._update_estimates()

    def _clear_queue(self) -> None:
        if self._lock_reason in {"encoding", "installing", "calibrating"}:
            return
        self.queue.clear()
        self.queue_uids.clear()
        self.status_states.clear()
        self.status_notes.clear()
        self.cal_cache.clear()
        self._update_estimates()

    def _pick_dir(self, target: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, self._tr("browse"), target.text())
        if d:
            target.setText(d)

    def _open_bin_dir(self) -> None:
        BIN_DIR.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(BIN_DIR))
        else:
            subprocess.Popen(["xdg-open", str(BIN_DIR)], stdin=subprocess.DEVNULL)

    def _toggle_log(self) -> None:
        vis = not self.log_view.isVisible()
        self.log_view.setVisible(vis)
        self.btn_toggle_log.setText(self._tr("btn_log_hide") if vis else self._tr("btn_log_show"))
        if vis:
            self.log_overlay.reposition()
            self.log_overlay.ping_all()

    def _log(self, msg: str) -> None:
        self.log_view.appendPlainText(msg)
        self.log_overlay.reposition()
        # Mirror every log line to app/logs/celscale_<timestamp>.log so a
        # run can be diagnosed after the window closes (keep last 20).
        try:
            if getattr(self, "_log_file", None) is None:
                import datetime as _dt
                log_dir = APP_DIR / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                self._log_file = log_dir / f"celscale_{stamp}.log"
                self._log_file.write_text(f"CelScale {APP_VERSION_FULL} log {stamp}\n", encoding="utf-8")
                old_logs = sorted(log_dir.glob("celscale_*.log"))
                for stale in old_logs[:-20]:
                    stale.unlink(missing_ok=True)
            import datetime as _dt
            with open(self._log_file, "a", encoding="utf-8") as fh:
                fh.write(f"[{_dt.datetime.now():%H:%M:%S}] {msg}\n")
        except Exception:
            pass

    def _run_installer(self, auto_triggered: bool = False, missing_items: Optional[list[str]] = None) -> None:
        if self._is_busy():
            return
        if self.installer and self.installer.isRunning():
            return
        self._active_install_is_auto = auto_triggered
        self._set_controls_locked(True, reason="installing")
        self.log_view.setVisible(True)
        self.btn_toggle_log.setText(self._tr("btn_log_hide"))
        if auto_triggered:
            self.lbl_prog.setText(self._tr("msg_auto_installing").format(items=", ".join(missing_items or sorted(self._retired_vendors))))
        else:
            self.lbl_prog.setText(self._tr("msg_installing"))
        _missing_now = missing_items if missing_items is not None else get_missing_recommended_engines(self.hw)
        if "bfrc" in (_missing_now or []) and not auto_triggered:
            # BFRC cannot be bundled or auto-downloaded (license). Show
            # the step-by-step guide before the browser opens, so the
            # user knows what to click while the installer watches
            # Downloads. The installer opens the official page itself.
            self._show_bfrc_guide(open_page=False)
        self.installer = EngineInstallerThread(self.hw, self)
        self.installer.removed_vendors = self._retired_vendors.copy()
        self._retired_vendors.clear()
        self.installer.log_msg.connect(self._log)
        self.installer.progress.connect(lambda p, m: (self.prog_bar.setValue(p), self.lbl_prog.setText(m)))
        self.installer.finished_install.connect(self._on_install_done)
        self.installer.start()

    def _on_install_done(self, ok: bool, summary: str) -> None:
        was_auto = self._active_install_is_auto
        self._active_install_is_auto = False
        self._auto_install_attempted = True
        self._set_controls_locked(False)
        needs_bfrc_guide = "BFRC_MANUAL_GUIDE" in summary
        summary = summary.replace("BFRC_MANUAL_GUIDE\n", "").replace("BFRC_MANUAL_GUIDE", "").strip()
        self._log(summary)
        self._start_hw_probe()
        if needs_bfrc_guide:
            self._show_bfrc_guide()
        if was_auto:
            if ok:
                self.lbl_prog.setText(self._tr("msg_auto_install_done"))
            else:
                QMessageBox.warning(
                    self,
                    self._tr("msg_engine_title"),
                    self._tr("msg_auto_install_warn").format(summary=summary),
                )
        else:
            (QMessageBox.information if ok else QMessageBox.warning)(self, self._tr("msg_engine_title"), summary)

    def _show_bfrc_guide(self, open_page: bool = True) -> None:
        """Detailed BFRC setup popup for legacy AMD users.

        BFRC's license prohibits redistribution, so CelScale cannot bundle
        or silently auto-download it; this guides the one manual ZIP
        download, then CelScale installs/registers it automatically."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(self._tr("bfrc_guide_title"))
        box.setText(self._tr("bfrc_guide_body"))
        btn_open = box.addButton(self._tr("bfrc_guide_open"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(self._tr("bfrc_guide_close"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if open_page and box.clickedButton() == btn_open:
            import webbrowser
            webbrowser.open("https://bluesky-soft.com/en/BlueskyFRC.html")

    def _toggle_start(self) -> None:
        if self.worker and self.worker.isRunning():
            keep_choice = self._prompt_chunk_action(is_exit=False)
            if keep_choice is None:
                return
            self.worker.set_keep_resume_override(keep_choice)
            self._log(f"[Stop] User chose to {'keep' if keep_choice else 'delete'} temp chunks.")
            self.worker.cancel()
            return
        if self._is_busy():
            return
        if not self.queue:
            QMessageBox.information(self, self._tr("app_title"), self._tr("msg_no_files"))
            return
        if not (self.hw.engines.ffmpeg and self.hw.engines.ffprobe):
            QMessageBox.warning(self, self._tr("app_title"), self._tr("msg_no_ffmpeg"))
            return

        if self.enc_lk["sw_temporal"].isChecked():
            msg = ("원본 프레임에서 격자를 찾고 앞뒤 장면을 분석한 뒤 보간·인코딩합니다. "
                   "별도 중간 영상은 만들지 않지만 처리 시간이 늘어납니다. "
                   "계속 가려진 세부 묘사는 복원할 수 없습니다.\n\n대기열 전체에 적용하고 시작할까요?"
                   if self.lang == "ko" else
                   "Grid detection and temporal estimation run before interpolation and encoding. "
                   "This adds processing time without saving an intermediate video. "
                   "Details hidden throughout cannot be recovered.\n\nStart the entire queue?")
            if self.enc_lk["sw_dpir"].isChecked():
                msg = ("DRUNet · 첫 실행 시 모델 준비에 수 분이 걸릴 수 있습니다.\n" if self.lang=="ko" else "DRUNet · First model setup may take minutes.\n")+msg
            if QMessageBox.question(self, self._tr("temporal"), msg,
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return

        self._routes.clear()
        self._done_geometry.clear()
        for i, q in enumerate(self.queue):
            if not q.valid:
                self.queue[i] = probe_media(q.path, self.hw.engines.ffprobe)
            self.status_states[i] = "queued"
            self.status_notes[i] = ""

        self._running_pct = 0
        self._running_label = "0%"

        s = self._collect_settings()
        self._locked_settings = s
        self._set_controls_locked(True, reason="encoding")
        self._update_estimates()

        self.btn_start.setText(self._tr("btn_stop"))
        self.btn_start.setObjectName("DangerBtn")
        self.btn_start.style().unpolish(self.btn_start)
        self.btn_start.style().polish(self.btn_start)

        pairs = list(zip(self.queue_uids, self.queue))
        self.worker = ProcessingWorker(pairs, s, self.hw, self.lang, dict(self.cal_cache), self._settings_sig(s), self)
        self.worker.engine_changed.connect(self._on_engine_changed)
        self.worker.item_status.connect(self._on_item_status)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.log_msg.connect(self._log)
        self.worker.all_done.connect(self._on_all_done)
        self.worker.start()

    def _on_engine_changed(self, uid: str, engine: EnginePath) -> None:
        if uid in self.queue_uids:
            self._routes[uid] = engine
            self._update_estimates()

    def _on_item_status(self, uid: str, state: str, note: str) -> None:
        if state == "running":
            self._running_pct = 0
            self._running_label = "0%"
        if uid in self.queue_uids:
            row = self.queue_uids.index(uid)
            if state == "done":
                info = self.queue[row]
                settings = self._effective_settings()
                self._done_geometry[uid] = (*compute_output_dims(info.width, info.height, settings),
                                            compute_output_fps(info.fps, settings))
            self.status_states[row] = state
            self.status_notes[row] = note
            self._update_estimates()

    def _on_all_done(self, ok: int, fail: int) -> None:
        self._set_controls_locked(False)
        self.btn_start.setText(self._tr("btn_start"))
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.style().unpolish(self.btn_start)
        self.btn_start.style().polish(self.btn_start)
        self._update_estimates()
        self.prog_bar.setVisible(False)
        self.table.viewport().update()
        message = self._tr("msg_done_batch").format(ok=ok, fail=fail)
        QTimer.singleShot(0, self, lambda: self._show_completion(message))

    def _show_completion(self, message: str) -> None:
        if self.isVisible():
            self.table.viewport().repaint()
            QMessageBox.information(self, self._tr("app_title"), message)

    def closeEvent(self, event) -> None:
        if self._launch_thread and self._launch_thread.isRunning():
            self._launch_thread.requestInterruption()
            if not self._launch_thread.wait(300):
                event.ignore()
                QTimer.singleShot(350, self.close)
                return
        self._save_ui_settings()
        keep_on_exit = self.sw_resume.isChecked()
        if self.worker and self.worker.isRunning():
            keep_choice = self._prompt_chunk_action(is_exit=True)
            if keep_choice is None:
                event.ignore()
                return
            keep_on_exit = keep_choice
            self.worker.set_keep_resume_override(keep_on_exit)
            self.worker.cancel()
            if not self.worker.wait(3000):
                self.worker.terminate()
                self.worker.wait(1000)
        if self.calibrator and self.calibrator.isRunning():
            self.calibrator.cancel()
            if not self.calibrator.wait(2000):
                self.calibrator.terminate()
                self.calibrator.wait(1000)
        if self.installer and self.installer.isRunning():
            self.installer.cancel()
            if not self.installer.wait(2000):
                self.installer.terminate()
                self.installer.wait(1000)
        cleanup_work_junk(
            self.edit_work.text(),
            keep_resume_chunks=keep_on_exit,
            clean_downloads=True,
        )
        event.accept()
        # Hard-exit shortly after close: a lingering worker/subprocess
        # pipe must not leave a zombie CelScale.exe holding the file.
        QTimer.singleShot(300, lambda: os._exit(0))


def main() -> int:
    import traceback as _tb
    def _hook(exc_type, exc, tb):
        try:
            log_dir = APP_DIR / "logs"; log_dir.mkdir(parents=True, exist_ok=True)
            with open(log_dir / "celscale_crash.log", "a", encoding="utf-8") as fh:
                fh.write("".join(_tb.format_exception(exc_type, exc, tb)) + "\n")
        except Exception:
            pass
        _tb.print_exception(exc_type, exc, tb)
    sys.excepthook = _hook
    multiprocessing.freeze_support()
    if os.name == "nt":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"CelScale.Studio.{APP_VERSION}")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("CelScale")
    icon = ensure_ui_assets(ASSETS_DIR)
    app.setWindowIcon(icon)

    startup_paths: list[Path] = []
    for arg in sys.argv[1:]:
        if arg.startswith("-"):
            continue
        p = Path(arg)
        if p.exists():
            startup_paths.append(p)

    win = CelScaleWindow(icon, startup_paths=startup_paths)
    win.show()
    rc = app.exec()
    # Hard exit: lingering QThreads/subprocess pipes must not leave a
    # zombie CelScale.exe behind after the window closes.
    os._exit(rc)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cs-build-graph"]:
        from celscale_bfrc import child
        sys.exit(child())
    sys.exit(main())
