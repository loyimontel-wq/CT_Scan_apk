"""Exercises main_window.py's wiring against a stand-in for PySide6 (see fake_pyside.py).
Skipped automatically when real PySide6 is installed, since the stand-in would shadow it.

Flow under test: load scan -> (estimate COR / choose by eye) -> preview slice -> approve ->
reconstruct with the approved COR -> save."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

if importlib.util.find_spec("PySide6") is not None and "PySide6.QtWidgets" not in sys.modules:
    pytest.skip("real PySide6 present; glue test uses a stand-in", allow_module_level=False)

import fake_pyside  # noqa: E402

fake_pyside.install()

from ctscan import jobs  # noqa: E402
from ctscan.gui import main_window as mw  # noqa: E402
from test_pipeline import scan_folder  # noqa: E402,F401  (fixture)
import test_reconstruction as T  # noqa: E402

TRUE_OFFSET = T.UC - (T.NU - 1) / 2


@pytest.fixture()
def window(scan_folder, tmp_path):
    fake_pyside.QMessageBox.calls.clear()
    w = mw.CTScanWindow()
    fake_pyside.QFileDialog.next_open = str(scan_folder / "scan.xtekct")
    w.select_xtekct_file()
    w.output_folder_input.setText(str(tmp_path / "out"))
    return w


def kinds():
    return [kind for kind, _ in fake_pyside.QMessageBox.calls]


def quick_settings(w, binning=2, step=2):
    w.binning_input.setValue(binning)
    w.step_input.setValue(step)
    w.window_combo._index = 2            # ramlak
    w.cutoff_input.setValue(1.0)


def preview_and_approve(w):
    w.preview_button.click()
    assert w.preview_result is not None
    w.approve_button.click()
    assert w.approved_offset is not None


def disc(n, voxel):
    xs = (np.arange(n) - (n - 1) / 2) * voxel
    x, y = np.meshgrid(xs, xs)
    return (x - 2.0) ** 2 + (y + 1.5) ** 2 < 2.0 ** 2


# ---------------------------------------------------------------- loading
def test_loading_a_scan_populates_every_tab(window):
    w = window
    assert "Matched projections: 360" in w.setup_info.text()
    assert (w.projection_slider._min, w.projection_slider._max) == (0, 359)
    assert "Projection: 1 / 360" in w.projection_info.text()
    assert w.original_pixmap.shape == (T.NV, T.NU)                  # first projection in the viewer
    assert w.thumb_source.shape == (T.NV, T.NU)                     # thumbnail source
    assert (w.slice_height_input._min, w.slice_height_input._max) == (0, T.NV - 1)
    assert w.slice_height_input.value() == T.NV // 2
    assert w.i0_input.value() == T.I0
    assert "Air in first projection" in w.air_label.text()
    assert "voxels" in w.volume_summary.text()
    assert w.z_end_input.value() == T.NV // 4                       # binning 4 default
    assert kinds() == []                                            # clean scan -> no warning dialog


def test_nothing_can_be_reconstructed_before_a_preview_is_approved(window):
    w = window
    assert w.preview_button.isEnabled() and w.candidates_button.isEnabled()
    assert not w.approve_button.isEnabled()
    assert not w.reconstruct_button.isEnabled()
    assert not w.cancel_button.isEnabled()
    w.start_reconstruction()                                         # even called directly
    assert kinds() == ["information"] and "Approve a preview" in fake_pyside.QMessageBox.calls[0][1][1]
    assert w.recon_result is None


# -------------------------------------------------------------- estimate COR
def test_estimate_cor_button_runs_and_reports(window):
    w = window
    w.binning_input.setValue(1)
    w.estimate_cor_button.click()
    text = w.cor_estimate_label.text()
    assert "Centroid method" in text and "Opposite views" in text
    assert w.last_cor_estimate["centroid_offset_px"] == pytest.approx(TRUE_OFFSET, abs=0.3)
    assert w.use_estimate_button.isEnabled()
    assert w.worker is None and w.estimate_cor_button.isEnabled()

    w.use_estimate_button.click()
    assert w.cor_set_radio.isChecked()
    assert w.cor_top_input.value() == pytest.approx(w.last_cor_estimate["centroid_offset_px_unbinned"], abs=1e-6)


# ------------------------------------------------------------------ preview
def test_preview_shows_a_slice_and_reports_size_and_cor(window):
    w = window
    quick_settings(w)
    w.preview_button.click()
    r = w.preview_result
    assert r is not None and r.image.shape == (T.NU // 2, T.NU // 2)
    assert w.original_pixmap.shape == r.image.shape                  # preview is in the viewer
    assert "Preview" in w.slice_label.text()
    text = w.preview_status.text()
    assert "COR offset" in text and "voxel" in text and "field of view" in text
    assert r.cor_offset_px_unbinned == pytest.approx(TRUE_OFFSET, abs=0.3)
    assert w.approve_button.isEnabled() and not w.reconstruct_button.isEnabled()
    assert w.grey_max_input.value() > w.grey_min_input.value()       # automatic window was filled in
    assert w.worker is None


def test_slice_height_moves_the_preview_row(window):
    w = window
    quick_settings(w)
    w.slice_height_input.setValue(40)
    w.preview_button.click()
    assert w.preview_result.row_unbinned == 40
    assert w.preview_result.z_mm == pytest.approx((31.5 - 20) * 0.2)   # binned row 20 of 64, 0.2 mm


def test_approve_then_reconstruct_then_autosave(window, tmp_path):
    w = window
    quick_settings(w)
    w.all_slices_checkbox.setChecked(False)
    w.z_start_input.setValue(28)
    w.z_end_input.setValue(36)
    w.format_float_checkbox.setChecked(True)

    preview_and_approve(w)
    assert w.reconstruct_button.isEnabled()
    assert "Approved" in w.approval_label.text()

    w.reconstruct_button.click()

    r = w.recon_result
    assert r is not None and r.volume.shape == (8, T.NU // 2, T.NU // 2)
    assert r.cor_info["method"] == "set by user"                     # uses what was approved
    assert r.cor_info["offset_from_centre_binned_px"] * 2 == pytest.approx(w.approved_offset, abs=1e-6)
    assert r.settings_log["settings"]["mask_radius_percent"] == 100.0
    assert (w.slice_slider._min, w.slice_slider._max) == (0, 7)
    assert "z =" in w.slice_label.text()
    assert r.volume[4][disc(T.NU // 2, r.voxel_mm)].mean() == pytest.approx(T.MU1, rel=0.08)
    assert w.progress_bar.value() == w.progress_bar.maximum()
    assert w.worker is None and w.reconstruct_button.isEnabled() and not w.cancel_button.isEnabled()

    out = tmp_path / "out"
    names = sorted(p.name for p in out.iterdir())
    assert "scan_stack.tif" in names and "scan_stack_f32.tif" in names and "scan_recon_settings.json" in names
    assert tifffile.imread(out / "scan_stack_f32.tif").shape == (8, T.NU // 2, T.NU // 2)

    # slice heights follow the detector rows requested (binned rows 0.2 mm, centre 31.5)
    w.display_reconstruction_slice(0)
    assert "z = +0.700 mm" in w.slice_label.text()
    w.display_reconstruction_slice(7)
    assert "z = -0.700 mm" in w.slice_label.text()


def test_saved_grey_window_is_the_one_on_screen(window, tmp_path):
    w = window
    quick_settings(w)
    w.all_slices_checkbox.setChecked(False)
    w.z_start_input.setValue(30)
    w.z_end_input.setValue(34)
    preview_and_approve(w)
    w.grey_min_input.setValue(0.0)
    w.grey_max_input.setValue(0.2)
    assert not w.grey_auto
    w.reconstruct_button.click()
    import json
    log = json.loads((tmp_path / "out" / "scan_recon_settings.json").read_text())
    assert log["grey_mapping"]["lo_1_per_mm"] == pytest.approx(0.0)
    assert log["grey_mapping"]["hi_1_per_mm"] == pytest.approx(0.2)


def test_changing_a_setting_cancels_the_approval(window):
    w = window
    quick_settings(w)
    preview_and_approve(w)
    assert w.reconstruct_button.isEnabled()

    w.cutoff_input.setValue(0.6)

    assert w.approved_offset is None and not w.reconstruct_button.isEnabled()
    assert not w.approve_button.isEnabled()
    assert "Settings changed" in w.approval_label.text()

    w.preview_button.click()                     # previewing again restores the flow
    assert w.approve_button.isEnabled()


def test_grey_window_edit_and_reset(window):
    w = window
    quick_settings(w)
    w.preview_button.click()
    auto = (w.grey_min_input.value(), w.grey_max_input.value())
    assert w.grey_auto

    w.grey_max_input.setValue(auto[1] * 3)
    assert not w.grey_auto and w.approve_button.isEnabled()          # window edits don't cancel approval

    w.auto_window_button.click()
    assert w.grey_auto
    assert (w.grey_min_input.value(), w.grey_max_input.value()) == pytest.approx(auto)


# ------------------------------------------------------------ COR candidates
def test_choose_cor_by_eye(window):
    w = window
    quick_settings(w)
    w.cor_manual_radio.setChecked(True)
    w.slice_offset_input.setValue(TRUE_OFFSET + 4.0)
    w.candidate_spacing_input.setValue(2.0)

    w.candidates_button.click()

    assert len(w.candidates) == 9
    assert (w.candidate_slider._min, w.candidate_slider._max) == (0, 8)
    assert "(sharpest)" in w.candidate_label.text()
    best = w.candidates[w.best_candidate].offset_px_unbinned
    assert abs(best - TRUE_OFFSET) <= 2.0 + 1e-6
    assert w.original_pixmap.shape == (T.NU // 2, T.NU // 2)
    assert w.use_candidate_button.isEnabled()

    w.candidate_slider.setValue(0)
    assert "Candidate 1 / 9" in w.candidate_label.text()
    assert "(sharpest)" not in w.candidate_label.text() or w.best_candidate == 0

    w.candidate_slider.setValue(w.best_candidate)
    w.use_candidate_button.click()
    assert w.cor_set_radio.isChecked()
    assert w.cor_top_input.value() == pytest.approx(best)
    assert w.approved_offset is None                                   # must preview + approve again

    w.preview_button.click()
    assert w.preview_result.cor_method == "set by user"
    assert w.preview_result.cor_offset_px_unbinned == pytest.approx(best)


def test_manual_mode_uses_the_initial_offset_box(window):
    w = window
    w.cor_auto_radio.setChecked(False)
    w.cor_manual_radio.setChecked(True)
    w.slice_offset_input.setValue(7.5)
    s = w.read_settings()
    assert s.cor_mode == "value" and s.cor_offset_px == pytest.approx(7.5)


def test_set_value_mode_uses_the_boxes(window):
    w = window
    w.cor_auto_radio.setChecked(False)
    w.cor_set_radio.setChecked(True)
    w.cor_top_input.setValue(3.0)
    w.cor_bottom_input.setValue(3.6)
    s = w.read_settings()
    assert s.cor_mode == "value" and s.cor_offset_px == pytest.approx(3.3)


def test_dual_slice_modes_are_disabled(window):
    assert not window.dual_upper_radio.isEnabled() and not window.dual_lower_radio.isEnabled()


# ------------------------------------------------------- failure / cancel / busy
def test_preview_failure_is_reported_and_gui_recovers(window, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("detector exploded")
    monkeypatch.setattr(jobs, "preview_slice", boom)
    window.preview_button.click()
    assert kinds() == ["critical"] and "detector exploded" in fake_pyside.QMessageBox.calls[0][1][2]
    assert window.worker is None and window.preview_button.isEnabled()
    assert not window.approve_button.isEnabled()


def test_reconstruction_failure_is_reported_and_gui_recovers(window, monkeypatch):
    quick_settings(window)
    preview_and_approve(window)
    monkeypatch.setattr(jobs, "run_reconstruction", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    window.reconstruct_button.click()
    assert kinds() == ["critical"] and window.worker is None and window.reconstruct_button.isEnabled()


def test_cancel_button_path(window, monkeypatch):
    quick_settings(window)
    preview_and_approve(window)

    def slow_job(projection_set, xtekct, settings, progress=None, cancelled=None):
        window.cancel_button.click()                # user presses Cancel mid-run
        if cancelled():
            raise jobs.JobCancelled()
        raise AssertionError("cancel flag was not seen")
    monkeypatch.setattr(jobs, "run_reconstruction", slow_job)
    window.reconstruct_button.click()
    assert window.progress_label.text() == "Cancelled"
    assert window.recon_result is None and window.worker is None


def test_cannot_load_another_scan_while_busy(window):
    window.worker = object()
    window.select_xtekct_file()
    assert kinds() == ["information"]


def test_bad_scan_shows_error_and_keeps_old_state(window, tmp_path):
    bad = tmp_path / "empty.xtekct"
    bad.write_text("")
    fake_pyside.QFileDialog.next_open = str(bad)
    before = window.projection_set
    window.select_xtekct_file()
    assert kinds()[-1] == "critical"
    assert window.projection_set is before


def test_loading_a_new_scan_clears_the_old_approval(window, scan_folder):
    quick_settings(window)
    preview_and_approve(window)
    fake_pyside.QFileDialog.next_open = str(scan_folder / "scan.xtekct")
    window.select_xtekct_file()
    assert window.approved_offset is None and window.preview_result is None
    assert not window.reconstruct_button.isEnabled()


def test_save_button_without_formats_warns(window):
    quick_settings(window, binning=4)
    preview_and_approve(window)
    window.reconstruct_button.click()
    assert window.recon_result is not None
    fake_pyside.QMessageBox.calls.clear()
    window.format_stack_checkbox.setChecked(False)
    window.save_button.click()
    assert kinds() == ["information"]
