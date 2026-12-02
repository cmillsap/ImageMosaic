"""
Tests for the canvas views: the finished mosaic panel and the grid preview.
"""

import os

import pytest
from PIL import Image

# Qt needs an offscreen platform plugin under CI / headless runs.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QPalette, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from result_viewer import (FOCUS_RING_PX, GridPreview, MAX_ZOOM, VIEW_KEYS,
                           ResultPanel, ZOOM_STEP, load_pixmap)
from ui_support import contrast_ratio


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "mosaic.png"
    Image.new('RGB', (2000, 1000), (10, 200, 30)).save(path)
    return str(path)


@pytest.fixture
def viewer(qapp, image_path):
    v = ResultPanel()
    v.resize(900, 900)
    v.show()
    v.show_result(image_path, "9 tiles placed")
    qapp.processEvents()
    yield v
    v.close()


def test_load_pixmap_reads_the_image(qapp, image_path):
    pixmap = load_pixmap(image_path)
    assert (pixmap.width(), pixmap.height()) == (2000, 1000)


def test_load_pixmap_missing_file_is_null(qapp, tmp_path):
    assert load_pixmap(str(tmp_path / "nope.png")).isNull()


def test_opens_fitted_to_the_window(viewer):
    view = viewer.view
    assert view is not None
    assert view.zoom < 1.0
    assert view.zoom == pytest.approx(view.min_zoom(), rel=0.02)


def test_zoom_in_and_back_out_to_fit(viewer):
    view = viewer.view
    fitted = view.zoom
    view.zoom_by(2)
    assert view.zoom == pytest.approx(fitted * 2)
    view.zoom_by(0.01)
    assert view.zoom == pytest.approx(fitted, rel=0.02)


def test_zoom_is_capped(viewer):
    viewer.view.actual_size()
    for _ in range(50):
        viewer.view.zoom_by(2)
    assert viewer.view.zoom == pytest.approx(MAX_ZOOM)


def test_actual_size_is_one_to_one(viewer):
    viewer.view.actual_size()
    assert viewer.view.zoom == 1.0


def test_unreadable_image_shows_a_message(qapp, tmp_path):
    v = ResultPanel()
    v.show_result(str(tmp_path / "missing.png"))
    assert v.view is None
    assert v.fit_btn.isEnabled() is False
    v.close()


def test_summary_is_shown(viewer, image_path):
    text = viewer.info_label.text()
    assert image_path in text and "9 tiles placed" in text


def test_empty_panel_has_nothing_to_act_on(qapp):
    v = ResultPanel()
    assert v.view is None
    assert v.folder_btn.isEnabled() is False
    v.close()


def test_a_second_result_replaces_the_first(viewer, tmp_path, qapp):
    other = tmp_path / "second.png"
    Image.new('RGB', (300, 600), (0, 0, 0)).save(other)
    viewer.show_result(str(other))
    qapp.processEvents()
    rect = viewer.view.sceneRect()
    assert (rect.width(), rect.height()) == (300, 600)


# ============================================================================
# Keyboard control of the views
# ============================================================================

def centre_in_scene(view):
    return view.mapToScene(view.viewport().rect().center())


def test_plus_and_minus_zoom(viewer):
    view = viewer.view
    fitted = view.zoom
    QTest.keyClick(view, Qt.Key.Key_Plus)
    assert view.zoom == pytest.approx(fitted * ZOOM_STEP)
    QTest.keyClick(view, Qt.Key.Key_Equal)   # + without Shift
    assert view.zoom == pytest.approx(fitted * ZOOM_STEP ** 2)
    QTest.keyClick(view, Qt.Key.Key_Minus)
    assert view.zoom == pytest.approx(fitted * ZOOM_STEP)


def test_zero_fits_and_one_is_actual_size(viewer):
    view = viewer.view
    fitted = view.zoom
    QTest.keyClick(view, Qt.Key.Key_1)
    assert view.zoom == 1.0
    QTest.keyClick(view, Qt.Key.Key_0)
    assert view.zoom == pytest.approx(fitted)


def test_keyboard_zoom_keeps_the_middle_in_place(viewer):
    view = viewer.view
    QTest.keyClick(view, Qt.Key.Key_1)
    view.centerOn(QPointF(700, 400))
    before = centre_in_scene(view)
    QTest.keyClick(view, Qt.Key.Key_Plus)
    after = centre_in_scene(view)
    assert after.x() == pytest.approx(before.x(), abs=2)
    assert after.y() == pytest.approx(before.y(), abs=2)


def test_arrow_keys_pan(viewer):
    view = viewer.view
    QTest.keyClick(view, Qt.Key.Key_1)
    bar = view.horizontalScrollBar()
    start = bar.value()
    QTest.keyClick(view, Qt.Key.Key_Right)
    assert bar.value() > start


def test_view_takes_keyboard_focus(viewer):
    assert viewer.view.focusPolicy() & Qt.FocusPolicy.TabFocus


def test_focus_ring_shows_where_the_keyboard_is(viewer, qapp):
    view = viewer.view
    viewer.activateWindow()
    view.setFocus()
    qapp.processEvents()
    if not view.hasFocus():
        pytest.skip("platform won't give an offscreen window focus")
    highlight = view.palette().color(QPalette.ColorRole.Highlight)
    corner = view.viewport().grab().toImage().pixelColor(0, 0)
    assert corner == highlight

    view.clearFocus()
    qapp.processEvents()
    corner = view.viewport().grab().toImage().pixelColor(0, 0)
    assert corner != highlight


def test_panning_leaves_no_trails(viewer, qapp):
    """A pan must redraw the picture, not shift the old pixels, or the focus
    ring and smoothing seams are dragged across the image."""
    view = viewer.view
    viewer.activateWindow()
    view.setFocus()
    view.zoom_by(4)
    qapp.processEvents()
    view.repaint()
    for _ in range(5):
        view.horizontalScrollBar().setValue(
            view.horizontalScrollBar().value() + 37)
        view.verticalScrollBar().setValue(
            view.verticalScrollBar().value() + 23)
        qapp.processEvents()

    # What is actually on screen, not a fresh render as grab() gives.
    port = view.viewport()
    corner = port.mapTo(viewer, port.rect().topLeft())
    shown = qapp.primaryScreen().grabWindow(viewer.winId()).toImage().copy(
        corner.x(), corner.y(), port.width(), port.height())
    margin = FOCUS_RING_PX + 2
    for y in range(margin, shown.height() - margin, 3):
        for x in range(margin, shown.width() - margin, 3):
            c = shown.pixelColor(x, y)
            assert (abs(c.red() - 10) <= 20 and abs(c.green() - 200) <= 20
                    and abs(c.blue() - 30) <= 20), (x, y, c.name())


def test_keys_are_described_to_everyone(viewer):
    assert viewer.view.toolTip() == VIEW_KEYS
    assert viewer.view.accessibleDescription() == VIEW_KEYS


# ============================================================================
# Grid preview
# ============================================================================

@pytest.fixture
def preview(qapp):
    p = GridPreview()
    p.resize(600, 600)
    p.show()
    qapp.processEvents()
    yield p
    p.close()


@pytest.mark.parametrize("photo_color", ["white", "black", "#87ceeb"])
def test_grid_shows_on_any_photo(preview, qapp, photo_color):
    """A light line alone vanishes on a bright sky; the dark halo keeps it
    visible there, and the light line keeps it visible on a dark photo."""
    photo = QPixmap(300, 300)
    photo.fill(QColor(photo_color))
    preview.set_photo(photo)
    preview.set_grid(3, 3, 100, 100)
    qapp.processEvents()

    image = preview.viewport().grab().toImage()
    line_x = preview.mapFromScene(QPointF(100, 150)).x()
    y = preview.mapFromScene(QPointF(100, 150)).y()
    best = max(contrast_ratio(image.pixelColor(x, y), QColor(photo_color))
               for x in range(line_x - 2, line_x + 3))
    assert best >= 1.8


def test_photo_is_stretched_over_the_whole_grid(preview):
    """GuideImage stretches the guide to the grid, so the preview must too."""
    photo = QPixmap(400, 300)
    preview.set_photo(photo)
    preview.set_grid(60, 90, 100, 100)
    rect = preview.item.sceneBoundingRect()
    assert (rect.width(), rect.height()) == (6000, 9000)


def test_grid_change_rescales_the_photo(preview):
    preview.set_photo(QPixmap(400, 300))
    preview.set_grid(60, 90, 100, 100)
    preview.set_grid(50, 112, 120, 80)
    rect = preview.item.sceneBoundingRect()
    assert (rect.width(), rect.height()) == (6000, 8960)


def test_preview_stays_fitted(preview):
    preview.set_photo(QPixmap(400, 300))
    preview.set_grid(60, 90, 100, 100)
    assert preview.zoom == pytest.approx(preview.min_zoom(), rel=0.02)


def test_empty_grid_shows_the_photo_as_is(preview):
    preview.set_photo(QPixmap(400, 300))
    preview.set_grid(0, 0, 400, 400)
    rect = preview.item.sceneBoundingRect()
    assert (rect.width(), rect.height()) == (400, 300)


def test_grid_can_be_hidden(preview):
    preview.set_show_grid(False)
    assert preview.show_grid is False
