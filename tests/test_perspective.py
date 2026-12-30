import pytest

from app.perspective import PPMCalibrator


def test_base_ppm_at_reference_row():
    c = PPMCalibrator(reference_y_frac=0.5, lane_width_px=100,
                      lane_width_m=3.5, frame_height=1000)
    # reference_y = 500 -> ppm must equal lane_width_m / lane_width_px
    assert c.ppm_at(500) == pytest.approx(0.035)


def test_distant_pixels_cover_more_road():
    c = PPMCalibrator(reference_y_frac=0.5, lane_width_px=100,
                      lane_width_m=3.5, frame_height=1000)
    # horizon at row 0: half as far below it = twice the metres per pixel
    assert c.ppm_at(1000) == pytest.approx(0.5 * c.ppm_at(500))
    assert c.ppm_at(250) == pytest.approx(2 * c.ppm_at(500))


def test_to_meters_roundtrip():
    c = PPMCalibrator(reference_y_frac=0.5, lane_width_px=100,
                      lane_width_m=3.5, frame_height=1000)
    assert c.to_meters(100, 500) == pytest.approx(3.5)


def test_ppm_never_zero_or_negative():
    c = PPMCalibrator(frame_height=720)
    assert c.ppm_at(0) > 0
    assert c.ppm_at(-50) > 0


def test_invalid_geometry_rejected():
    with pytest.raises(ValueError):
        PPMCalibrator(lane_width_px=0)
    with pytest.raises(ValueError):
        PPMCalibrator(lane_width_m=-1)
    with pytest.raises(ValueError):
        PPMCalibrator(reference_y_frac=0)
    with pytest.raises(ValueError):
        PPMCalibrator(reference_y_frac=1.5)


def test_set_geometry_live_update():
    c = PPMCalibrator(reference_y_frac=0.5, lane_width_px=100,
                      lane_width_m=3.5, frame_height=1000)
    c.set_geometry(lane_width_px=200)
    assert c.ppm_at(500) == pytest.approx(0.0175)
    with pytest.raises(ValueError):
        c.set_geometry(reference_y_frac=2.0)