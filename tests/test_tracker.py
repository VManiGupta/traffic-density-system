from app.tracker import IoUTracker, iou
from app.types import Detection


def det(x1, y1, x2, y2, cls_id=2, cls_name="car"):
    return Detection(x1, y1, x2, y2, 0.9, cls_id, cls_name)


def test_iou_basics():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert 0.0 < iou((0, 0, 10, 10), (5, 5, 15, 15)) < 1.0


def test_track_id_stable_across_frames():
    t = IoUTracker(max_age=5)
    r1 = t.update([det(100, 100, 160, 140)], 0.0)
    assert len(r1) == 1 and r1[0].track_id == 1

    r2 = t.update([det(102, 101, 162, 141)], 0.03)  # slight motion
    assert len(r2) == 1 and r2[0].track_id == 1     # same identity


def test_new_detection_gets_new_id():
    t = IoUTracker(max_age=5)
    t.update([det(0, 0, 50, 50)], 0.0)
    r = t.update([det(0, 0, 50, 50), det(300, 300, 350, 350)], 0.03)
    ids = {o.track_id for o in r}
    assert ids == {1, 2}


def test_lost_tracks_are_pruned_after_max_age():
    t = IoUTracker(max_age=1)
    r1 = t.update([det(0, 0, 50, 50)], 0.0)
    assert r1[0].track_id == 1

    r2 = t.update([det(200, 200, 250, 250)], 0.03)   # track 1 missed once
    assert {o.track_id for o in r2} == {2}           # but excluded from output

    r3 = t.update([det(201, 201, 251, 251)], 0.06)   # track 2 alive, 1 pruned
    assert {o.track_id for o in r3} == {2}

    r4 = t.update([], 0.09)                          # nothing detected
    assert r4 == []


def test_occlusion_does_not_duplicate_identity():
    """Two overlapping vehicles: brief overlap must not spawn a duplicate id."""
    t = IoUTracker(max_age=5, iou_threshold=0.1)
    t.update([det(0, 0, 50, 50), det(40, 0, 90, 50)], 0.0)
    r1 = t.update([det(2, 0, 52, 50), det(60, 0, 110, 50)], 0.03)
    r2 = t.update([det(4, 0, 54, 50), det(80, 0, 130, 50)], 0.06)
    assert len({o.track_id for o in r2}) == 2