from app.types import TrackedObject
from app.violations import ViolationEngine


def obj(tid, cx, cy):
    return TrackedObject(tid, cx - 20, cy - 12, cx + 20, cy + 12, 0.9, 2, "car")


def make_engine(**overrides):
    defaults = dict(speed_limit_kmph=60.0, expected_direction="down",
                    frame_height=720.0, cooldown_s=10.0)
    defaults.update(overrides)
    return ViolationEngine(**defaults)


def test_overspeed_fires_then_respects_cooldown():
    eng = make_engine()
    objs = [obj(1, 100, 100)]
    v1 = eng.update(objs, 1.0, {1: 90.0}, [], {"A": "GREEN", "B": "RED"})
    assert len(v1) == 1
    assert v1[0]["type"] == "OVERSPEED"
    assert v1[0]["speed_kmph"] == 90.0

    v2 = eng.update(objs, 5.0, {1: 95.0}, [], {"A": "GREEN", "B": "RED"})
    assert v2 == []  # inside cooldown

    v3 = eng.update(objs, 20.0, {1: 95.0}, [], {"A": "GREEN", "B": "RED"})
    assert len(v3) == 1  # cooldown expired, fires again


def test_speed_below_limit_never_fires():
    eng = make_engine()
    v = eng.update([obj(1, 100, 100)], 1.0, {1: 59.0}, [],
                   {"A": "GREEN", "B": "RED"})
    assert v == []


def test_red_light_violation_on_crossing():
    eng = make_engine(enabled={"overspeed": False, "wrong_way": False,
                               "red_light": True})
    # "up" traffic belongs to approach B, which is RED
    v = eng.update([], 1.0, {}, [(1, "up", "car")], {"A": "GREEN", "B": "RED"})
    assert len(v) == 1
    assert v[0]["type"] == "RED_LIGHT"


def test_red_light_fires_once_per_track():
    eng = make_engine(enabled={"overspeed": False, "wrong_way": False,
                               "red_light": True})
    crossing = [(1, "up", "car")]
    v1 = eng.update([], 1.0, {}, crossing, {"A": "GREEN", "B": "RED"})
    v2 = eng.update([], 50.0, {}, crossing, {"A": "GREEN", "B": "RED"})
    assert len(v1) == 1 and v2 == []


def test_green_crossing_is_not_a_violation():
    eng = make_engine(enabled={"overspeed": False, "wrong_way": False,
                               "red_light": True})
    v = eng.update([], 1.0, {}, [(1, "up", "car")], {"A": "GREEN", "B": "GREEN"})
    assert v == []


def test_wrong_way_detection():
    eng = make_engine(enabled={"overspeed": False, "wrong_way": True,
                               "red_light": False})
    # expected flow is "down"; push a vehicle steadily upward
    eng.update([obj(1, 100, 500)], 0.0, {}, [], {"A": "GREEN", "B": "RED"})
    fired = False
    for i in range(1, 14):
        res = eng.update([obj(1, 100, 500 - i * 12)], float(i), {}, [],
                         {"A": "GREEN", "B": "RED"})
        if res:
            assert res[0]["type"] == "WRONG_WAY"
            fired = True
    assert fired


def test_correct_direction_never_flags_wrong_way():
    eng = make_engine(enabled={"overspeed": False, "wrong_way": True,
                               "red_light": False})
    for i in range(1, 14):
        res = eng.update([obj(1, 100, 200 + i * 12)], float(i), {}, [],
                         {"A": "GREEN", "B": "RED"})
        assert res == []


def test_disabled_rules_produce_nothing():
    eng = make_engine(enabled={"overspeed": False, "wrong_way": False,
                               "red_light": False})
    v = eng.update([obj(1, 100, 100)], 1.0, {1: 200.0},
                   [(1, "up", "car")], {"A": "GREEN", "B": "RED"})
    assert v == []