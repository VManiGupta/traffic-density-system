import pytest

from app.signals import SignalController


def test_basic_cycle_order():
    sc = SignalController(green_a=10, green_b=5, yellow=2)
    sc.update(0.0, 0)
    assert sc.approach_state("A") == "GREEN"
    assert sc.approach_state("B") == "RED"

    sc.update(10.0, 0)                      # A green expired
    assert sc.approach_state("A") == "YELLOW"
    assert sc.approach_state("B") == "RED"

    sc.update(12.0, 0)                      # A yellow expired
    assert sc.approach_state("A") == "RED"
    assert sc.approach_state("B") == "GREEN"


def test_adaptive_green_extension_for_main_approach():
    sc = SignalController(green_a=10, green_b=5, yellow=2)
    sc.update(0.0, 20)   # demand 20 -> extension min(15, 16) = 15s -> 25s total
    sc.update(12.0, 20)
    assert sc.approach_state("A") == "GREEN"  # still green past the base 10s


def test_extension_is_capped():
    sc = SignalController(green_a=10, green_b=5, yellow=2)
    sc.update(0.0, 10000)  # huge demand
    sc.update(25.0, 10000)  # 10 + 15 (cap) = 25 -> yellow now
    assert sc.approach_state("A") == "YELLOW"


def test_manual_override():
    sc = SignalController()
    sc.set_manual("RED", "GREEN")
    assert sc.approach_state("A") == "RED"
    assert sc.approach_state("B") == "GREEN"
    assert sc.state()["mode"] == "manual"

    sc.set_auto()
    assert sc.state()["mode"] == "auto"


def test_manual_rejects_invalid_states():
    sc = SignalController()
    with pytest.raises(ValueError):
        sc.set_manual("PURPLE", "RED")


def test_cycle_counter_increments():
    sc = SignalController(green_a=2, green_b=2, yellow=1)
    ts = 0.0
    for _ in range(13):  # full cycle = 2+1+2+1 = 6s -> 2 cycles in 12s
        ts += 1.0
        sc.update(ts, 0)
    assert sc.state()["cycle"] >= 2


def test_manual_freezes_cycle():
    sc = SignalController(green_a=2, yellow=1)
    sc.set_manual("GREEN", "RED")
    for i in range(1, 20):
        sc.update(float(i), 0)
    assert sc.approach_state("A") == "GREEN"  # unchanged despite time passing