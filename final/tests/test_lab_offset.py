"""lab_check.py offset: deciding whether the base check's offset is a fixed one, and in
which frame (synthetic rounds)."""
import numpy as np

from lab import lab_check as L

YAWS = (0.0, 95.0, 185.0, 270.0, 30.0)


def rounds(kind: str, seed: int = 1, yaws=YAWS):
    rng = np.random.default_rng(seed)
    out = []
    for yaw in yaws:
        a = np.radians(yaw)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        v = np.array([8.0, 6.0])
        w = {"world": v, "base": R @ v, "none": np.zeros(2),
             "random": rng.normal(0, 8, 2)}[kind] + rng.normal(0, 0.8, 2)
        out.append((w, R))
    return out


def verdict(kind, yaws=YAWS):
    r = rounds(kind, yaws=yaws)
    return L.offset_verdict(L.fit_offsets(r), L.largest_angle_gap(list(yaws)), len(r))[0]


def test_a_fixed_offset_is_found_in_its_frame():
    assert verdict("world") == "world"
    assert verdict("base") == "base"
    fit = L.fit_offsets(rounds("base"))["base"]["base_mm"]
    assert np.allclose(fit, (8, 6), atol=1.0)


def test_no_offset_and_a_changing_one():
    assert verdict("none") == "none"
    assert verdict("random") == "not fittable"


def test_too_few_angles_ask_for_more():
    assert verdict("base", yaws=(0.0, 20.0, 40.0, 60.0)) == "more data"
    assert verdict("base", yaws=(0.0, 90.0, 180.0)) == "more data"
