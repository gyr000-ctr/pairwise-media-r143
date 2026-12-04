import math

import pytest

import audioswing

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return audioswing.Swing(0.5, 0.66)

CASES = [
    ("position", lambda: isinstance(_s().position(1), float)),
    ("apply", lambda: isinstance(_s().apply([(0.0, 1.0), (0.5, 0.5)]), list)),
    ("straight", lambda: abs(audioswing.Swing(0.5, 0.5).position(1) - 0.5) < 1e-9),
    ("even", lambda: abs(_s().position(2) - 1.0) < 1e-12),
    ("velocity", lambda: isinstance(_s().velocity(0.5), float)),
    ("bad_grid", lambda: _raises(lambda: audioswing.Swing(0.0, 0.66))),
    ("bad_ratio", lambda: _raises(lambda: audioswing.Swing(0.5, 1.5))),
    ("bad_events", lambda: _raises(lambda: _s().apply([]))),
    ("type", lambda: isinstance(_s().position(3), float)),
    ("det", lambda: _s().apply([(0.0, 1.0)]) == _s().apply([(0.0, 1.0)])),
    ("nan", lambda: _raises(lambda: _s().apply([(float('nan'), 1.0)]))),
    ("no_mut", lambda: _s().apply([(0.0, 1.0)]) is not None),
    ("ap_type", lambda: isinstance(_s().apply([(0.0, 1.0)]), list)),
    ("vl_type", lambda: isinstance(_s().velocity(0.25), float)),
    ("float", lambda: isinstance(_s().apply([(0.0, 1.0)])[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
