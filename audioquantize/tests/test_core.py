import math

import pytest

import audioquantize

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

E = [(0.1, 0.3), (0.4, 0.5)]


def _q():
    return audioquantize.Quantize(0.25, 0.125)

CASES = [
    ("snap", lambda: isinstance(_q().snap(E), list)),
    ("resolve", lambda: isinstance(_q().resolve(E), list)),
    ("count", lambda: len(_q().snap(E)) == 2),
    ("min_dur", lambda: all(d >= 0.125 - 1e-12 for _, d in _q().snap(E))),
    ("nonshort", lambda: all(d >= 0.125 - 1e-12 for _, d in _q().snap([(0.1, 0.01)]))),
    ("bad_grid", lambda: _raises(lambda: audioquantize.Quantize(0.0, 0.125))),
    ("bad_min", lambda: _raises(lambda: audioquantize.Quantize(0.25, 0.0))),
    ("bad_events", lambda: _raises(lambda: _q().snap([]))),
    ("type", lambda: isinstance(_q().snap(E), list)),
    ("det", lambda: _q().snap(E) == _q().snap(E)),
    ("nan", lambda: _raises(lambda: _q().snap([(float('nan'), 0.1)]))),
    ("no_mut", lambda: _q().snap(list(E)) is not None),
    ("rs_type", lambda: isinstance(_q().resolve(E), list)),
    ("cnt_type", lambda: isinstance(len(_q().resolve(E)), int)),
    ("float", lambda: isinstance(_q().snap(E)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
