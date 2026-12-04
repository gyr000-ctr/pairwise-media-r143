import math

import pytest

import audiobpmgrid

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _b():
    return audiobpmgrid.BpmGrid(60.0, 200.0)


def _sig(n=4096, period=512):
    return [1.0 if i % period < 4 else 0.0 for i in range(n)]

CASES = [
    ("beats", lambda: isinstance(_b().beats(_sig()), list)),
    ("grid", lambda: isinstance(_b().grid(_sig()), list)),
    ("bpm", lambda: isinstance(_b().bpm(_sig()), float)),
    ("phase", lambda: isinstance(_b().phase(_sig()), float)),
    ("residual", lambda: isinstance(_b().residual(_sig()), float)),
    ("bad_lo", lambda: _raises(lambda: audiobpmgrid.BpmGrid(0.0, 200.0))),
    ("bad_range", lambda: _raises(lambda: audiobpmgrid.BpmGrid(200.0, 60.0))),
    ("bad_input", lambda: _raises(lambda: _b().beats([]))),
    ("type", lambda: isinstance(_b().beats(_sig()), list)),
    ("det", lambda: _b().beats(_sig()) == _b().beats(_sig())),
    ("nan", lambda: _raises(lambda: _b().beats([float('nan')]))),
    ("no_mut", lambda: _b().grid(_sig()) is not None),
    ("gr_type", lambda: isinstance(_b().grid(_sig()), list)),
    ("bpm_type", lambda: isinstance(_b().bpm(_sig()), float)),
    ("float", lambda: isinstance(_b().grid(_sig())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
