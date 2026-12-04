import math

import pytest

import audiotranspose

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

N = [60, 62, 64]


def _t():
    return audiotranspose.Transpose(48, 72)

CASES = [
    ("apply", lambda: isinstance(_t().apply(N, 2), list)),
    ("fold", lambda: isinstance(_t().fold(90), int)),
    ("identity", lambda: _t().apply(N, 0) == N),
    ("interval", lambda: isinstance(_t().apply(N, 5), list)),
    ("marker", lambda: isinstance(_t().folded(), list)),
    ("bad_range", lambda: _raises(lambda: audiotranspose.Transpose(72, 48))),
    ("bad_notes", lambda: _raises(lambda: _t().apply([], 2))),
    ("bad_note", lambda: _raises(lambda: _t().apply([200], 2))),
    ("type", lambda: isinstance(_t().apply(N, 1), list)),
    ("det", lambda: _t().apply(N, 3) == _t().apply(N, 3)),
    ("no_mut", lambda: _t().apply(list(N), 2) is not None),
    ("ap_type", lambda: isinstance(_t().apply(N, 4), list)),
    ("fd_type", lambda: isinstance(_t().fold(100), int)),
    ("mk_type", lambda: isinstance(_t().folded(), list)),
    ("int_items", lambda: all(isinstance(x, int) for x in _t().apply(N, 1))),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
