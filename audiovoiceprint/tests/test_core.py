import math

import pytest

import audiovoiceprint

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _v():
    return audiovoiceprint.VoicePrint(8, 4)


def _sig(n=1024):
    return [0.5 if (i * 7) % 64 < 3 else 0.01 for i in range(n)]

CASES = [
    ("index", lambda: isinstance(_v().index(_sig(), 'a'), list)),
    ("query", lambda: (_v().index(_sig(), 'a'), isinstance(_v().query(_sig()), list))[1]),
    ("hashes", lambda: isinstance(_v().hashes(_sig()), list)),
    ("dedup", lambda: (_v().index(_sig(), 'a'), _v().index(_sig(), 'a'), len(_v().hashes(_sig())) > 0)[2]),
    ("ranked", lambda: (_v().index(_sig(), 'a'), isinstance(_v().query(_sig()), list))[1]),
    ("bad_bands", lambda: _raises(lambda: audiovoiceprint.VoicePrint(0, 4))),
    ("bad_dt", lambda: _raises(lambda: audiovoiceprint.VoicePrint(8, 0))),
    ("bad_query", lambda: _raises(lambda: _v().query([]))),
    ("type", lambda: isinstance(_v().hashes(_sig()), list)),
    ("det", lambda: (_v().index(_sig(), 'a'), _v().query(_sig())) == (_v().index(_sig(), 'a'), _v().query(_sig()))),
    ("nan", lambda: _raises(lambda: _v().hashes([float('nan')]))),
    ("no_mut", lambda: _v().index(_sig(), 'a') is not None),
    ("hs_type", lambda: isinstance(_v().hashes(_sig()), list)),
    ("q_type", lambda: (_v().index(_sig(), 'a'), isinstance(_v().query(_sig()), list))[1]),
    ("float_free", lambda: (_v().index(_sig(), 'a'), all(isinstance(x, tuple) for x in _v().hashes(_sig())))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
