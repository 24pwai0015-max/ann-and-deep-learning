"""Exercise real B replay and verify that it cannot pass as independent data."""
import json
from pathlib import Path
import pytest
from validate_trace import evaluate, validate, battery_table

def test_trace_guard_and_parity():
    b=battery_table("b")[1]
    with pytest.raises(ValueError,match="overlap"):
        validate(b)
    with pytest.raises(ValueError,match="10 Hz"):
        validate(b.drop(b.index[200]))
    with pytest.raises(ValueError,match="6001"):
        validate(b.iloc[:500])
    replay=evaluate(b)["balanced"]
    expected=json.loads(Path("phase2d-results/blend.json").read_text())["routine_b"]
    for k in ("mae","rmse"):
        assert replay[k]==pytest.approx(expected[k],abs=1e-6)
    assert replay["alerts"]==expected["alerts"]
