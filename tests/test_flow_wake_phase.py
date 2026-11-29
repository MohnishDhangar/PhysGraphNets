import numpy as np
import pytest

from physgraph.evaluation.flow_wake_lift import crossings, phase_metrics


def test_phase_fit_does_not_shift_locked_error_and_matches_repeated_crossings():
    t = np.linspace(0,2,401)
    r = np.sin(6*np.pi*t+.33)
    p = np.sin(6*np.pi*(t-.018)+.33)
    score = phase_metrics(t,r,p,1.)
    pairs = score["zero_crossings"]["pairs"]
    assert len(pairs)>8 and max(abs(q["offset_s"]-.018) for q in pairs)<1e-5
    assert score["diagnostic_offset"]["offset_s"] == pytest.approx(.018,abs=1e-5)
    assert score["diagnostic_offset"]["shifted_rms"] < .002
    assert score["same_time_rms"] == pytest.approx(np.sqrt(np.mean((p-r)**2)))


def test_crossings_count_exact_zero_once_and_reject_wrong_physical_grid():
    assert crossings([0.,1.,2.,3.],[-1.,0.,1.,1.]) == [
        dict(time=1.,direction=1,bracket=[0.,2.],bracket_width=2.)]
    with pytest.raises(ValueError,match="aligned"):
        phase_metrics([0.,1.,1.],[0.,1.,0.],[0.,1.,0.],1.)
