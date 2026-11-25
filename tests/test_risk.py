import numpy as np
import pytest

from phishguard.risk.calibration import Calibrator, fit_calibrator, select_and_fit
from phishguard.risk.policy import LEGIT, PHISH, UNCERTAIN, RiskPolicy, fit_policy, wilson_upper


def _scores(n=4000, seed=0):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 2, n)
    z = np.where(y == 1, rng.normal(1.5, 1.2, n), rng.normal(-1.5, 1.2, n))
    return 1 / (1 + np.exp(-z)), y


def test_wilson_upper_basic():
    assert wilson_upper(0, 300, 0.95) < 0.01
    assert wilson_upper(0, 10, 0.95) > 0.1
    assert wilson_upper(5, 100, 0.95) > 0.05


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrator_roundtrip_and_monotone(method):
    p, y = _scores()
    cal = fit_calibrator(p, y, method)
    restored = Calibrator.from_dict(cal.to_dict())
    grid = np.linspace(0, 1, 101)
    out = restored.predict(grid)
    assert np.allclose(out, cal.predict(grid))
    assert (np.diff(out) >= -1e-12).all() and out.min() > 0 and out.max() < 1


def test_auto_selection_returns_scores():
    p, y = _scores()
    cal, scores = select_and_fit(p, y, "auto", cv_folds=3)
    assert set(scores) == {"sigmoid", "isotonic"} and cal.method in scores


def test_policy_respects_error_bounds_on_fit_data():
    p, y = _scores()
    pol = fit_policy(p, y, max_error_legitimate=0.05, max_error_phishing=0.05, confidence=0.95)
    d = pol.decide(p)
    assert pol.t_high is not None and pol.t_low is not None
    assert (d == UNCERTAIN).any()
    phish_zone = d == PHISH
    legit_zone = d == LEGIT
    assert (y[phish_zone] == 0).mean() <= 0.05 and (y[legit_zone] == 1).mean() <= 0.05


def test_policy_unreachable_target_gives_no_zone():
    p, y = _scores(n=50)
    pol = fit_policy(p, y, max_error_legitimate=1e-6, max_error_phishing=1e-6)
    assert pol.t_high is None and pol.t_low is None
    assert set(pol.decide(p)) == {UNCERTAIN}


def test_policy_serialization_and_levels():
    pol = RiskPolicy(0.1, 0.9, 0.01, 0.01, 0.95)
    again = RiskPolicy.from_dict(pol.to_dict())
    assert list(again.decide(np.array([0.05, 0.5, 0.95]))) == [LEGIT, UNCERTAIN, PHISH]
    assert [pol.risk_level(x) for x in (LEGIT, UNCERTAIN, PHISH)] == ["low", "medium", "high"]


def test_collapsed_zones_flagged():
    p = np.array([0.1, 0.2, 0.8, 0.9] * 200)
    y = np.array([0, 0, 1, 1] * 200)
    pol = fit_policy(p, y, max_error_legitimate=0.05, max_error_phishing=0.05)
    assert pol.t_low is not None and pol.t_high is not None
    assert pol.t_low <= pol.t_high
