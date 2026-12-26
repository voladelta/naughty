"""Drift mask equivalence at the small-portfolio cutoff and numerical boundaries."""

import numpy as np
import pytest

from naughty.compiler._primitives import _QTY_EPS
from naughty.compiler.oms_mode_b import LegDisposition, _ModeBExecutor, _ModeBScratch
from naughty.expr import close
from naughty.strategy import DriftMode, WeightsSpec


def _reference_mask(spec: WeightsSpec, sc: _ModeBScratch) -> np.ndarray:
    """Original full-array calculation, including NumPy's L1 reduction order."""
    delta = np.abs(sc.eff_weights - sc.actual_weights)
    active = sc.disposition != LegDisposition.SKIP
    forced = sc.disposition == LegDisposition.FORCE_FLATTEN
    if spec.always_close_zero:
        forced |= (
            active & (np.abs(sc.eff_weights) <= _QTY_EPS) & (np.abs(sc.signed_qtys) > _QTY_EPS)
        )
    if spec.drift_mode is DriftMode.BASKET_L1:
        total = float(delta[active].sum())
        threshold = max(spec.drift, spec.rel_drift * float(np.abs(sc.eff_weights[active]).sum()))
        return active if total >= threshold and total > _QTY_EPS else forced
    threshold = np.maximum(spec.drift, spec.rel_drift * np.abs(sc.eff_weights))
    exceeds = active & (delta >= threshold) & (delta > _QTY_EPS)
    if spec.drift_mode is DriftMode.BASKET_MAX:
        return active if exceeds.any() else forced
    return forced | exceeds


@pytest.mark.parametrize("mode", list(DriftMode))
@pytest.mark.parametrize("always_close_zero", [True, False])
def test_rebalance_mask_matches_vector_reference(mode: DriftMode, always_close_zero: bool) -> None:
    rng = np.random.default_rng(273)
    values = [0.0, _QTY_EPS, np.nextafter(_QTY_EPS, np.inf), 0.125, -0.125, 0.25, -0.25]
    for size in (1, 2, 8, 24, 25, 64, 257):
        sc = _ModeBScratch.allocate(size)
        for drift, rel in ((0.0, 0.0), (0.125, 0.0), (0.0, 0.5), (0.125, 0.5), (100.0, 1.0)):
            spec = WeightsSpec(
                expr=close,
                drift_mode=mode,
                drift=drift,
                rel_drift=rel,
                always_close_zero=always_close_zero,
            )
            for _ in range(10):
                sc.eff_weights[:] = rng.choice(values, size)
                sc.actual_weights[:] = rng.choice(values, size)
                sc.signed_qtys[:] = rng.choice(values, size)
                sc.disposition[:] = rng.integers(0, 3, size)
                expected = _reference_mask(spec, sc)
                actual = _ModeBExecutor._compute_rebalance_mask(spec, sc)
                np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("mode", list(DriftMode))
def test_force_only_does_not_unlock_other_legs(mode: DriftMode) -> None:
    spec = WeightsSpec(expr=close, drift_mode=mode, drift=0.25)
    sc = _ModeBScratch.allocate(4)
    sc.disposition[:] = [
        LegDisposition.FORCE_FLATTEN,
        LegDisposition.SKIP,
        LegDisposition.EVALUATE,
        LegDisposition.EVALUATE,
    ]
    sc.actual_weights[:] = [0.0, 1.0, 0.0, 0.0]
    sc.signed_qtys[:] = [0.0, 1.0, 1.0, 0.0]
    mask = _ModeBExecutor._compute_rebalance_mask
    np.testing.assert_array_equal(mask(spec, sc), [True, False, True, False])
    sc.eff_weights[3] = 0.25
    np.testing.assert_array_equal(mask(spec, sc), [True, False, True, True])
    sc.disposition.fill(LegDisposition.SKIP)
    np.testing.assert_array_equal(mask(spec, sc), [False] * 4)
