import itertools
from statistics import NormalDist

import numpy as np
import pytest

import naughty as nt
from naughty.validation.runner import _summarize_mcpt_scores
from naughty.validation.stats import _score_cscv_direction


@pytest.mark.parametrize(("loss", "risk"), [(19.99, 0.0), (20.0, 1.0), (20.01, 1.0)])
def test_ruin_threshold_is_inclusive(loss: float, risk: float) -> None:
    result = nt.validation.trade_monte_carlo(
        [-loss], initial_capital=100, ruin_drawdown=0.2, n_sims=10
    )
    assert result.risk_of_ruin == risk


@pytest.mark.parametrize("loss", [-1.0, -1.2, -0.9999999])
def test_compounding_preserves_zero_and_tiny_balances(loss: float) -> None:
    returns = [loss] + [1.0] * 21
    expected = max(0.0, 1.0 + loss) * 2**21 - 1.0
    boot = nt.validation.block_bootstrap(
        returns, periods_per_year=22, method="circular", block_len=22, n_boot=10
    )
    assert boot.observed_cagr == pytest.approx(expected)
    assert boot.total_return_ci == pytest.approx((expected, expected))
    assert boot.observed_max_drawdown == pytest.approx(min(-loss, 1.0), abs=1e-12)
    stability = nt.validation.stability_report(returns, periods_per_year=22, n_blocks=1)
    assert stability.block_returns == pytest.approx((expected,))


def test_pbo_zero_balance_only_affects_splits_containing_the_loss() -> None:
    returns = np.zeros((48, 2))
    returns[:, 0] = 1.0
    returns[0, 0] = -1.0
    result = nt.validation.cscv_pbo(
        returns, periods_per_year=48, n_partitions=4, metric="total_return"
    )
    assert result.mean_is_score == pytest.approx((2**24 - 1) / 2)
    assert result.mean_oos_score == pytest.approx(-0.5)
    assert result.pbo == 1.0


@pytest.mark.parametrize("maximize", [True, False])
def test_undefined_permutations_cannot_improve_significance(maximize: bool) -> None:
    scores = np.array([np.nan, np.nan, 0.0])
    real = 1.0 if maximize else -1.0
    assert _summarize_mcpt_scores(real, scores, should_maximize=maximize) == (0.5, 0.0, 1.0)
    assert _summarize_mcpt_scores(real, scores[:2], should_maximize=maximize) == (1.0, 0.0, 0.0)


@pytest.mark.parametrize("draws", [1, 3, 7, 10])
def test_identical_candidates_never_get_a_search_bonus(draws: int) -> None:
    result = nt.validation.rademacher_complexity(
        np.ones((3, 2)), periods_per_year=1, metric="mean_return", n_draws=draws, seed=1
    )
    assert result.rademacher == result.mc_std_error == 0.0
    assert result.best_observed == result.best_adjusted


@pytest.mark.parametrize("metric", ["mean_return", "sharpe"])
def test_rademacher_incomplete_block_cannot_change_winner_or_bound(metric) -> None:
    x = np.array([[0.01, 0.0], [0.0, -0.01]] * 2 + [[-2.0, 5.0]])
    complete, extra = (
        nt.validation.rademacher_complexity(
            data, periods_per_year=1, metric=metric, block_len=2, kappa=1, n_draws=40
        )
        for data in (x[:4], x)
    )
    assert extra == complete
    assert extra.n_obs == 4


def test_violated_score_bound_is_not_reported_as_valid() -> None:
    result = nt.validation.rademacher_complexity(
        np.ones((4, 1)), periods_per_year=1, metric="mean_return", kappa=0.001
    )
    assert result.kappa_satisfied is False
    assert result.best_lower_bound is None
    assert "(VIOLATED)" in result.summary()


@pytest.mark.parametrize("metric", ["sharpe", "total_return"])
def test_pbo_sparse_winners_share_each_split(metric):
    paths = np.zeros((64, 2))
    paths[0] = [0.01, -0.01]
    for data in (paths, paths[:, ::-1], np.asfortranarray(paths)):
        result = nt.validation.cscv_pbo(data, periods_per_year=252, metric=metric)
        assert result.n_combinations == 12870
        assert result.pbo == pytest.approx(0.5)
        assert result.tie_frequency == result.to_dict()["tie_frequency"] == 0.5
        assert result.prob_oos_loss == 0.25
        assert result.mean_oos_score == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("metric", ["sharpe", "total_return"])
@pytest.mark.parametrize("limit", [17, 13000])
def test_pbo_permutations_and_memory_layout(metric, limit):
    paths = np.zeros((64, 5))
    paths[0, :2] = 0.02
    paths[4, 2] = -0.03
    paths[20, 3] = 0.01
    paths[36, 4] = 0.04

    def score(data):
        return nt.validation.cscv_pbo(
            data, periods_per_year=252, metric=metric, max_combinations=limit, seed=13
        )

    expected = score(paths)
    assert expected.tie_frequency > 0
    for perm in np.random.default_rng(42).permuted(np.tile(np.arange(5), (6, 1)), axis=1):
        assert score(paths[:, perm]) == expected
    duplicate = score(np.repeat(paths[:, :1], 3, axis=1))
    assert duplicate.tie_frequency == 1 and duplicate.pbo == 0.5


def test_pbo_average_indicators_before_aggregating():

    # Two tied losers and one winner. One split still gets exactly one vote.
    _, oos, _, pbo, loss, tied = _score_cscv_direction(
        np.array([[1.0, 1.0, 0.0, 0.0, 1.0]]), np.array([[-2.0, -2.0, 0.0, 1.0, 10.0]])
    )
    assert tied[0]
    assert oos[0] == pytest.approx(2)
    assert pbo[0] == loss[0] == pytest.approx(2 / 3)


def _exhaustive_reference(paths, partitions, metric):
    # Direct observation-level oracle. No block moments or complement subtraction.
    choices = np.array(list(itertools.combinations(range(partitions), partitions // 2)))
    mask = np.zeros((len(choices), partitions), dtype=bool)
    np.put_along_axis(mask, choices, True, axis=1)
    blocks = np.array_split(np.arange(len(paths)), partitions)
    scores = []
    for side in (mask, ~mask):
        # Test cases here have equal length blocks.
        raw = paths[np.array(blocks)[np.nonzero(side)[1]].reshape(len(choices), -1)]
        if metric == "sharpe":
            scores.append(raw.mean(axis=1) / raw.std(axis=1, ddof=1) * np.sqrt(252.0))
        else:
            scores.append(np.prod(1 + raw, axis=1) - 1)
    inside, outside = scores
    winners = inside == inside.max(axis=1, keepdims=True)
    # Compare each OOS score to all others. Equal counts on either side
    # correspond to a central midrank even when several strategies tie.
    other = outside[:, None, :]
    score = outside[:, :, None]
    above = (other > score).sum(axis=2)
    below = (other < score).sum(axis=2)
    penalty = (above > below) + 0.5 * (above == below)
    return (
        np.mean((winners * penalty).sum(axis=1) / winners.sum(axis=1)),
        np.mean(winners.sum(axis=1) > 1),
    )


@pytest.mark.parametrize("metric", ["sharpe", "total_return"])
def test_pbo_against_exhaustive_subsets_and_rotations(metric):
    rng = np.random.default_rng(0)
    x = np.repeat(rng.normal(0, 0.01, 64)[:, None], 2, axis=1)
    x[0, 0] += 0.001
    expected, ties = _exhaustive_reference(x, 16, metric)
    assert expected == ties == 0.5
    for rotation in range(0, 64, 4):
        result = nt.validation.cscv_pbo(
            np.roll(x, rotation, axis=0), metric=metric, periods_per_year=252
        )
        assert result.pbo == expected and result.tie_frequency == ties
    x = rng.normal(0, 0.01, (64, 5))
    expected, ties = _exhaustive_reference(x, 8, metric)
    result = nt.validation.cscv_pbo(x, metric=metric, n_partitions=8, periods_per_year=252)
    assert result.pbo == pytest.approx(expected)
    assert result.tie_frequency == ties


def test_cscv_tolerance_preserves_material_winner():
    inside = np.array([[1.0, np.nextafter(1.0, 2.0)], [1.0, 1.0 + 1e-10]])
    outside = np.array([[2.0, 1.0], [2.0, 1.0]])
    *_, below, _, tied = _score_cscv_direction(inside, outside)
    assert tied.tolist() == [True, False]
    assert below.tolist() == [0.5, 1.0]


def test_block_length_responds_to_serial_dependence():
    raw = np.random.default_rng(9).normal(0, 0.001, 512)
    persistent = raw.copy()
    for i in range(1, len(raw)):
        persistent[i] += 0.8 * persistent[i - 1]
    length = nt.validation.dependence_block_length
    assert length(raw) < length(persistent) == length(-persistent * 50)
    report = nt.validation.block_bootstrap(
        persistent, periods_per_year=252, method="moving", block_len="auto", n_boot=100
    )
    assert report.block_len == length(persistent)
    assert report.method == "moving"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_pbo_missing_data_is_explicit(bad):
    x = np.random.default_rng(777).normal(0, 0.01, (24, 4))
    x[3, 1] = bad

    def score(matrix, **kwargs):
        return nt.validation.cscv_pbo(matrix, periods_per_year=252, **kwargs)

    with pytest.raises(nt.InvalidExprError, match="Nonfinite"):
        score(x)
    with pytest.raises(nt.InvalidExprError, match="missing"):
        score(x, missing="ignore")
    assert score(x, missing="drop") == score(np.delete(x, 3, axis=0))
    assert score(x, missing="zero") == score(np.where(np.isfinite(x), x, 0))
    assert not np.isfinite(x[3, 1])
    with pytest.raises(nt.InvalidExprError, match="8 observations"):
        score(x[:8], missing="drop")


def test_block_length_scans_delayed_and_declared_lags():
    x = np.random.default_rng(123).normal(size=256)
    for i in range(5, len(x)):
        x[i] += 0.8 * x[i - 5]
    profile = nt.validation.dependence_profile(x)
    assert {5, 10, 15} <= set(profile["detected_lags"])
    assert profile["block_length"] >= 30
    assert nt.validation.dependence_block_length(x, known_lags=[28]) >= 56
    assert nt.validation.dependence_profile(x, known_lags=[40])["capped"]
    for lag in (-1, True, 256):
        with pytest.raises(nt.InvalidExprError):
            nt.validation.dependence_block_length(x, known_lags=[lag])


def test_pbo_sharpe_scale_invariance_and_constant_columns():
    rng = np.random.default_rng(0)
    base = rng.normal(0.001, 0.01, (64, 4))
    expected = nt.validation.cscv_pbo(base, periods_per_year=252, metric="sharpe")
    tiny = nt.validation.cscv_pbo(base * 1e-14, periods_per_year=252, metric="sharpe")
    huge = nt.validation.cscv_pbo(base * 1e160, periods_per_year=252, metric="sharpe")
    assert tiny.pbo == pytest.approx(expected.pbo)
    assert huge.pbo == pytest.approx(expected.pbo)
    assert tiny.mean_is_score == pytest.approx(expected.mean_is_score)
    assert huge.mean_is_score == pytest.approx(expected.mean_is_score)
    # Constant non-power-of-two returns with uneven partition sizes must stay zero-variance ties.
    const_uneven = np.full((65, 2), 1e6 + 0.3)
    const_uneven[:, 1] = 1e6 + 1.3
    const = nt.validation.cscv_pbo(const_uneven, periods_per_year=252, metric="sharpe")
    assert const.mean_is_score == 0.0
    assert const.pbo == 0.5
    assert const.tie_frequency == 1.0


@pytest.mark.parametrize("n", [256, 2000])
def test_dependence_profile_fft_matches_direct(n):
    rng = np.random.default_rng(42 + n)
    x = rng.normal(0, 0.01, n)
    for i in range(5, n):
        x[i] += 0.7 * x[i - 5]
    profile = nt.validation.dependence_profile(x)
    # Direct dot-product reference over the exact same scanned lags.
    horizon = min(n - 1, int(np.ceil(np.sqrt(n))))
    screen = min(n - 1, 2 * horizon)
    scanned = list(range(1, screen + 1))
    screen_threshold = NormalDist().inv_cdf(1 - 0.05 / (4 * len(scanned))) / np.sqrt(n)
    scaled = x / max(float(np.abs(x).max()), np.finfo(float).tiny)
    centered = scaled - scaled.mean()
    detected = set()
    for series in (centered, np.abs(centered) - np.abs(centered).mean()):
        energy = float(series @ series)
        for lag in scanned:
            if abs(float(series[:-lag] @ series[lag:]) / energy) > screen_threshold:
                detected.add(lag)
    assert profile["detected_lags"] == sorted(detected)
