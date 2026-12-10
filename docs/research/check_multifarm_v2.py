"""Synthetic algebra checks only. No forecasts, meter data, training or model claims.

Run: python docs/research/check_multifarm_v2.py    (Python 3 + NumPy)
Inputs are already site-interpolated scalar 100 m speeds [member, knot, farm].
This check covers temporal alignment, ranks, permutations and one-day scoring.
"""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal


def hourly(speed):
    x = np.asarray(speed, dtype=np.float64)
    if x.ndim != 3 or x.shape[:2] != (50, 9) or not np.isfinite(x).all():
        raise ValueError("Expected 50 members and 9 finite knots per site")
    k = np.arange(24) // 3
    a = ((np.arange(24) % 3 + 0.5) / 3)[None, :, None]
    return x[:, k] + a * (x[:, k + 1] - x[:, k])


def rank_edges(x):
    """Cross-farm blocks of Z.T @ Z, flattened index p = h*N + i."""
    m, h, n = x.shape
    v = x.reshape(m, h * n)
    # One-based midranks; direct pairwise counts are adequate for this tiny test.
    lower = (v[:, None] > v[None, :]).sum(axis=1)
    equal = (v[:, None] == v[None, :]).sum(axis=1)
    ranks = lower + (equal + 1) * 0.5
    centered = ranks - ranks.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    z = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
    sites = np.arange(h * n) % n
    return np.where(sites[:, None] != sites[None, :], z.T @ z, 0.0)


def scramble_sites(x, rng):
    """Apply an independent row permutation per site, fixed for all times."""
    y = np.empty_like(x)
    for i in range(x.shape[2]):
        perm = rng.permutation(len(x))
        y[:, :, i] = x[perm, :, i]
        assert_array_equal(y[np.argsort(perm), :, i], x[:, :, i])
    assert_array_equal(np.sort(x, axis=0), np.sort(y, axis=0))
    return y


def region_delta(x):
    # All farms use signed MW. Sum the same scenario before differencing.
    total = x.sum(axis=-1)
    return total[..., 3:] - total[..., :-3]


def crps(samples, truth):
    """Empirical CRPS with denominator 2*M**2, averaged over windows."""
    distance = np.abs(samples[:, None, :] - samples[None, :, :])
    return np.abs(samples - truth).mean() - 0.5 * distance.mean()


def main():
    rng = np.random.default_rng(702)
    speed = rng.uniform(1, 18, (50, 9, 4))
    x = hourly(speed)
    assert_allclose(x[:, 0], (5 * speed[:, 0] + speed[:, 1]) / 6)
    assert_allclose(x[:, -1], (speed[:, -2] + 5 * speed[:, -1]) / 6)
    for i in range(4):
        ref = np.interp(np.arange(24) + 0.5, 3 * np.arange(9), speed[0, :, i])
        assert_allclose(x[0, :, i], ref, atol=1e-12, rtol=0)
    r = rank_edges(x)
    assert r.shape == (96, 96)
    assert_allclose(r, r.T, atol=1e-12)
    assert_array_equal(r[2::4, 2::4], 0)
    assert_allclose(rank_edges(hourly(speed[rng.permutation(50)])), r, atol=1e-12)
    r_wrong = rank_edges(hourly(scramble_sites(speed, rng)))
    assert not np.allclose(r_wrong, r)
    assert_array_equal(rank_edges(hourly(np.full_like(speed, 7.3))), 0)

    low_high = np.repeat([6.0, 10.0], 25)
    twins = np.broadcast_to(low_high[:, None, None], (50, 9, 2)).copy()
    opposite = twins.copy()
    opposite[:, :, 1] = twins[::-1, :, 1]
    assert_array_equal(np.sort(twins, axis=0), np.sort(opposite, axis=0))
    for winds, rho, prob in ((twins, 1, 0.5), (opposite, -1, 0.0)):
        aligned = hourly(winds)
        assert_allclose(rank_edges(aligned)[0::2, 1::2], rho, atol=1e-12)
        assert (aligned < 8).all(axis=2).mean() == prob

    # Two equally likely synthetic regional ramp directions, perfectly aligned.
    slopes = np.repeat([-1.0, 1.0], 25)
    paths = 30.0 + slopes[:, None, None] * np.arange(24)[None, :, None] * np.ones(4)
    observed = paths[-1]
    delta, truth = region_delta(paths), region_delta(observed)
    assert delta.shape == (50, 21)
    assert_array_equal(truth, np.full(21, 12.0))
    assert_allclose(crps(delta, truth), 6.0)
    order = rng.permutation(50)
    assert_allclose(crps(region_delta(paths[order]), truth), 6.0)
    broken = scramble_sites(paths, rng)
    changed = crps(region_delta(broken), truth)
    assert not np.isclose(changed, 6.0)
    print("PASS | synthetic algebra only | 50 members, 9 knots, 24 hours, 4 sites")
    print("Two-site low-wind co-occurrence: 0.50 vs 0.00 | rank edges: +1 vs -1")
    print(f"Toy regional 3h CRPS (MW): 6.0000 vs {changed:.4f} after site shuffle")


if __name__ == "__main__":
    main()
