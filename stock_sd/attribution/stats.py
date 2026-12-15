"""Exact pure-NumPy/Python statistical primitives: Beta-Binomial credible bounds & K-Means++."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-12) -> float:
    """Lentz's continued fraction for regularized incomplete beta I_x(a, b)."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1, a > 0, b > 0."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float, tol: float = 1e-8) -> float:
    """Exact quantile (inverse CDF) of Beta(a, b) via monotone bisection."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def beta_binomial_posterior(
    k: int,
    n: int,
    prior_p0: float,
    prior_m: float = 30.0,
    lower_q: float = 0.05,
) -> dict[str, float]:
    """Compute conjugate Beta-Binomial posterior mean, lower credible bound, and Lift."""
    p0 = float(np.clip(prior_p0, 1e-6, 1.0 - 1e-6))
    alpha0 = prior_m * p0
    beta0 = prior_m * (1.0 - p0)
    post_a = alpha0 + max(0, int(k))
    post_b = beta0 + max(0, int(n) - int(k))
    post_mean = post_a / (post_a + post_b)
    post_lower = beta_ppf(lower_q, post_a, post_b)
    raw_rate = (k / n) if n > 0 else 0.0
    lift = post_mean / p0
    lower_lift = post_lower / p0
    return {
        "n": int(n),
        "k": int(k),
        "raw_rate": round(float(raw_rate), 4),
        "posterior_mean": round(float(post_mean), 4),
        "posterior_lower": round(float(post_lower), 4),
        "lift": round(float(lift), 4),
        "lower_lift": round(float(lower_lift), 4),
    }


def kmeans_plus_plus(
    X: np.ndarray,
    k: int,
    n_init: int = 8,
    max_iter: int = 80,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic pure-NumPy K-Means++ clustering on standardized feature matrix X (n, d)."""
    n, d = X.shape
    if n == 0 or k <= 0:
        return np.empty(0, dtype=np.int32), np.empty((0, d), dtype=np.float64), 0.0
    k = min(k, n)
    rng = np.random.default_rng(seed)

    best_labels = np.zeros(n, dtype=np.int32)
    best_centers = X[:k].copy()
    best_inertia = float("inf")

    for _ in range(n_init):
        # K-Means++ seeding
        centers = np.empty((k, d), dtype=np.float64)
        first_idx = int(rng.integers(0, n))
        centers[0] = X[first_idx]
        min_sq_dist = np.sum((X - centers[0]) ** 2, axis=1)

        for c_idx in range(1, k):
            total = float(min_sq_dist.sum())
            if total <= 1e-12:
                pick = int(rng.integers(0, n))
            else:
                probs = min_sq_dist / total
                pick = int(rng.choice(n, p=probs))
            centers[c_idx] = X[pick]
            dist_new = np.sum((X - centers[c_idx]) ** 2, axis=1)
            min_sq_dist = np.minimum(min_sq_dist, dist_new)

        labels = np.zeros(n, dtype=np.int32)
        for _it in range(max_iter):
            # Distance matrix (n, k) via broadcasting: ||x||^2 + ||c||^2 - 2 x.c
            x_norm = np.sum(X * X, axis=1, keepdims=True)
            c_norm = np.sum(centers * centers, axis=1, keepdims=True).T
            dists = np.maximum(x_norm + c_norm - 2.0 * (X @ centers.T), 0.0)
            new_labels = np.argmin(dists, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for c_idx in range(k):
                members = X[labels == c_idx]
                if len(members) > 0:
                    centers[c_idx] = members.mean(axis=0)
                else:
                    centers[c_idx] = X[int(rng.integers(0, n))]

        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()

    # Deterministic re-indexing by descending cluster size
    counts = np.bincount(best_labels, minlength=k)
    order = np.argsort(-counts, kind="stable")
    remap = np.empty(k, dtype=np.int32)
    for new_id, old_id in enumerate(order):
        remap[old_id] = new_id
    return remap[best_labels], best_centers[order], best_inertia
