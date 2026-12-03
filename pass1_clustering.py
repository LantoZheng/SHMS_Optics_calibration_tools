"""FP5D high-momentum seeds and local PCA continuation."""

import heapq
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import chi2
from sklearn.cluster import DBSCAN, HDBSCAN

CFG = dict(
    seed=25521,
    delta_cut=-10.0,
    delta_step=1.0,
    min_cluster_size=60,
    min_samples=10,
    cluster_selection_method="eom",
    seed_probability=0.8,
    frontier_band_width=5.0,
    frontier_min_cluster=20,
    frontier_min_samples=8,
    frontier_radius_factor=1.5,
    local_points=80,
    min_local_points=30,
    min_step_events=6,
    min_boundary_events=6,
    support_probability=0.99,
    max_turn_degrees=60.0,
    min_eigenvalue_ratio=1.15,
    max_longitudinal_sigma=3.0,
    min_unique_distance_ratio=1.25,
    density_k=10,
    density_min_events=60,
    density_min_side=20,
    valley_ratio=0.8,
    bootstrap_repeats=20,
    bootstrap_fraction=0.8,
    bootstrap_required=0.95,
    max_density_events=600,
)


def density_saddle(points, center_a, center_b, k=10):
    """Full-dimensional kNN density saddle, including density on graph edges."""
    n, dim = points.shape
    k = min(k, n - 2)
    tree = cKDTree(points)
    distance, neighbors = tree.query(points, k=k + 1, workers=1)
    log_rho = -dim * np.log(np.maximum(distance[:, -1], 1e-12))
    # Peaks are local to the two predicted centers, not the highest global modes.
    ia = tree.query(center_a, k=min(k, n))[1]
    ib = tree.query(center_b, k=min(k, n))[1]
    start = int(ia[np.argmax(log_rho[ia])])
    end = int(ib[np.argmax(log_rho[ib])])
    if start == end:
        return 1.0
    u = np.repeat(np.arange(n), k)
    v = neighbors[:, 1:].ravel()
    mid = (points[u] + points[v]) / 2
    radius = tree.query(mid, k=[k], workers=1)[0][:, 0]
    edge = np.minimum(
        np.minimum(log_rho[u], log_rho[v]), -dim * np.log(np.maximum(radius, 1e-12))
    )
    graph = [[] for _ in range(n)]
    for a, b, w in zip(u, v, edge):
        graph[a].append((int(b), float(w)))
        graph[b].append((int(a), float(w)))
    capacity = np.full(n, -np.inf)
    capacity[start] = log_rho[start]
    queue = [(-capacity[start], start)]
    while queue:
        neg, a = heapq.heappop(queue)
        if -neg < capacity[a]:
            continue
        if a == end:
            return float(
                np.clip(np.exp(capacity[a] - min(log_rho[start], log_rho[end])), 0, 1)
            )
        for b, w in graph[a]:
            trial = min(capacity[a], w)
            if trial > capacity[b]:
                capacity[b] = trial
                heapq.heappush(queue, (-trial, b))
    return 0.0


def density_decision(points, ca, cb, seed):
    if len(points) < CFG["density_min_events"]:
        return "insufficient_density_statistics", [], []
    rng = np.random.default_rng(seed)
    if len(points) > CFG["max_density_events"]:
        points = points[
            np.sort(rng.choice(len(points), CFG["max_density_events"], replace=False))
        ]
    ratios = [density_saddle(points, ca, cb, CFG["density_k"])]
    for _ in range(CFG["bootstrap_repeats"]):
        sub = rng.choice(
            len(points), int(len(points) * CFG["bootstrap_fraction"]), replace=False
        )
        ratios.append(density_saddle(points[sub], ca, cb, CFG["density_k"]))
    merged = np.mean(np.array(ratios[1:]) >= CFG["valley_ratio"])
    if ratios[0] >= CFG["valley_ratio"] and merged >= CFG["bootstrap_required"]:
        status = "density_indistinguishable"
    elif ratios[0] < CFG["valley_ratio"] and 1 - merged >= CFG["bootstrap_required"]:
        status = "density_separated"
    else:
        status = "density_uncertain"
    return status, ratios, [float(merged), float(1 - merged)]


def local_model(ids, x, delta, target, prior_axis=None):
    ids = np.array(ids, dtype=int)
    ids = ids[
        np.argsort(np.abs(delta[ids] - target), kind="stable")[: CFG["local_points"]]
    ]
    if len(ids) < CFG["min_local_points"]:
        return None, "insufficient_local_statistics"
    y = x[ids]
    origin = y.mean(0)
    d0 = delta[ids].mean()
    _, sv, vt = np.linalg.svd(y - origin, full_matrices=False)
    axis = vt[0].copy()
    t = (y - origin) @ axis
    dd = delta[ids] - d0
    # PCA axes are unoriented: align signs before testing geometric curvature.
    flip = axis @ prior_axis < 0 if prior_axis is not None else np.dot(t, dd) > 0
    if flip:
        axis *= -1
        t *= -1
    if np.var(dd) < 0.01:
        return None, "insufficient_delta_span"
    slope = float(np.dot(t, dd) / np.dot(dd, dd))
    if sv[0] ** 2 / max(sv[1] ** 2, 1e-12) < CFG["min_eigenvalue_ratio"]:
        return None, "local_direction_uncertain"
    turn = (
        0.0
        if prior_axis is None
        else float(np.degrees(np.arccos(np.clip(axis @ prior_axis, -1, 1))))
    )
    if turn > CFG["max_turn_degrees"]:
        return None, "local_turn_uncertain"
    normal = vt[1:].T
    residual = (y - origin) @ normal
    variance = np.maximum(
        np.var(residual, axis=0, ddof=1),
        max(np.mean(sv[1:] ** 2) / len(ids) * 0.03, 1e-8),
    )
    t_sigma = max(float(np.std(t - slope * dd)), 0.05 * float(np.std(t)), 1e-4)
    center = origin + axis * slope * (target - d0)
    return dict(
        ids=ids,
        origin=origin,
        d0=d0,
        axis=axis,
        normal=normal,
        variance=variance,
        t_sigma=t_sigma,
        slope=slope,
        center=center,
        turn=turn,
        eigen_ratio=float(sv[0] ** 2 / max(sv[1] ** 2, 1e-12)),
    ), ""


def support(model, x, delta):
    offset = x - model["origin"]
    normal = np.sum((offset @ model["normal"]) ** 2 / model["variance"], axis=1)
    residual = offset @ model["axis"] - model["slope"] * (delta - model["d0"])
    along = np.abs(residual) / model["t_sigma"]
    q = chi2.ppf(CFG["support_probability"], x.shape[1] - 1)
    score = np.sqrt(normal / q + (along / CFG["max_longitudinal_sigma"]) ** 2)
    return (normal <= q) & (along <= CFG["max_longitudinal_sigma"]), score


def self_check():
    rng = np.random.default_rng(75)
    a = rng.normal(0, 0.12, (160, 5))
    b = rng.normal(0, 0.12, (160, 5))
    a[:, 0] -= 1.0
    b[:, 0] += 1.0
    sep = density_decision(np.vstack([a, b]), a.mean(0), b.mean(0), 7)
    mixed = rng.normal(0, 0.2, (400, 5))
    ca = np.zeros(5)
    cb = np.zeros(5)
    ca[0] = -0.02
    cb[0] = 0.02
    merge = density_decision(mixed, ca, cb, 9)
    sparse = density_decision(mixed[:30], ca, cb, 9)
    assert sep[0] == "density_separated", sep
    # Near-coincident noisy peaks may pause as uncertain; they must not pass as separated.
    assert merge[0] in ["density_indistinguishable", "density_uncertain"], merge
    identical = density_decision(mixed, ca, ca, 9)
    assert identical[0] == "density_indistinguishable", identical
    assert sparse[0] == "insufficient_density_statistics"
    # A curved trajectory must update its direction as the frontier moves.
    t = np.linspace(-10, -4, 800)
    curve = np.column_stack(
        [t, 0.15 * t * t, 0.002 * t**3, np.zeros(len(t)), np.zeros(len(t))]
    )
    curve += rng.normal(0, 0.002, curve.shape)
    m1, r1 = local_model(np.arange(400, 800), curve, t, -7.0)
    m2, r2 = local_model(np.arange(0, 400), curve, t, -10.0)
    assert m1 is not None and m2 is not None, (r1, r2)
    turn = float(np.degrees(np.arccos(np.clip(m1["axis"] @ m2["axis"], -1, 1))))
    assert turn > 2.0, turn
    reverse, why = local_model(np.arange(400, 800), curve, t, -7.0, -m1["axis"])
    assert reverse is not None, why
    np.testing.assert_allclose(reverse["center"], m1["center"], atol=1e-10)
    np.testing.assert_allclose(reverse["axis"], -m1["axis"], atol=1e-10)
    assert reverse["turn"] < 1e-5
    return dict(
        passed=True,
        separated=sep[0],
        near_coincident=merge[0],
        identical_fronts=identical[0],
        near_coincident_bootstrap=merge[2],
        sparse=sparse[0],
        curved_direction_change_degrees=turn,
        pca_axis_sign_invariance=True,
    )


def cluster_pass1(flow, delta_percent):
    """Cluster aligned FP5D coordinates and replay momentum deviations (percent)."""
    x = np.asarray(flow, dtype=float)
    delta = np.asarray(delta_percent, dtype=float)
    n = len(delta) if delta.ndim == 1 else 0
    if (
        not n
        or x.shape != (n, 5)
        or not np.isfinite(x).all()
        or not np.isfinite(delta).all()
    ):
        raise ValueError(
            "Expected nonempty, finite flow (n, 5) and delta_percent (n,)."
        )
    high = delta > CFG["delta_cut"]
    if high.sum() < CFG["min_cluster_size"]:
        return {
            "high_seed_cluster": np.full(n, -1, np.int32),
            "high_seed_probability": np.zeros(n, np.float32),
            "local_growth_cluster": np.full(n, -1, np.int32),
            "local_growth_branch": np.full(n, -1, np.int32),
            "local_growth_step": np.full(n, -99, np.int16),
            "local_growth_reason": np.where(
                high, "high_delta_hdbscan_noise", "unreached_low_delta"
            ),
        }, {
            name: pd.DataFrame()
            for name in ("branches", "density_pairs", "growth_steps", "local_paths")
        }
    fit = HDBSCAN(
        min_cluster_size=CFG["min_cluster_size"],
        min_samples=CFG["min_samples"],
        cluster_selection_method=CFG["cluster_selection_method"],
        n_jobs=4,
        copy=True,
    )
    seed = np.full(n, -1, np.int32)
    probability = np.zeros(n, np.float32)
    seed[high] = fit.fit_predict(x[high])
    probability[high] = fit.probabilities_
    final = seed.copy()
    branch_id = np.full(n, -1, np.int32)
    arrival = np.full(n, -99, np.int16)
    arrival[seed >= 0] = 0
    clusters = np.unique(seed[seed >= 0])
    branches = []
    for c in clusters:
        ids = np.flatnonzero(
            (seed == c) & (delta <= CFG["delta_cut"] + CFG["frontier_band_width"])
        )
        if len(ids) >= CFG["min_local_points"]:
            radius = float(
                np.median(cKDTree(x[ids]).query(x[ids], k=[11], workers=1)[0])
            )
            bf = DBSCAN(
                eps=max(radius * CFG["frontier_radius_factor"], 1e-8), min_samples=1
            ).fit_predict(x[ids])
            for lab in np.unique(bf[bf >= 0]):
                group = ids[bf == lab]
                if (
                    len(group) < CFG["min_local_points"]
                    or np.sum(delta[group] <= CFG["delta_cut"] + CFG["delta_step"])
                    < CFG["min_boundary_events"]
                ):
                    continue
                bid = len(branches)
                branches.append(
                    dict(
                        id=bid,
                        cluster=int(c),
                        members=group.tolist(),
                        active=True,
                        status="active",
                        stop_step=-1,
                        stop_delta=None,
                        axis=None,
                        last_delta=CFG["delta_cut"],
                        grown=0,
                    )
                )
                branch_id[group] = bid
    pair_rows = []
    step_rows = []
    paths = []
    event_reason = np.full(n, "unreached_low_delta", dtype="<U40")
    event_reason[high & (seed < 0)] = "high_delta_hdbscan_noise"
    event_reason[seed >= 0] = "high_delta_seed"
    step = 0
    upper = CFG["delta_cut"]
    # Each surviving step must acquire >=6 new events; an empty interval stops all fronts.
    # Thus even huge finite invalid reconstruction values cannot cause an unbounded sweep.
    while any(b["active"] for b in branches):
        step += 1
        lower = upper - CFG["delta_step"]
        target = (upper + lower) / 2
        ids = np.flatnonzero((delta <= upper) & (delta > lower) & (final < 0))
        diag_ids = np.flatnonzero(
            (delta <= upper + CFG["delta_step"]) & (delta >= lower)
        )
        proposals = {}
        models = {}
        scores = {}
        pending = {}
        step_pairs = []
        for b in branches:
            if not b["active"]:
                continue
            model, reason = local_model(b["members"], x, delta, target, b["axis"])
            if model is None:
                pending[b["id"]] = reason
                continue
            mask, score = support(model, x[ids], delta[ids])
            if mask.sum() < CFG["min_step_events"]:
                pending[b["id"]] = "insufficient_step_support"
                continue
            bid = b["id"]
            proposals[bid] = mask
            scores[bid] = score
            models[bid] = model
        bids = sorted(proposals)
        for i, ba in enumerate(bids):
            for bb in bids[i + 1 :]:
                if branches[ba]["cluster"] == branches[bb]["cluster"]:
                    continue
                overlap = proposals[ba] & proposals[bb]
                if not overlap.any():
                    continue
                ma, mb = models[ba], models[bb]
                ga, sa = support(ma, x[diag_ids], delta[diag_ids])
                gb, sb = support(mb, x[diag_ids], delta[diag_ids])
                region = ga | gb
                side_a = region & (sa < sb)
                side_b = region & ~side_a
                reason = "insufficient_density_statistics"
                ratios = []
                probs = []
                if (
                    side_a.sum() >= CFG["density_min_side"]
                    and side_b.sum() >= CFG["density_min_side"]
                ):
                    reason, ratios, probs = density_decision(
                        x[diag_ids[region]],
                        ma["center"],
                        mb["center"],
                        [CFG["seed"], step, ba, bb],
                    )
                pair_rows.append(
                    dict(
                        step=step,
                        delta_lo=lower,
                        delta_hi=upper,
                        branch_a=ba,
                        branch_b=bb,
                        cluster_a=branches[ba]["cluster"],
                        cluster_b=branches[bb]["cluster"],
                        shared_candidates=int(overlap.sum()),
                        events=int(region.sum()),
                        side_a=int(side_a.sum()),
                        side_b=int(side_b.sum()),
                        status=reason,
                        saddle_ratio=ratios[0] if ratios else np.nan,
                        merged_recurrence=probs[0] if probs else np.nan,
                        bootstrap_ratios=json.dumps(ratios[1:]),
                    )
                )
                step_pairs.append((ba, bb, reason))
                if reason != "density_separated":
                    for bid in [ba, bb]:
                        if bid not in pending or reason == "density_indistinguishable":
                            pending[bid] = reason
                    event_reason[ids[proposals[ba] | proposals[bb]]] = reason
        good = [b for b in bids if b not in pending]
        chosen = np.full(len(ids), -1, int)
        if good:
            distance = np.array(
                [np.where(proposals[b], scores[b], np.inf) for b in good]
            ).T
            order = np.argsort(distance, axis=1, kind="stable")
            best = order[:, 0]
            d1 = distance[np.arange(len(ids)), best]
            d2 = (
                distance[np.arange(len(ids)), order[:, 1]]
                if len(good) > 1
                else np.full(len(ids), np.inf)
            )
            clear = np.isfinite(d1) & (
                d2 >= CFG["min_unique_distance_ratio"] * np.maximum(d1, 1e-12)
            )
            chosen[clear] = np.array(good)[best[clear]]
            event_reason[ids[np.isfinite(d1) & ~clear]] = "event_membership_ambiguous"
            for b in bids:
                if b in pending:
                    chosen[proposals[b]] = -1
        for bid in good:
            take = ids[chosen == bid]
            if len(take) < CFG["min_step_events"]:
                pending[bid] = "insufficient_exclusive_support"
                chosen[chosen == bid] = -1
        added = 0
        for b in branches:
            bid = b["id"]
            if not b["active"]:
                continue
            if bid in pending:
                b.update(
                    active=False,
                    status=pending[bid],
                    stop_step=step,
                    stop_delta=float(upper),
                )
                continue
            take = ids[chosen == bid]
            if not len(take):
                continue
            m = models[bid]
            final[take] = b["cluster"]
            branch_id[take] = bid
            arrival[take] = step
            event_reason[take] = "local_pca_grown"
            b["members"].extend(take.tolist())
            b["axis"] = m["axis"]
            b["last_delta"] = float(delta[take].min())
            b["grown"] += len(take)
            added += len(take)
            paths.append(
                dict(
                    branch=bid,
                    cluster=b["cluster"],
                    step=step,
                    delta_lo=lower,
                    delta_hi=upper,
                    added=len(take),
                    local_events=len(m["ids"]),
                    eigen_ratio=m["eigen_ratio"],
                    turn_degrees=m["turn"],
                    **{f"center_{j}": float(m["center"][j]) for j in range(5)},
                    **{f"axis_{j}": float(m["axis"][j]) for j in range(5)},
                )
            )
        step_rows.append(
            dict(
                step=step,
                delta_lo=lower,
                delta_hi=upper,
                available=len(ids),
                added=added,
                active=sum(b["active"] for b in branches),
                stopped=len(pending),
                competing_pairs=len(step_pairs),
            )
        )
        assert added >= CFG["min_step_events"] * step_rows[-1]["active"]
        upper = lower
    assert np.all(final[seed >= 0] == seed[seed >= 0])
    assert np.all(delta[arrival > 0] <= CFG["delta_cut"])
    for branch in branches:
        assert not np.any(
            (branch_id == branch["id"]) & (arrival >= branch["stop_step"])
        )
    members = dict(
        high_seed_cluster=seed,
        high_seed_probability=probability,
        local_growth_cluster=final,
        local_growth_branch=branch_id,
        local_growth_step=arrival,
        local_growth_reason=event_reason,
    )
    diagnostics = dict(
        branches=pd.DataFrame(
            [
                {
                    key: value
                    for key, value in branch.items()
                    if key not in ("members", "axis", "active")
                }
                for branch in branches
            ]
        ),
        density_pairs=pd.DataFrame(pair_rows),
        growth_steps=pd.DataFrame(step_rows),
        local_paths=pd.DataFrame(paths),
    )
    return members, diagnostics
