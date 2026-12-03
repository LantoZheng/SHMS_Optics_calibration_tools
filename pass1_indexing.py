"""Pass-1 focal-plane structure screening and MC candidate ranking."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.linalg import expm, logm, schur
from scipy.optimize import linear_sum_assignment, minimize
from scipy.spatial import cKDTree
from sklearn.mixture import GaussianMixture


PLANE_PAIRS = list(combinations(range(4), 2))
PASS1_SCALE = (
    32.60080051422119,
    11.722430944442749,
    0.0741757433861494,
    0.012251882813870907,
)
SCORE_CONFIG = {
    "translation_cap": 0.04,
    "rotation_cap_deg": 4,
    "bandwidth": 0.055925209206372305,
    "penalty": 0.10,
    "iterations": 10,
    "low_score_threshold": 0.556750301595401,
    "near_tie_gap": 0.03,
}


def gm(y, k, seed, starts=4):
    return GaussianMixture(
        k,
        covariance_type="full",
        n_init=starts,
        max_iter=400,
        reg_covar=1e-6,
        random_state=seed,
    ).fit(y)


def separation(model):
    v = model.means_[0] - model.means_[1]
    cov = (model.covariances_[0] + model.covariances_[1]) / 2
    return float(np.sqrt(v @ np.linalg.solve(cov, v)))


def shape_screen(x, scale, seed):
    """Uses FP4 only. No delta, foil, hole, MC preferences or sieve coordinates."""
    xc = x[:, 0] * scale[0]
    rng = np.random.default_rng(seed)
    windows = []
    nodes = []
    models = []
    start = 5 * np.floor(xc.min() / 5) - 5
    for wi, lo in enumerate(np.arange(start, xc.max(), 5)):
        ix = np.flatnonzero((xc >= lo) & (xc < lo + 10))
        if len(ix) < 70:
            continue
        u = (xc[ix] - (lo + 5)) / 5
        design = np.column_stack([np.ones(len(ix)), u, u * u])
        coef = np.linalg.lstsq(design, x[ix, 1:], rcond=None)[0]
        res = x[ix, 1:] - design @ coef
        one, two = gm(res, 1, seed + wi), gm(res, 2, seed + wi)
        lab = two.predict(res)
        count = np.bincount(lab, minlength=2)
        sep = separation(two)
        gain = float(one.bic(res) - two.bic(res))
        qualifies = bool(
            one.converged_
            and two.converged_
            and gain > 10
            and sep > 3
            and count.min() >= 20
        )
        record = dict(
            lo=float(lo),
            hi=float(lo + 10),
            events=len(ix),
            BIC_gain=gain,
            separation=sep,
            qualified=qualifies,
            bootstrap_two_component=0,
            core_events=0,
        )
        if qualifies:
            hits = np.zeros(len(ix))
            valid = 0
            for rep in range(20):
                pick = rng.choice(len(ix), int(0.8 * len(ix)), replace=False)
                bc = np.linalg.lstsq(design[pick], x[ix[pick], 1:], rcond=None)[0]
                br = x[ix[pick], 1:] - design[pick] @ bc
                b1, b2 = (
                    gm(br, 1, seed + wi * 31 + rep, 2),
                    gm(br, 2, seed + wi * 31 + rep, 3),
                )
                cnt = np.bincount(b2.predict(br), minlength=2)
                if not (
                    b1.converged_
                    and b2.converged_
                    and b1.bic(br) - b2.bic(br) > 10
                    and separation(b2) > 3
                    and cnt.min() >= 12
                ):
                    continue
                # Compare component locations in a common, un-detrended coordinate system.
                shift = bc[0] - coef[0]
                dist = np.array(
                    [
                        [np.linalg.norm(a - b) for b in two.means_]
                        for a in b2.means_ + shift
                    ]
                )
                rr, cc = linear_sum_assignment(dist)
                mapping = np.empty(2, int)
                mapping[rr] = cc
                prediction = mapping[b2.predict(x[ix, 1:] - design @ bc)]
                hits += prediction == lab
                valid += 1
            recurrence = hits / 20
            post = two.predict_proba(res).max(1)
            core = (recurrence >= 0.9) & (post >= 0.95)
            record.update(bootstrap_two_component=valid, core_events=int(core.sum()))
            model = dict(
                lo=float(lo), coef=coef, means=two.means_, cov=two.covariances_, node=[]
            )
            for k in range(2):
                model["node"].append(len(nodes))
                nodes.append(dict(ix=ix[core & (lab == k)], window=len(models)))
            models.append(model)
        windows.append(record)
    parent = np.arange(len(nodes))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    links = []
    for a, b in zip(models[:-1], models[1:]):
        if abs(b["lo"] - a["lo"] - 5) > 1e-8:
            continue
        xp = (a["lo"] + 10 + b["lo"]) / 2

        def means(m):
            u = (xp - m["lo"] - 5) / 5
            return np.array([1, u, u * u]) @ m["coef"] + m["means"]

        am, bm = means(a), means(b)
        cost = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                delta = am[i] - bm[j]
                cov = (a["cov"][i] + b["cov"][j]) / 2
                cost[i, j] = np.sqrt(delta @ np.linalg.solve(cov, delta))
        for i in range(2):
            j = int(cost[i].argmin())
            if (
                cost[:, j].argmin() == i
                and cost[i, j] < 3
                and cost[i, 1 - j] - cost[i, j] > 1
                and cost[1 - i, j] - cost[i, j] > 1
            ):
                union(a["node"][i], b["node"][j])
                links.append((a["node"][i], b["node"][j]))
    tracks = {}
    for i, node in enumerate(nodes):
        root = find(i)
        tracks.setdefault(root, dict(ix=set(), windows=set()))
        tracks[root]["ix"].update(node["ix"].tolist())
        tracks[root]["windows"].add(node["window"])
    tracks = [
        r for r in tracks.values() if len(r["ix"]) >= 20 and len(r["windows"]) >= 2
    ]
    tracks.sort(key=lambda r: (-len(r["ix"]), min(r["ix"])))
    # Disconnected fragments remain distinct; shared events never choose a track by size.
    votes = np.zeros((len(x), len(tracks)), bool)
    for k, t in enumerate(tracks):
        votes[list(t["ix"]), k] = True
    branch = np.full(len(x), -1, np.int16)
    if len(tracks):
        unique = votes.sum(1) == 1
        branch[unique] = votes[unique].argmax(1)
    supported = [k for k in range(len(tracks)) if np.sum(branch == k) >= 20]
    for k in range(len(tracks)):
        if k not in supported:
            branch[branch == k] = -1
    suspect = sum(r["qualified"] for r in windows) >= 2
    splittable = suspect and 2 <= len(supported) <= 6
    return dict(
        events=len(x),
        windows=windows,
        qualified_windows=sum(r["qualified"] for r in windows),
        suspect=bool(suspect),
        splittable=bool(splittable),
        supported_tracks=len(supported),
        branch=branch,
        linked_edges=len(links),
        window_conflict_events=int(np.sum(votes.sum(1) > 1)) if len(tracks) else 0,
    )


def sample(x, n):
    if len(x) <= n:
        return x.copy()
    order = np.argsort(x[:, 0], kind="stable")
    return x[order[np.linspace(0, len(x) - 1, n).astype(int)]]


def rotation_limit(r, limit):
    t, z = schur(r, output="real")
    angles = []
    i = 0
    while i < 4:
        if i < 3 and abs(t[i + 1, i]) > 1e-9:
            angles.append((i, float(np.arctan2(t[i + 1, i], t[i, i]))))
            i += 2
        else:
            # Ridge-stabilized updates should not produce an isolated -1 eigenvalue.
            if t[i, i] < 0:
                return np.eye(4), 0.0
            i += 1
    angle = max([abs(v) for _, v in angles] + [0.0])
    factor = min(1.0, limit / max(angle, 1e-12))
    b = np.eye(4)
    for i, v in angles:
        c, s = np.cos(v * factor), np.sin(v * factor)
        b[i : i + 2, i : i + 2] = [[c, -s], [s, c]]
    return z @ b @ z.T, angle * factor


def overlap(q, r, qt, h):
    rt = cKDTree(r)
    dq, iq = rt.query(q)
    dr, ir = qt.query(r)
    a = float(np.mean(np.exp(-0.5 * (dq / h) ** 2)))
    b = float(np.mean(np.exp(-0.5 * (dr / h) ** 2)))
    value = 2 * a * b / max(a + b, 1e-15)
    return (
        value,
        float(np.mean(dq <= 2 * h)),
        float(np.mean(dr <= 2 * h)),
        dq,
        iq,
        dr,
        ir,
    )


def fit_pair(query, reference, cfg, n=128):
    q = sample(query, n)
    tcap = cfg["translation_cap"]
    rcap = np.deg2rad(cfg["rotation_cap_deg"])
    h = cfg["bandwidth"]
    # Crop in measured FP-x, never equate thrown MC delta with replay delta.
    pad = tcap + np.sin(rcap) * float(np.linalg.norm(np.ptp(reference, axis=0)))
    keep = (reference[:, 0] >= q[:, 0].min() - pad) & (
        reference[:, 0] <= q[:, 0].max() + pad
    )
    local = reference[keep]
    if len(local) < 8:
        local = reference
    ref = sample(local, min(n, len(q)))
    pivot = ref.mean(0)
    centered = ref - pivot
    qt = cKDTree(q)
    ident = np.eye(4)
    ov, cq, cr, *_ = overlap(q, ref, qt, h)
    before = ov
    best = (ov, ov, 0.0, 0.0, cq, cr, ident, np.zeros(4))
    iterations = 0
    shift = q.mean(0) - pivot
    shift *= min(1.0, tcap / max(np.linalg.norm(shift), 1e-12))
    for initial in (np.zeros(4), shift):
        rmat = ident.copy()
        trans = initial.copy()
        for iteration in range(cfg.get("iterations", 10) + 1):
            moved = centered @ rmat + pivot + trans
            ov, cq, cr, dq, iq, dr, ir = overlap(q, moved, qt, h)
            _, angle = rotation_limit(rmat, rcap)
            length = float(np.linalg.norm(trans))
            penalty = cfg["penalty"] * ((length / tcap) ** 2 + (angle / rcap) ** 2)
            score = ov - penalty
            if score > best[0] + 1e-12:
                best = (
                    score,
                    ov,
                    length,
                    np.rad2deg(angle),
                    cq,
                    cr,
                    rmat.copy(),
                    trans.copy(),
                )
            if iteration == cfg.get("iterations", 10):
                break
            # Equal total weight in each direction; dense references do not get more votes.
            x = np.vstack([centered[iq], centered])
            y = np.vstack([q - pivot, q[ir] - pivot])
            weights = (
                np.concatenate(
                    [
                        np.exp(-0.5 * (dq / (3 * h)) ** 2) / len(q),
                        np.exp(-0.5 * (dr / (3 * h)) ** 2) / len(ref),
                    ]
                )
                + 1e-10
            )
            weights /= weights.sum()
            xm = np.sum(x * weights[:, None], axis=0)
            ym = np.sum(y * weights[:, None], axis=0)
            cross = (x - xm).T @ (weights[:, None] * (y - ym))
            # The identity ridge prevents arbitrary rotations of unresolved normal directions.
            cross += np.eye(4) * (
                0.05 * np.trace((x - xm).T @ (weights[:, None] * (x - xm))) + 1e-9
            )
            u, _, vt = np.linalg.svd(cross)
            d = np.ones(4)
            d[-1] = np.linalg.det(u @ vt)
            candidate = u @ np.diag(d) @ vt
            candidate, _ = rotation_limit(candidate, rcap)
            newtrans = ym - xm @ candidate
            newtrans *= min(1.0, tcap / max(np.linalg.norm(newtrans), 1e-12))
            change = np.linalg.norm(newtrans - trans) + np.linalg.norm(candidate - rmat)
            rmat, trans = candidate, newtrans
            iterations += 1
            if change < 1e-6:
                break
    score, ov, length, angle, cq, cr, rmat, trans = best
    return dict(
        score=float(score),
        overlap_before=float(before),
        overlap_after=float(ov),
        translation=float(length),
        rotation_deg=float(angle),
        exp_coverage=float(cq),
        MC_coverage=float(cr),
        R=rmat,
        t=trans,
        pivot=pivot,
        reference_local_count=len(local),
        reference_total_count=len(reference),
        iterations=iterations,
    )


def refine(q, reference, stored, index, cfg):
    tc = cfg["translation_cap"]
    rc = np.deg2rad(cfg["rotation_cap_deg"])
    h = cfg["bandwidth"]
    q = sample(q, 128)
    qt = cKDTree(q)
    pad = tc + np.sin(rc) * np.linalg.norm(np.ptp(reference, axis=0))
    r = reference[
        (reference[:, 0] >= q[:, 0].min() - pad)
        & (reference[:, 0] <= q[:, 0].max() + pad)
    ]
    if len(r) < 8:
        r = reference
    r = sample(r, min(128, len(q)))
    pivot = r.mean(0)
    center = r - pivot

    def transform(v):
        skew = np.zeros((4, 4))
        for k, (i, j) in enumerate(PLANE_PAIRS):
            skew[i, j] = v[k] * rc
            skew[j, i] = -v[k] * rc
        return expm(skew), v[6:] * tc, float(np.max(abs(np.linalg.eigvals(skew))))

    def objective(v):
        R, t, angle = transform(v)
        ov = overlap(q, center @ R + pivot + t, qt, h)[0]
        return -ov + cfg["penalty"] * (np.sum(v[6:] ** 2) + (angle / rc) ** 2)

    cons = [
        dict(type="ineq", fun=lambda v: 1 - np.linalg.norm(v[6:])),
        dict(type="ineq", fun=lambda v: 1 - transform(v)[2] / rc),
    ]
    start = np.zeros(10)
    lg = logm(stored["R"][index]).real
    start[:6] = [lg[i, j] / rc for i, j in PLANE_PAIRS]
    start[6:] = stored["t"][index] / tc
    bestscore = float(stored["score"][index])
    best = None
    successes = 0
    for initial in [np.zeros(10), start]:
        result = minimize(
            objective,
            initial,
            method="SLSQP",
            bounds=[(-1, 1)] * 10,
            constraints=cons,
            options=dict(maxiter=120, ftol=1e-8),
        )
        valid = result.success and all(c["fun"](result.x) >= -1e-6 for c in cons)
        successes += valid
        if valid and -result.fun > bestscore:
            bestscore = -result.fun
            best = result.x
    if best is None:
        return None, successes
    R, t, angle = transform(best)
    ov, cq, cr, *_ = overlap(q, center @ R + pivot + t, qt, h)
    return dict(
        score=bestscore,
        overlap_after=ov,
        translation=float(np.linalg.norm(t)),
        rotation_deg=float(np.rad2deg(angle)),
        exp_coverage=cq,
        MC_coverage=cr,
        R=R,
        t=t,
        pivot=pivot,
    ), successes


def momentum_window(delta, mode):
    if mode == "densest":
        ordered = np.sort(delta)
        starts = np.unique(np.r_[ordered, ordered - 10, 0.0])
        count = np.searchsorted(ordered, starts + 10, side="right") - np.searchsorted(
            ordered, starts, side="left"
        )
        tied = starts[count == count.max()]
        lo = float(tied[np.lexsort((tied, np.abs(tied)))[0]])
        return lo, lo + 10
    if np.any((delta >= 0) & (delta <= 10)):
        return 0.0, 10.0
    for upper in np.arange(5, np.floor(delta.min() / 5) * 5 - 10, -5):
        if np.count_nonzero((delta >= upper - 10) & (delta <= upper)) >= 20:
            return float(upper - 10), float(upper)
    return None


def make_index_objects(
    fp4, delta_percent, clusters, *, scale=PASS1_SCALE, split_confirmed=False
):
    """Screen high-momentum parents and retain ambiguous fragment membership."""
    fp4 = np.asarray(fp4, dtype=float)
    delta = np.asarray(delta_percent, dtype=float)
    clusters = np.asarray(clusters)
    scale = np.asarray(scale, dtype=float)
    _check_tracks(fp4, delta, clusters, scale)
    objects = np.full(len(clusters), -1, dtype=np.int64)
    suspect = np.zeros(len(clusters), dtype=bool)
    child = np.zeros(len(clusters), dtype=bool)
    screens = []
    for parent in np.unique(clusters[clusters >= 0]):
        in_parent = clusters == parent
        high_ids = np.flatnonzero(in_parent & (delta > -10))
        if len(high_ids):
            result = shape_screen(fp4[high_ids] / scale, scale, 255210711 + int(parent))
            branches = result.pop("branch")
        else:
            result = dict(events=0, suspect=False, splittable=False)
        screens.append(dict(parent_cluster_id=int(parent), **result))
        suspect[in_parent] = result["suspect"]
        if split_confirmed and result["splittable"]:
            ids = high_ids[branches >= 0]
            objects[ids] = parent * 100 + branches[branches >= 0]
            child[ids] = True
        else:
            objects[in_parent] = parent * 100
    return dict(
        cluster_id=objects,
        parent_cluster_id=clusters,
        structural_suspect=suspect,
        is_child_cluster=child,
    ), screens


def _check_tracks(fp4, delta, clusters, scale):
    n = len(delta) if delta.ndim == 1 else 0
    if (
        fp4.shape != (n, 4)
        or not n
        or clusters.shape != (n,)
        or clusters.dtype.kind not in "iu"
        or scale.shape != (4,)
        or np.any(scale <= 0)
        or not all(np.isfinite(a).all() for a in (fp4, delta, scale))
    ):
        raise ValueError(
            "Expected finite FP4 (n, 4), delta (n,), integer clusters and positive FP4 scale."
        )


def _rank(query, references, cfg):
    results = [fit_pair(query, points, cfg) for _, points in references]
    stored = {key: np.array([row[key] for row in results]) for key in results[0]}
    initial_scores = stored["score"].copy()
    touched = {}
    for i in np.argsort(-initial_scores, kind="stable")[:6]:
        result, runs = refine(query, references[i][1], stored, i, cfg)
        touched[i] = runs
        if result:
            for key, value in result.items():
                stored[key][i] = value
    order = np.argsort(-stored["score"], kind="stable")
    ranking = []
    for i in order:
        ranking.append(
            dict(
                joint_class_id=int(references[i][0]),
                score=float(stored["score"][i]),
                original_score=float(initial_scores[i]),
                overlap=float(stored["overlap_after"][i]),
                exp_coverage=float(stored["exp_coverage"][i]),
                mc_coverage=float(stored["MC_coverage"][i]),
                translation=float(stored["translation"][i]),
                rotation_deg=float(stored["rotation_deg"][i]),
                reference_local_count=int(stored["reference_local_count"][i]),
                refinement_attempted=i in touched,
                converged_starts=touched.get(i, 0),
            )
        )
    best, runner = ranking[:2]
    gap = best["score"] - runner["score"]
    flags = []
    if best["score"] < cfg["low_score_threshold"]:
        flags.append("low_absolute_score")
    if gap < cfg["near_tie_gap"]:
        flags.append("ambiguous_competitor")
    if min(best["exp_coverage"], best["mc_coverage"]) < 0.6:
        flags.append("low_overlap_coverage")
    if (
        best["translation"] >= 0.9 * cfg["translation_cap"]
        or best["rotation_deg"] >= 0.9 * cfg["rotation_cap_deg"]
    ):
        flags.append("near_transform_bound")
    if best["reference_local_count"] < 40:
        flags.append("sparse_MC")
    if not best["converged_starts"]:
        flags.append("unrefined_or_unconverged_winner")
    return ranking, gap, flags


def index_pass1(
    fp4,
    delta_percent,
    object_ids,
    mc_fp4,
    mc_delta_percent,
    mc_classes,
    mc_entry,
    class_table,
    *,
    scale=PASS1_SCALE,
    mc_pcentral=6.358,
    replay_pcentral=6.358,
    window="adaptive",
    cfg=None,
):
    """Rank fixed objects against labeled MC and retain an audit row for every event."""
    fp4 = np.asarray(fp4, dtype=float)
    delta = np.asarray(delta_percent, dtype=float)
    objects = np.asarray(object_ids)
    scale = np.asarray(scale, dtype=float)
    _check_tracks(fp4, delta, objects, scale)
    mc_x = np.asarray(mc_fp4, dtype=float)
    mc_delta = np.asarray(mc_delta_percent, dtype=float)
    mc_classes, mc_entry = np.asarray(mc_classes), np.asarray(mc_entry)
    nmc = len(mc_x)
    if (
        mc_x.shape != (nmc, 4)
        or mc_delta.shape != (nmc,)
        or mc_classes.shape != (nmc,)
        or mc_entry.shape != (nmc,)
        or mc_classes.dtype.kind not in "iu"
        or mc_entry.dtype.kind not in "iu"
        or not np.isfinite(mc_x).all()
        or not np.isfinite(mc_delta).all()
        or not np.isfinite([mc_pcentral, replay_pcentral]).all()
        or min(mc_pcentral, replay_pcentral) <= 0
    ):
        raise ValueError(
            "Expected aligned MC FP4, delta, integer classes and entries, and positive momenta."
        )
    if window not in ("adaptive", "densest"):
        raise ValueError("Window must be adaptive or densest.")
    cfg = {**SCORE_CONFIG, **(cfg or {})}
    labels = class_table.set_index("joint_class_id", verify_integrity=True)
    label_columns = ["foil_id", "hole_col", "hole_row"]
    classes = np.unique(mc_classes[mc_classes >= 0])
    if not np.isin(classes, labels.index).all():
        raise ValueError("MC classes are missing from the class table.")
    if not all(labels[key].dtype.kind in "iu" for key in label_columns):
        raise ValueError("Foil, column and row in the class table must be integers.")
    if mc_pcentral != replay_pcentral:
        mc_delta = ((1 + mc_delta / 100) * mc_pcentral / replay_pcentral - 1) * 100
    x, mc_x = fp4 / scale, mc_x / scale
    n = len(delta)
    joint = np.full(n, -1, dtype=np.int64)
    direct = np.zeros(n, dtype=bool)
    assigned = {
        name: np.full(n, fill, dtype=np.int64)
        for name, fill in zip(label_columns, [-1, -99, -99])
    }
    candidates, ranks = [], []
    for obj in np.unique(objects[objects >= 0]):
        members = objects == obj
        bounds = momentum_window(delta[members], window)
        if bounds is None:
            candidates.append(dict(cluster_id=obj, status="no_supported_window"))
            continue
        lo, hi = bounds
        query_mask = members & (delta >= lo) & (delta <= hi)
        keep = (
            (mc_delta >= lo)
            & (mc_delta <= hi)
            & (mc_entry % 5 != 0)
            & (mc_classes >= 0)
        )
        pool, group = mc_x[keep], mc_classes[keep]
        available, counts = np.unique(group, return_counts=True)
        references = [(j, pool[group == j]) for j in available[counts >= 8]]
        record = dict(
            cluster_id=obj,
            window_low_percent=lo,
            window_high_percent=hi,
            window_events=int(query_mask.sum()),
        )
        if len(references) < 2:
            candidates.append(dict(record, status="insufficient_mc_candidates"))
            continue
        ranking, gap, flags = _rank(x[query_mask], references, cfg)
        best, runner = ranking[:2]
        label = labels.loc[best["joint_class_id"], label_columns].to_dict()
        candidates.append(
            dict(
                record,
                **best,
                **label,
                runner_joint=runner["joint_class_id"],
                gap=gap,
                flags=";".join(flags),
                locally_supported=not flags,
                status="candidate",
            )
        )
        ranks.extend(
            dict(cluster_id=obj, rank=i, **row) for i, row in enumerate(ranking, 1)
        )
        joint[members] = best["joint_class_id"]
        for key in label_columns:
            assigned[key][members] = label[key]
        direct[query_mask] = True
    main = joint >= 0
    winners = [r["joint_class_id"] for r in candidates if r["status"] == "candidate"]
    classes_used, counts = np.unique(winners, return_counts=True)
    competing = classes_used[counts > 1]
    for record in candidates:
        record["identity_competition"] = record.get("joint_class_id") in competing
    events = dict(
        cluster_id=objects,
        joint_class_id=joint,
        **assigned,
        direct_window_mask=direct,
        identity_transferred=main & ~direct,
        identity_competition=np.isin(joint, competing),
        review_required=main,
        physical_accuracy_verified=np.zeros(n, dtype=bool),
    )
    return events, pd.DataFrame(candidates), pd.DataFrame(ranks)
