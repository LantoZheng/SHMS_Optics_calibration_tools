"""Command-line tools for independent clustering and indexing runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .pass1_clustering import cluster_pass1
from .pass1_indexing import index_pass1, make_index_objects


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def event_ids(events):
    ids = events["event_uid"]
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
        raise ValueError("event_uid must contain one unique integer per event.")
    if events["delta_percent"].shape != ids.shape:
        raise ValueError("event_uid and delta_percent must be aligned.")
    return ids


def run_cluster(args):
    events = read_npz(args.events)
    ids = event_ids(events)
    flow = events.get("flow")
    if flow is None:
        try:
            from .pass1_flow import fit_pass1_flow
        except ModuleNotFoundError as error:
            if error.name != "torch":
                raise
            raise ValueError(
                "Install the flow extra or supply precomputed flow coordinates."
            ) from error
        flow, _, _ = fit_pass1_flow(
            events["fp4"],
            events["raster_y_adc"],
            events["reco_targets"],
            epochs=args.epochs,
            device=args.device,
        )
    members, diagnostics = cluster_pass1(flow, events["delta_percent"])
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / "members.npz", event_uid=ids, **members)
    np.savez_compressed(args.output / "flow.npz", event_uid=ids, flow=flow)
    for name, table in diagnostics.items():
        table.to_csv(args.output / f"{name}.csv", index=False)


def run_index(args):
    events = read_npz(args.events)
    ids = event_ids(events)
    membership = read_npz(args.members)
    np.testing.assert_array_equal(
        membership["event_uid"],
        ids,
        err_msg="Event and cluster files must have the same ordered event IDs.",
    )
    options = dict(scale=args.scale) if args.scale else {}
    if "cluster_id" in membership:
        objects = {"cluster_id": membership["cluster_id"]}
        screens = []
    else:
        objects, screens = make_index_objects(
            events["fp4"],
            events["delta_percent"],
            membership["local_growth_cluster"],
            split_confirmed=args.split_confirmed,
            **options,
        )
    mc = read_npz(args.mc)
    labels, candidates, ranking = index_pass1(
        events["fp4"],
        events["delta_percent"],
        objects["cluster_id"],
        mc["fp4"],
        mc["thrown_delta_percent"],
        mc["joint_class_id"],
        mc["entry"],
        pd.read_csv(args.classes),
        window=args.window,
        mc_pcentral=args.mc_pcentral,
        replay_pcentral=args.replay_pcentral,
        **options,
    )
    source_clusters = objects.get("parent_cluster_id", objects["cluster_id"])
    labels["index_pending"] = (source_clusters >= 0) & (labels["joint_class_id"] < 0)
    labels["unclustered"] = source_clusters < 0
    args.output.mkdir(parents=True)
    np.savez_compressed(
        args.output / "indexed_events.npz", event_uid=ids, **(objects | labels)
    )
    candidates.to_csv(args.output / "object_candidates.csv", index=False)
    ranking.to_csv(args.output / "ranking.csv", index=False)
    (args.output / "structure.json").write_text(
        json.dumps(screens, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cluster = commands.add_parser("cluster", help="Find and extend FP5D clusters.")
    cluster.add_argument("events", type=Path)
    cluster.add_argument("output", type=Path)
    cluster.add_argument("--device", default="cpu")
    cluster.add_argument("--epochs", type=int, default=80)
    cluster.set_defaults(handler=run_cluster)

    index = commands.add_parser(
        "index", help="Rank foil and sieve-hole candidates for fixed clusters."
    )
    index.add_argument("events", type=Path)
    index.add_argument("members", type=Path)
    index.add_argument("mc", type=Path)
    index.add_argument("classes", type=Path)
    index.add_argument("output", type=Path)
    index.add_argument("--window", choices=["adaptive", "densest"], default="adaptive")
    index.add_argument("--scale", type=float, nargs=4, metavar=("X", "Y", "XP", "YP"))
    index.add_argument("--mc-pcentral", type=float, default=6.358)
    index.add_argument("--replay-pcentral", type=float, default=6.358)
    index.add_argument(
        "--split-confirmed",
        action="store_true",
        help="Enable fragment splitting after reference controls support it.",
    )
    index.set_defaults(handler=run_index)

    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output path already exists: {args.output}")
    try:
        args.handler(args)
    except (AssertionError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
