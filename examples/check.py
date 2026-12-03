"""Check the installed commands on public synthetic inputs."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from synthetic import write_example
from SHMS_Optics_calibration_tools.pass1_clustering import self_check
from SHMS_Optics_calibration_tools.pass1_indexing import momentum_window


def run(*args):
    subprocess.run(
        [sys.executable, "-m", "SHMS_Optics_calibration_tools.pass1_cli", *args],
        check=True,
        cwd=Path(__file__).resolve().parent,
    )


if __name__ == "__main__":
    assert self_check()["passed"]
    assert momentum_window(np.array([-10.0, -9.0, -8.0, 1.0]), "densest") == (-9.0, 1.0)
    with TemporaryDirectory() as working:
        base = Path(working)
        data = base / "input"
        truth = write_example(data)
        events = data / "events.npz"
        clustered = base / "clustered"
        run("cluster", events, clustered)
        for window in ("adaptive", "densest"):
            indexed = base / window
            run(
                "index",
                events,
                clustered / "members.npz",
                data / "mc.npz",
                data / "classes.csv",
                indexed,
                "--window",
                window,
            )
            with np.load(indexed / "indexed_events.npz") as result:
                labels = result["joint_class_id"]
                assigned = labels >= 0
                assert assigned.sum() > 0.8 * len(truth)
                assert set(labels[assigned]) == {10, 20}
                assert np.mean(labels[assigned] == truth[assigned]) > 0.99
                np.testing.assert_array_equal(
                    result["event_uid"], np.arange(len(truth))
                )
                direct, transfer = (
                    result["direct_window_mask"],
                    result["identity_transferred"],
                )
                assert direct.any() and transfer.any() and not (direct & transfer).any()
                np.testing.assert_array_equal(direct | transfer, assigned)
                np.testing.assert_array_equal(result["review_required"], assigned)
                assert not result["physical_accuracy_verified"].any()
                assert np.all(
                    assigned | result["index_pending"] | result["unclustered"]
                )
    print("PASS: clustering, two MC window policies, and event conservation")
