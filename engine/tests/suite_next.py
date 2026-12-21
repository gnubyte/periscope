"""Test helper: run Godot tasks from a temporary copy of the suite.

New Godot tasks used to be built in a staging folder, `periscope/packs/godot_suite_next/`, next to the live suite.
All 21 tasks are in the live suite now (`periscope/packs/godot_suite/`) and the staging folder is gone; the Godot
task tests read the live suite directly. This helper stays for tests that want `godot.SUITE` pointed at a throwaway
copy holding only some tasks (so list_tasks() lists just those, or a task's files can be changed safely), and it
still takes a task from the staging folder first should one be staged there again.

    from suite_next import staged_suite
    with staged_suite("coyote_time_2d") as suite:      # godot.SUITE is `suite` here, with only that task
        res = godot.run_task("coyote_time_2d", code)
"""

from __future__ import annotations

import contextlib
import shutil
import tempfile
from pathlib import Path

from periscope.packs import godot

LIVE = Path(godot.__file__).with_name("godot_suite")
NEXT = Path(godot.__file__).with_name("godot_suite_next")


def task_dir(task_id: str) -> Path:
    """Where a task's files are: the staging folder first (when there is one), then the live suite."""
    for root in (NEXT, LIVE):
        d = root / task_id
        if (d / "task.json").is_file():
            return d
    raise KeyError(f"No staged or live Godot task {task_id!r}")


def _ids(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(d.name for d in root.iterdir() if (d / "task.json").is_file())


def staged_ids() -> list[str]:
    """Every task in the staging folder ([] when there is none, as now: every task is in the live suite)."""
    return _ids(NEXT)


def live_ids() -> list[str]:
    """Every task in the live suite."""
    return _ids(LIVE)


@contextlib.contextmanager
def staged_suite(*task_ids: str):
    """Point `godot.SUITE` at a temporary suite with the live harness_lib.gd and these tasks (when none are named:
    every staged task, or every live task when nothing is staged); restore it afterwards. Yields the temporary
    folder."""
    ids = list(task_ids) or staged_ids() or live_ids()
    tmp = Path(tempfile.mkdtemp(prefix="suite-next-"))
    old = godot.SUITE
    try:
        shutil.copy2(LIVE / "harness_lib.gd", tmp / "harness_lib.gd")
        for t in ids:
            shutil.copytree(task_dir(t), tmp / t)
        godot.SUITE = tmp
        yield tmp
    finally:
        godot.SUITE = old
        shutil.rmtree(tmp, ignore_errors=True)
