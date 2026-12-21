"""Package data for periscope.packs.godot: Godot behaviour tests, one folder per task.

Each task folder holds `task.json` (what to ask a model for and the checks Godot runs; "category" names the pain point
it belongs to, as godot_bench.KNOWN_CATEGORIES does; "risky_ok" lets a task's answers make one kind of risky call,
e.g. ["FileAccess"] for a save/load task; "support_files" {"enemy_stats.gd": "enemy_stats.gd"} copies helper files
from the folder into the test's project before the answer is checked and run, so a prompt can name a class_name type
they define), `harness.gd` (a SceneTree script that builds the scene, attaches the candidate script, presses keys or
moves the mouse, steps physics frames and prints `CHECK <secret> {json}` per check and `RESULT <secret> {json}` at
the end, the secret read from a file Periscope writes and the harness deletes before the candidate loads), and the
reference answers: `good.gd` (passes every check; it is also run once per Godot program to prove the test works
there), at least one `alt_good*.gd` (written differently, passes too: the harness judges behaviour, not code shape)
and `bad.gd` (the mistake models typically make). `harness_lib.gd` is the part every harness shares; its check(),
note() and finish() only work when the test's own code calls them, never the candidate's. Nothing here is Python;
see godot.py.
"""
