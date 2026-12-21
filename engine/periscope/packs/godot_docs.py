"""A "Godot 4.8 (official docs)" knowledge pack, seeded from Godot's own documentation: no teacher, no model.

    from periscope.packs import PackStore
    from periscope.packs.godot_docs import seed_pack

    report = {}
    pack = seed_pack(PackStore(), report=report)          # downloads ~60 class pages and a dozen manual pages
    print(len(pack.facts()), "facts;", report["facts_added"], "new this run")
    print(report["fetch"]["manual_missing"])              # manual pages that weren't there for this version

Run it again any time: it only adds facts that aren't in the pack yet, and leaves facts you rejected rejected.

Where the facts come from, all with clean licences:

- The class reference (`doc/classes/*.xml` in the godot repository at the release tag, MIT). For each class in a
  curated gameplay set (`GAMEPLAY_CLASSES`: bodies, cameras, input, vectors and transforms, animation, tweens, 2D
  and 3D drawing, UI basics, the scene tree…) or every class (`classes="all"`, through a shallow sparse git clone),
  `facts_from_class` writes one fact saying what the class is and what it inherits, and one per important method,
  property, signal, constant or annotation: its GDScript signature and a sentence on what it does. Deprecated
  members become `update` facts that say what to use instead.
- The manual (godotengine/godot-docs, CC BY 3.0). `facts_from_migration` reads the upgrade guides
  (`tutorials/migrating/upgrading_to_godot_4*.rst`) and turns every rename they list into an `update` fact
  (KinematicBody → CharacterBody3D, Camera3D's zfar → far, …), each quoting the guide's line as its `span`.
  The GDScript reference and style guide, and the 2D/3D movement and input tutorials, are kept as the pack's
  sources (`pack.sources()`), for retrieval and for `extract.facts_from_text` to read later with a teacher.
- The project upgrade tool's rename tables and tests (`editor/project_upgrade/*.cpp` in the godot repository, MIT):
  `facts_from_renames_map` adds the 3D renames the guide leaves out (MeshInstance → MeshInstance3D, Transform →
  Transform3D…) and member renames of the gameplay classes (Node3D's translation → position); `facts_from_converter`
  adds the GDScript keyword changes (onready → @onready, export → @export, yield → await, setget, move_and_slide's
  arguments), each kept only if its quote is found in the file that was downloaded.

Every fact is `status: "confirmed"` (it's the official documentation), tagged `["godot", "4.8", <class>]`, and
carries `source = {"kind": "doc", "ref": "Godot 4.8 class reference (MIT)" or "Godot docs: <page> (CC BY 3.0)",
"url": <docs page>, "span": <quote>}`. `pack.json` records the attribution both licences ask for.

`seed_pack` also writes test questions made from the facts by rule (`probes_from_facts`): fill in a signature's
missing name, "what replaced X in Godot 4?", "which class does X inherit from?", the value of a constant like
`Vector3.FORWARD`, plus a few questions about made-up API names (a good answer says it doesn't exist). They use
the `tests/probes.jsonl` format `tests_build` writes and `evaluate.score` reads.

Nothing is dropped silently: pass `report={}` and it fills in what was fetched and missing, members left out of a
class because of the per-class cap (`skipped_members`), lines that looked like renames but couldn't be read, and
probes that couldn't be made, each with the reason.

Where the upgrade guide and the upgrade tool disagree about one old name (GradientTexture → GradientTexture1D in the
guide, GradientTexture2D in the tool), the guide's fact is kept and the tool's is recorded as a conflict. The tool's
stand-in types for removed classes (TextFile → a plain Node3D) become "was removed" facts, not renames, and a few
known mistakes in its tables (`TOOL_KNOWN_ERRORS`) are left out with the reason. Values are written as GDScript
writes them: the class reference's `Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)` becomes
`Transform3D(Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1), Vector3(0, 0, 0))` (`gd_value`), so no fact shows
code Godot 4 refuses to parse.

The downloaded files are checked before they're cached (a class page must be a `<class name=...>` page, a manual
page or tool source must not be an HTML page), so a captive-portal or proxy page never poisons the cache;
`refresh=True` downloads everything again. Packs built from personal copies of books keep their licence
(`personal-copy`) when the docs are seeded into them, and a pack this module didn't make is only seeded into when
asked (`into_existing=True`). A fact you edited is left as you have it.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import stat
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .extract import _count, _drop, _error, _note, _report, comparable, contains_words
from .pack import Pack, fact_key, now_iso, slugify
from .tests_build import (ABSTAIN_EXPECT, NEUTRAL_PROMPTS, _gradable, _has_phrase, default_regression,
                          pick_controls)

VERSION = "4.8-stable"
PACK_NAME = "Godot 4.8 (official docs)"
ATTRIBUTION = {"class reference": "MIT, Godot Engine contributors",
               "manual": "CC BY 3.0, Juan Linietsky, Ariel Manzur and the Godot community"}
LICENSE = "MIT / CC BY 3.0 (attribution in pack.json)"
ADDED_BY = "godot-docs"
PROBE_RECIPE = "godot-docs-v1"
BLANK = "____"

GODOT_REPO = "https://github.com/godotengine/godot"
DOCS_REPO = "https://github.com/godotengine/godot-docs"
RAW_GODOT = "https://raw.githubusercontent.com/godotengine/godot/{version}/{path}"
RAW_DOCS = "https://raw.githubusercontent.com/godotengine/godot-docs/{branch}/{path}"
DOCS_SITE = "https://docs.godotengine.org/en/{branch}/{path}"

MAX_MEMBERS_PER_CLASS = 12   # method/property/signal/constant/annotation facts per class (the rest are recorded)
MIN_PURPOSE_CHARS = 60       # a first sentence shorter than this gets the second sentence too
LIST_CHARS = 200             # a purpose ending "…in three ways:" gets the list after it, compactly, up to this long
CAVEAT_CHARS = 160           # the longest caveat note ("Only available in editor builds.") added to a purpose
MAX_CAVEATS = 2              # caveat notes added to one purpose
FETCH_TIMEOUT = 30.0
N_ABSTAIN = 3                # questions about made-up API names
N_NEUTRAL = 3                # unrelated prompts whose answers must not change
ABSTAIN_EXTRA = ["no such method", "not a method", "isn't a real", "is not a real", "not a real method",
                 "doesn't have a method", "does not have a method"]

GAMEPLAY_CLASSES = (
    "Node", "Node2D", "Node3D", "CharacterBody2D", "CharacterBody3D", "RigidBody2D", "RigidBody3D", "StaticBody2D",
    "StaticBody3D", "Area2D", "Area3D", "CollisionShape2D", "CollisionShape3D", "Camera2D", "Camera3D", "Input",
    "InputMap", "InputEvent", "InputEventMouseMotion", "InputEventKey", "Vector2", "Vector3", "Basis", "Transform3D",
    "Transform2D", "Quaternion", "AnimationPlayer", "AnimationTree", "Tween", "Timer", "Sprite2D", "AnimatedSprite2D",
    "TileMapLayer", "MeshInstance3D", "StandardMaterial3D", "ShaderMaterial", "Environment", "WorldEnvironment",
    "DirectionalLight3D", "GPUParticles2D", "GPUParticles3D", "Label", "Button", "Control", "SceneTree", "PackedScene",
    "ResourceLoader", "Engine", "PhysicsDirectSpaceState3D", "RayCast3D", "NavigationAgent3D", "AudioStreamPlayer",
    "@GlobalScope", "@GDScript")

# Where a class's XML lives when it isn't doc/classes/<name>.xml. Others are looked for in FALLBACK_MODULES.
CLASS_PATHS = {"@GDScript": "modules/gdscript/doc_classes/@GDScript.xml",
               "TileMapLayer": "modules/tilemap/doc_classes/TileMapLayer.xml",
               "TileMap": "modules/tilemap/doc_classes/TileMap.xml",
               "TileSet": "modules/tilemap/doc_classes/TileSet.xml"}
FALLBACK_MODULES = ("tilemap", "gridmap", "csg", "navigation_2d", "navigation_3d", "noise", "multiplayer", "gltf",
                    "interactive_music", "jolt_physics", "openxr", "regex")

# Manual pages fetched for each version, and what they're for. Those that aren't there for a version are recorded.
MANUAL_PAGES = (
    ("tutorials/migrating/upgrading_to_godot_4.rst", "migration"),
    ("tutorials/scripting/gdscript/gdscript_basics.rst", "gdscript"),
    ("tutorials/scripting/gdscript/gdscript_styleguide.rst", "style"),
    ("tutorials/scripting/gdscript/gdscript_exports.rst", "gdscript"),
    ("tutorials/scripting/gdscript/static_typing.rst", "gdscript"),
    ("tutorials/2d/2d_movement.rst", "movement"),
    ("tutorials/physics/using_character_body_2d.rst", "movement"),
    ("tutorials/3d/using_transforms.rst", "movement"),
    ("tutorials/3d/introduction_to_3d.rst", "3d"),
    ("tutorials/3d/spring_arm.rst", "camera"),
    ("tutorials/inputs/input_examples.rst", "input"),
    ("tutorials/inputs/inputevent.rst", "input"),
    ("getting_started/first_2d_game/03.coding_the_player.rst", "movement"),
    ("getting_started/first_3d_game/02.player_input.rst", "input"),
    ("getting_started/first_3d_game/03.player_movement_code.rst", "movement"),
)

# The project upgrade tool's sources (MIT): its rename tables, and its tests and comments for the GDScript changes.
TOOL_FILES = ("editor/project_upgrade/renames_map_3_to_4.cpp", "editor/project_upgrade/project_converter_3_to_4.cpp")
# A word each tool source holds, so a download that isn't the file (an error page) is caught before it's cached.
TOOL_MARKERS = {TOOL_FILES[0]: "RenamesMap3To4", TOOL_FILES[1]: "ProjectConverter3To4"}

# Base types the upgrade tool (and the guide's removed-node table) swap in for a class that was removed: an old
# project loads such a node as a plain Node3D, which is a stand-in, not a replacement. Renames to one of these are
# "was removed" facts, except the real renames in TOOL_REAL_RENAMES_TO_BASE.
PLACEHOLDER_TYPES = frozenset({"Node", "Node2D", "Node3D", "Resource", "Object", "RefCounted", "VisualShaderNode",
                               "ImageTexture"})
TOOL_REAL_RENAMES_TO_BASE = frozenset({("Spatial", "Node3D"), ("Reference", "RefCounted")})
# Lines of the upgrade tool's tables that are known to be wrong, left out with the reason (recorded in the report).
TOOL_KNOWN_ERRORS = {
    ("get_reverb_bus", "set_reverb_bus_name"): "a getter renamed to a setter (the Godot 4 getter is "
                                               "get_reverb_bus_name)",
    ("VisualShaderNodeTransformMult", "VisualShaderNode"): "a stand-in base type; the Godot 4 node is "
                                                           "VisualShaderNodeTransformOp",
    ("GradientTexture", "GradientTexture2D"): "the upgrade guide says GradientTexture1D (Godot 3's GradientTexture "
                                              "was one-dimensional)",
}

_CLASS_NAME = re.compile(r"@?[A-Za-z_][A-Za-z0-9_]*")
_PAGE_PATH = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.\-]*)*")
LOCK_NAME = ".godot-docs.lock"          # in the store's home folder, while seed_pack finds or creates and writes

CLASS_REF = "Godot {minor} class reference (MIT)"
TOOL_REF = "Godot {minor} project upgrade tool (MIT)"
MANUAL_REF = "Godot docs: {page} (CC BY 3.0)"

# Members worth a fact first, per class (the rest are ranked by how often the class's own text mentions them).
# Names a class doesn't have are ignored, so this can list members that only some versions have.
PRIORITY = {
    "Node": ["_ready", "_process", "_physics_process", "_input", "_unhandled_input", "get_node", "add_child",
             "queue_free", "get_tree", "ready", "process_mode", "find_child"],
    "Node2D": ["position", "rotation", "global_position", "look_at", "rotate", "translate", "to_local", "to_global",
               "global_rotation", "scale"],
    "Node3D": ["look_at", "global_transform", "transform", "basis", "global_position", "position", "rotation",
               "rotate_y", "rotate_object_local", "translate_object_local", "to_local", "to_global", "global_basis"],
    "CharacterBody2D": ["move_and_slide", "velocity", "is_on_floor", "up_direction", "get_slide_collision",
                        "get_slide_collision_count", "is_on_wall", "motion_mode", "floor_max_angle",
                        "get_real_velocity"],
    "CharacterBody3D": ["move_and_slide", "velocity", "is_on_floor", "up_direction", "get_slide_collision",
                        "get_slide_collision_count", "is_on_wall", "motion_mode", "floor_max_angle",
                        "get_real_velocity"],
    "RigidBody2D": ["apply_central_impulse", "apply_impulse", "apply_central_force", "apply_force",
                    "linear_velocity", "angular_velocity", "_integrate_forces", "freeze", "gravity_scale",
                    "body_entered", "contact_monitor"],
    "RigidBody3D": ["apply_central_impulse", "apply_impulse", "apply_central_force", "apply_force",
                    "linear_velocity", "angular_velocity", "_integrate_forces", "freeze", "gravity_scale",
                    "body_entered", "contact_monitor"],
    "Area2D": ["body_entered", "body_exited", "area_entered", "area_exited", "get_overlapping_bodies", "monitoring",
               "monitorable", "gravity_space_override"],
    "Area3D": ["body_entered", "body_exited", "area_entered", "area_exited", "get_overlapping_bodies", "monitoring",
               "monitorable", "gravity_space_override"],
    "Camera2D": ["zoom", "offset", "position_smoothing_enabled", "make_current", "enabled", "limit_left",
                 "get_screen_center_position", "ignore_rotation", "drag_horizontal_enabled", "anchor_mode",
                 "is_current"],
    "Camera3D": ["fov", "current", "make_current", "project_ray_origin", "project_ray_normal", "unproject_position",
                 "project_position", "near", "far", "projection", "size", "keep_aspect", "is_position_behind"],
    "Input": ["is_action_pressed", "is_action_just_pressed", "is_action_just_released", "get_vector", "get_axis",
              "get_action_strength", "mouse_mode", "is_key_pressed", "is_physical_key_pressed", "action_press",
              "MOUSE_MODE_CAPTURED", "MOUSE_MODE_VISIBLE", "get_last_mouse_velocity"],
    "InputMap": ["add_action", "action_add_event", "has_action", "action_get_events", "get_actions",
                 "action_erase_events", "load_from_project_settings", "action_set_deadzone"],
    "InputEvent": ["is_action_pressed", "is_action_released", "is_action", "is_pressed", "is_echo",
                   "get_action_strength", "as_text", "is_action_type"],
    "InputEventMouseMotion": ["relative", "screen_relative", "velocity", "screen_velocity", "pressure"],
    "InputEventKey": ["keycode", "physical_keycode", "pressed", "echo", "key_label", "unicode",
                      "get_keycode_with_modifiers", "as_text_keycode", "get_physical_keycode_with_modifiers"],
    "Vector2": ["UP", "DOWN", "LEFT", "RIGHT", "ZERO", "normalized", "length", "angle", "rotated", "dot", "lerp",
                "move_toward", "direction_to", "distance_to", "limit_length", "from_angle", "angle_to_point"],
    "Vector3": ["FORWARD", "BACK", "UP", "DOWN", "LEFT", "RIGHT", "MODEL_FRONT", "MODEL_REAR", "MODEL_LEFT",
                "MODEL_RIGHT", "normalized", "rotated", "cross", "dot", "length", "move_toward", "lerp",
                "direction_to", "slide", "limit_length"],
    "Basis": ["x", "y", "z", "looking_at", "rotated", "orthonormalized", "get_euler", "from_euler", "slerp",
              "IDENTITY", "get_rotation_quaternion"],
    "Transform3D": ["basis", "origin", "looking_at", "rotated", "rotated_local", "translated", "translated_local",
                    "affine_inverse", "interpolate_with", "IDENTITY"],
    "Transform2D": ["origin", "x", "y", "rotated", "get_rotation", "affine_inverse", "basis_xform", "IDENTITY",
                    "looking_at"],
    "Quaternion": ["from_euler", "get_euler", "slerp", "inverse", "normalized", "IDENTITY", "get_angle",
                   "get_axis"],
    "AnimationPlayer": ["play", "stop", "pause", "queue", "current_animation", "play_backwards", "speed_scale",
                        "autoplay", "is_playing", "animation_changed", "seek"],
    "AnimationTree": ["tree_root", "anim_player", "advance_expression_base_node", "animation_finished",
                      "get_root_motion_position"],
    "Tween": ["tween_property", "tween_callback", "tween_interval", "tween_method", "set_trans", "set_ease",
              "set_parallel", "parallel", "chain", "set_loops", "kill", "finished", "play", "stop"],
    "Timer": ["wait_time", "one_shot", "autostart", "start", "stop", "timeout", "time_left", "paused",
              "process_callback"],
    "Sprite2D": ["texture", "centered", "offset", "flip_h", "flip_v", "hframes", "vframes", "frame",
                 "region_enabled", "region_rect"],
    "AnimatedSprite2D": ["play", "sprite_frames", "animation", "frame", "flip_h", "animation_finished", "stop",
                         "speed_scale", "autoplay", "play_backwards"],
    "TileMapLayer": ["tile_set", "set_cell", "get_cell_source_id", "get_cell_atlas_coords", "local_to_map",
                     "map_to_local", "erase_cell", "get_used_cells", "set_cells_terrain_connect", "clear"],
    "MeshInstance3D": ["mesh", "get_active_material", "set_surface_override_material",
                       "get_surface_override_material", "create_trimesh_collision", "skeleton"],
    "ShaderMaterial": ["shader", "set_shader_parameter", "get_shader_parameter"],
    "Environment": ["background_mode", "sky", "ambient_light_source", "tonemap_mode", "glow_enabled",
                    "fog_enabled", "ssao_enabled", "sdfgi_enabled", "volumetric_fog_enabled", "adjustment_enabled",
                    "ssr_enabled"],
    "WorldEnvironment": ["environment", "camera_attributes", "compositor"],
    "DirectionalLight3D": ["directional_shadow_mode", "directional_shadow_max_distance", "sky_mode",
                           "directional_shadow_split_1"],
    "GPUParticles2D": ["emitting", "amount", "lifetime", "one_shot", "process_material", "explosiveness", "restart",
                       "texture", "finished"],
    "GPUParticles3D": ["emitting", "amount", "lifetime", "one_shot", "process_material", "explosiveness", "restart",
                       "draw_pass_1", "finished"],
    "Label": ["text", "horizontal_alignment", "vertical_alignment", "autowrap_mode", "label_settings",
              "visible_characters", "visible_ratio"],
    "Button": ["text", "icon", "flat", "alignment", "icon_alignment"],
    "Control": ["size", "position", "set_anchors_preset", "custom_minimum_size", "size_flags_horizontal",
                "mouse_filter", "grab_focus", "_gui_input", "focus_mode", "theme", "PRESET_FULL_RECT",
                "add_theme_color_override", "anchor_left"],
    "SceneTree": ["change_scene_to_file", "change_scene_to_packed", "create_timer", "create_tween", "paused",
                  "reload_current_scene", "quit", "get_nodes_in_group", "call_group", "current_scene", "root",
                  "process_frame", "physics_frame"],
    "PackedScene": ["instantiate", "pack", "can_instantiate"],
    "ResourceLoader": ["load", "exists", "load_threaded_request", "load_threaded_get", "load_threaded_get_status"],
    "Engine": ["is_editor_hint", "get_frames_per_second", "time_scale", "physics_ticks_per_second", "max_fps",
               "get_physics_frames", "get_singleton", "get_version_info"],
    "PhysicsDirectSpaceState3D": ["intersect_ray", "intersect_shape", "intersect_point", "cast_motion",
                                  "get_rest_info"],
    "RayCast3D": ["target_position", "is_colliding", "get_collider", "get_collision_point",
                  "get_collision_normal", "force_raycast_update", "enabled", "collision_mask", "exclude_parent",
                  "add_exception"],
    "NavigationAgent3D": ["target_position", "get_next_path_position", "is_navigation_finished", "velocity",
                          "velocity_computed", "avoidance_enabled", "path_desired_distance",
                          "target_desired_distance", "max_speed", "is_target_reachable"],
    "AudioStreamPlayer": ["stream", "play", "stop", "playing", "volume_db", "pitch_scale", "bus", "autoplay",
                          "finished", "volume_linear"],
    "@GlobalScope": ["print", "lerp", "clamp", "deg_to_rad", "rad_to_deg", "randf_range", "randi_range",
                     "move_toward", "is_equal_approx", "lerp_angle", "wrapf", "push_error", "is_instance_valid",
                     "remap", "snapped"],
    "@GDScript": ["@export", "@onready", "@tool", "@export_range", "@export_group", "@icon", "@warning_ignore",
                  "@abstract", "@static_unload", "preload", "load", "range", "is_instance_of", "print_debug",
                  "assert"],
}


class NotFound(Exception):
    """A file that isn't there (HTTP 404): recorded as missing, not as an error."""


# ====================================================================================== fetching


def minor(version: str) -> str:
    """'4.8' from '4.8-stable' (or '4.8.1-stable', or '4.8')."""
    m = re.match(r"(\d+)\.(\d+)", version or "")
    if not m:
        raise ValueError(f"Not a Godot version: {version!r} (expected something like '4.8-stable')")
    return f"{m.group(1)}.{m.group(2)}"


def docs_branch(version: str, heads: list[str] | None = None) -> str:
    """The godot-docs branch for a Godot version: its major.minor ('4.8'), when that branch exists. `heads` is the
    repository's branch names (`git ls-remote --heads`, see `docs_heads`); without it the major.minor is assumed.
    When the list is given and has no such branch, 'stable' (the latest release's docs) is used."""
    want = minor(version)
    if heads is None or want in heads:
        return want
    return "stable" if "stable" in heads else "master"


def docs_heads(timeout: float = FETCH_TIMEOUT) -> list[str]:
    """The godot-docs repository's branch names, from `git ls-remote --heads` (needs git and the network)."""
    out = subprocess.run(["git", "ls-remote", "--heads", DOCS_REPO], capture_output=True, text=True,
                         timeout=timeout, check=True).stdout
    return [ln.split("refs/heads/", 1)[1] for ln in out.splitlines() if "refs/heads/" in ln]


def class_path(name: str) -> str:
    return CLASS_PATHS.get(name, f"doc/classes/{name}.xml")


def class_paths(name: str) -> list[str]:
    """Where to look for a class's XML, in order: `class_path`, doc/classes, then each FALLBACK_MODULES folder
    (classes move into modules between versions: TileMapLayer did in 4.8)."""
    paths = [class_path(name), f"doc/classes/{name}.xml"] + [f"modules/{m}/doc_classes/{name}.xml"
                                                              for m in FALLBACK_MODULES]
    return list(dict.fromkeys(paths))


def class_url(name: str, version: str = VERSION, path: str | None = None) -> str:
    return RAW_GODOT.format(version=version, path=urllib.parse.quote(path or class_path(name)))


def manual_url(path: str, branch: str) -> str:
    return RAW_DOCS.format(branch=branch, path=urllib.parse.quote(path))


def tool_url(path: str, version: str = VERSION) -> str:
    return RAW_GODOT.format(version=version, path=urllib.parse.quote(path))


def class_page(name: str, branch: str, kind: str | None = None, member: str | None = None) -> str:
    """The class's page on docs.godotengine.org, with an anchor for a member when given."""
    url = DOCS_SITE.format(branch=branch, path="classes/" + urllib.parse.quote(f"class_{name.lower()}.html"))
    if kind and member:
        anchor = re.sub(r"[^a-z0-9]+", "-", f"class {name} {kind} {member}".lower()).strip("-")
        url += "#" + anchor
    return url


def manual_page(path: str, branch: str) -> str:
    return DOCS_SITE.format(branch=branch, path=re.sub(r"\.rst$", ".html", path))


def http_fetch(url: str, timeout: float = FETCH_TIMEOUT) -> bytes:
    """The bytes at `url` (urllib, so the usual HTTPS_PROXY settings apply). Raises NotFound for a 404."""
    req = urllib.request.Request(url, headers={"User-Agent": "periscope-godot-docs"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise NotFound(url) from None
        raise


def git_sparse_classes(version: str, dest: str | Path, timeout: float = 600.0) -> Path:
    """A shallow, sparse clone of the godot repository at `version` holding only the class reference
    (doc/classes and every module's doc_classes). Returns the clone's folder. Needs git and the network."""
    dest = Path(dest)
    subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--filter=blob:none", "--sparse", "--branch", version,
                    GODOT_REPO, str(dest)], check=True, capture_output=True, timeout=timeout)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone", "/doc/classes/",
                    "/modules/*/doc_classes/"], check=True, capture_output=True, timeout=timeout)
    return dest


def _text(raw) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def default_cache_dir() -> Path:
    return Path(os.environ.get("PERISCOPE_CACHE") or Path.home() / ".cache" / "periscope") / "godot-docs"


def _looks_like_html(text: str) -> bool:
    """Whether a download is an HTML page (a captive portal, a proxy's error page, a site's 404 page) rather than
    the XML, RST or C++ file asked for."""
    head = (text or "").lstrip("\ufeff \t\r\n")[:4096].lower()
    if head.startswith(("<!doctype html", "<html", "<head", "<body")):
        return True
    return "<html" in head and ("<body" in head or "<head" in head)


def content_problem(kind: str, key: str, text: str) -> str:
    """'' when `text` looks like the file `fetch` asked for, else why not: a class page must be XML whose root is
    `<class name="<key>">`; a manual page must not be an HTML page and must look like reStructuredText (a title or
    a `.. _label:`); an upgrade tool source must not be HTML and must hold its class's name (`TOOL_MARKERS`)."""
    if not (text or "").strip():
        return "empty file"
    if _looks_like_html(text):
        return "an HTML page, not the file (a captive portal, proxy or error page?)"
    if kind == "class":
        try:
            root = ET.fromstring(text)
        except ET.ParseError as e:
            return f"not a Godot class page (bad XML: {e})"
        if root.tag != "class" or not root.get("name"):
            return f"not a Godot class page (root element <{root.tag}>, expected <class name=...>)"
        if root.get("name") != key:
            return f"the class page is for {root.get('name')!r}, not {key!r}"
    elif kind == "manual":
        if not (rst_title(text) or re.search(r"^\.\. _[^:\n]+:\s*$", text, re.M)):
            return "doesn't look like a manual page (no title or label)"
    elif kind == "tool":
        marker = TOOL_MARKERS.get(key)
        if marker and marker not in text:
            return f"doesn't look like {Path(key).name} (no {marker!r} in it)"
    return ""


def _umask() -> int:
    """This process's umask, read without changing it where the system says (Linux), else by setting and restoring
    it."""
    with contextlib.suppress(OSError, ValueError):
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


def _new_file_mode(path: Path) -> int:
    """The permissions a file rewritten at `path` should have: the existing file's, or what a plain `open(path, "w")`
    would give a new one (0o666 less the umask). mkstemp's own files are 0o600, which would hide a cache or pack file
    from everyone else."""
    try:
        return stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        return 0o666 & ~_umask()


def _atomic_write_text(path: Path, text: str):
    """Write `text` to `path` through a temporary file in the same folder, so a crash or a second writer never
    leaves half a file behind. The file keeps the permissions it had (a new one gets the usual 0o666 less the
    umask), not mkstemp's 0o600."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = _new_file_mode(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        with contextlib.suppress(OSError):
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _inside(root: Path, rel: str) -> Path | None:
    """`root / rel` when it stays inside `root` (no `..`, no absolute path), else None."""
    base = root.resolve()
    p = (root / rel).resolve()
    return p if p == base or base in p.parents else None


def _class_names(classes) -> list[str]:
    """`fetch`'s `classes` as a list of names: None → GAMEPLAY_CLASSES; a string → its names (split at commas or
    spaces, so "Camera3D" is one class, not eight letters); duplicates dropped, order kept."""
    if classes is None:
        names = list(GAMEPLAY_CLASSES)
    elif isinstance(classes, str):
        names = [c for c in re.split(r"[\s,]+", classes) if c]
    else:
        names = [str(c).strip() for c in classes if str(c).strip()]
    return list(dict.fromkeys(names))


def fetch(version: str = VERSION, classes=None, cache_dir: str | Path | None = None, fetcher=None,
          branch: str | None = None, manual_pages=None, tools: bool = True, cloner=None, *,
          refresh: bool = False) -> dict:
    """Download (or read from the cache) what `seed_pack` needs for one Godot version.

    - `classes`: class names (default `GAMEPLAY_CLASSES`; a string is split at commas and spaces), or "all" for
      every class: a shallow sparse git clone of the class reference (`cloner(version, dest)` does the cloning;
      default `git_sparse_classes`). A name that isn't a class name (`../x`, `Camera 3D`) is an error, not a path.
    - `cache_dir`: files are kept under `<cache_dir>/<version>/`, and read from there next time (default
      `~/.cache/periscope/godot-docs`, or `$PERISCOPE_CACHE/godot-docs`). Every download is checked before it's
      cached (`content_problem`: a class page must be `<class name=...>` XML, a manual page or tool source must not
      be an HTML page), and a cached file that fails the check is thrown away and downloaded again. `refresh=True`
      downloads everything again (a file that can't be downloaded then falls back to a good cached copy, recorded).
    - `fetcher(url) -> bytes | str`: what downloads one file (default `http_fetch`). It raises `NotFound` (or
      returns None) for a file that isn't there; any other exception counts as an error.
    - `branch`: the godot-docs branch (default `docs_branch(version)`, '4.8' for 4.8-stable).
    - `manual_pages`: manual page paths (default the `MANUAL_PAGES` list plus the 4.x upgrade guides up to
      `version`); a path with `..` or starting with `/` is an error. `tools`: also fetch the project upgrade tool's
      sources (`TOOL_FILES`).

    Returns `{"version", "branch", "classes": {name: xml}, "manual": {path: rst}, "tools": {path: text},
    "urls": {key: url}, "missing_classes", "manual_missing", "tools_missing", "failed_classes", "manual_failed",
    "tools_failed", "errors", "cache_dropped", "from_cache", "downloaded"}`. `*_missing` lists files that aren't
    there for this version (404); `*_failed` lists files that couldn't be downloaded or weren't what was asked for
    (each with an entry in `errors`). If every download fails with an error (no network, a proxy refusing, a
    captive portal), the first error is raised so an outage doesn't look like empty documentation."""
    branch = branch or docs_branch(version)
    fetcher = fetcher or http_fetch
    root = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
    vroot = root / re.sub(r"[^A-Za-z0-9._-]+", "_", version)
    out = {"version": version, "branch": branch, "classes": {}, "manual": {}, "tools": {}, "urls": {},
           "missing_classes": [], "manual_missing": [], "tools_missing": [], "failed_classes": [],
           "manual_failed": [], "tools_failed": [], "errors": [], "cache_dropped": [], "from_cache": 0,
           "downloaded": 0}
    failures: list[Exception] = []

    def error(what: str, url: str, exc: Exception):
        failures.append(exc)
        out["errors"].append({"what": what, "url": url, "error": f"{type(exc).__name__}: {exc}"})

    def get(kind: str, key: str, url: str, rel: str) -> tuple[str | None, str]:
        """(text, status) with status "ok", "missing" (404) or "failed" (an error, recorded)."""
        out["urls"][f"{kind}:{key}"] = url
        cached = _inside(vroot, rel)
        if cached is None:
            error(f"{kind} {key}", url, ValueError(f"{rel!r} would be stored outside the cache folder"))
            return None, "failed"
        good_cache = None
        if cached.is_file():
            text = cached.read_text(encoding="utf-8", errors="replace")
            problem = content_problem(kind, key, text)
            if problem:
                out["cache_dropped"].append({"what": f"{kind} {key}", "why": problem})
                with contextlib.suppress(OSError):
                    cached.unlink()
            elif not refresh:
                out["from_cache"] += 1
                return text, "ok"
            else:
                good_cache = text
        try:
            raw = fetcher(url)
        except NotFound:
            raw = None
        except Exception as e:            # noqa: BLE001  (recorded; raised below only if nothing worked at all)
            error(f"{kind} {key}", url, e)
            if good_cache is not None:
                out["from_cache"] += 1
                return good_cache, "ok"
            return None, "failed"
        if raw is None:
            return None, "missing"
        text = _text(raw)
        problem = content_problem(kind, key, text)
        if problem:
            error(f"{kind} {key}", url, ValueError(f"Not the file asked for: {problem}"))
            if good_cache is not None:
                out["from_cache"] += 1
                return good_cache, "ok"
            return None, "failed"
        _atomic_write_text(cached, text)
        out["downloaded"] += 1
        return text, "ok"

    # Class reference.
    if isinstance(classes, str) and classes.strip().lower() == "all":
        cdir = vroot / "classes-all"
        index = cdir / "_paths.json"
        if refresh or not (cdir.is_dir() and any(cdir.glob("*.xml"))):
            tmp = Path(tempfile.mkdtemp(prefix="godot-classes-"))
            try:
                clone = Path((cloner or git_sparse_classes)(version, tmp / "godot"))
                fresh = cdir.with_name(f".classes-all-{os.getpid()}-{time.monotonic_ns()}")
                fresh.mkdir(parents=True)
                paths: dict[str, str] = {}
                for p in sorted(clone.glob("doc/classes/*.xml")) + sorted(clone.glob("modules/*/doc_classes/*.xml")):
                    shutil.copyfile(p, fresh / p.name)
                    paths[p.stem] = p.relative_to(clone).as_posix()
                (fresh / "_paths.json").write_text(json.dumps(paths, indent=0, sort_keys=True), encoding="utf-8")
                if cdir.exists():
                    shutil.rmtree(cdir, ignore_errors=True)
                os.replace(fresh, cdir)
                out["downloaded"] += 1
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        else:
            out["from_cache"] += 1
        try:
            paths = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else {}
        except (OSError, ValueError):
            paths = {}
        for p in sorted(cdir.glob("*.xml")):
            out["classes"][p.stem] = p.read_text(encoding="utf-8", errors="replace")
            out["urls"][f"class:{p.stem}"] = class_url(p.stem, version, paths.get(p.stem))
    else:
        for name in _class_names(classes):
            if not _CLASS_NAME.fullmatch(name):
                error(f"class {name}", "", ValueError(f"Not a class name: {name!r}"))
                out["failed_classes"].append(name)
                continue
            text, status = None, "missing"
            for path in class_paths(name):
                text, status = get("class", name, class_url(name, version, path), f"classes/{name}.xml")
                if status != "missing":
                    break           # found, or a real error (not a 404): don't hammer the other paths
            if text is not None:
                out["classes"][name] = text
            elif status == "failed":
                out["failed_classes"].append(name)
            else:
                out["missing_classes"].append(name)
                out["urls"][f"class:{name}"] = class_url(name, version)

    # Manual pages.
    pages = list(manual_pages) if manual_pages is not None else default_manual_pages(version)
    for path in dict.fromkeys(str(p) for p in pages):
        if not _PAGE_PATH.fullmatch(path) or ".." in path.split("/"):
            error(f"manual {path}", "", ValueError(f"Not a manual page path: {path!r}"))
            out["manual_failed"].append(path)
            continue
        text, status = get("manual", path, manual_url(path, branch), f"manual/{path}")
        if text is not None:
            out["manual"][path] = text
        else:
            out["manual_failed" if status == "failed" else "manual_missing"].append(path)

    # The project upgrade tool's tables.
    if tools:
        for path in TOOL_FILES:
            text, status = get("tool", path, tool_url(path, version), f"tools/{Path(path).name}")
            if text is not None:
                out["tools"][path] = text
            else:
                out["tools_failed" if status == "failed" else "tools_missing"].append(path)

    if failures and not (out["classes"] or out["manual"] or out["tools"]):
        raise failures[0]
    return out


def default_manual_pages(version: str = VERSION) -> list[str]:
    """`MANUAL_PAGES` plus the upgrade guides for every 4.x release up to `version` (4.1 … 4.8 for 4.8-stable)."""
    major, mnr = (int(x) for x in minor(version).split("."))
    pages = [p for p, _ in MANUAL_PAGES]
    if major == 4:
        pages += [f"tutorials/migrating/upgrading_to_godot_4.{n}.rst" for n in range(1, mnr + 1)]
    return pages


# ====================================================================================== the class reference


_FORMAT_TAGS = {"b", "i", "u", "s", "code", "codeblock", "codeblocks", "kbd", "center", "url", "br", "lb", "rb",
                "img", "color", "font", "gdscript", "csharp", "text", "indent", "ul", "ol", "cell", "table"}
_REF_TAGS = {"method": "()", "constructor": "()", "member": "", "signal": "", "constant": "", "enum": "",
             "annotation": "", "theme_item": "", "param": "", "operator": ""}


def clean_bbcode(text: str) -> str:
    """Godot's documentation markup turned into plain text: `[method move_and_slide]` → `move_and_slide()`,
    `[member velocity]`, `[param up]`, `[constant Vector3.UP]`, `[signal timeout]` → the name, `[Node3D]` → `Node3D`,
    `[code]true[/code]` (or `[code skip-lint]…[/code]`) → `` `true` ``, `[b]`/`[i]`/`[kbd]`… → their text,
    `[url=…]text[/url]` → text, `[lb]`/`[rb]` → `[`/`]`, code blocks and images removed, runs of whitespace as one
    space."""
    s = text or ""
    s = re.sub(r"\[codeblocks\].*?\[/codeblocks\]", " ", s, flags=re.S)
    s = re.sub(r"\[codeblock[^\]]*\].*?\[/codeblock\]", " ", s, flags=re.S)
    s = re.sub(r"\[img[^\]]*\].*?\[/img\]", " ", s, flags=re.S)
    s = re.sub(r"\[code(?: [^\]]*)?\](.*?)\[/code\]", lambda m: "`" + m.group(1) + "`", s, flags=re.S)
    s = re.sub(r"\[url=[^\]]*\](.*?)\[/url\]", r"\1", s, flags=re.S)
    s = re.sub(r"\[url\](.*?)\[/url\]", r"\1", s, flags=re.S)

    def ref(m):
        tag, target = m.group(1), m.group(2).strip()
        return target + _REF_TAGS[tag]
    s = re.sub(r"\[(" + "|".join(_REF_TAGS) + r") ([^\]]+)\]", ref, s)
    s = re.sub(r"\[br\]", " ", s)
    s = re.sub(r"\[/?(?:b|i|u|s|kbd|center|indent|ul|ol|cell|table)\]", "", s)
    s = re.sub(r"\[(?:color|font)=[^\]]*\]|\[/(?:color|font)\]", "", s)

    def bare(m):
        name = m.group(1)            # tags are lowercase: [Color] and [Font] are class links, [color] a tag
        return m.group(0) if name in _FORMAT_TAGS else name
    s = re.sub(r"\[(@?[A-Za-z_][A-Za-z0-9_]*)\]", bare, s)
    s = s.replace("[lb]", "[").replace("[rb]", "]")
    return re.sub(r"\s+", " ", s).strip()


_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "approx.", "cf.", "no.")


def _sentences(paragraph: str) -> list[str]:
    """A paragraph of documentation text split into sentences: a `.`, `!` or `?` followed by a space and a capital
    letter, a bracket, a quote or a backtick ends one, except after an abbreviation such as "e.g."."""
    out, start = [], 0
    for m in re.finditer(r"[.!?](?=\s+[A-Z\[(\"`])", paragraph):
        word = paragraph[max(start, m.end() - 12):m.end()].rsplit(None, 1)[-1].lower()   # abbreviations are short
        if word in _ABBREVIATIONS:
            continue
        out.append(paragraph[start:m.end()].strip())
        start = m.end()
    rest = paragraph[start:].strip()
    if rest:
        out.append(rest)
    return out


_SKIP_PARA = re.compile(r"\[(?:b|codeblock|codeblocks|img)\]|\[codeblock")
_NOTE_PARA = re.compile(r"\[b\](?:Note|Warning)s?:?\[/b\]:?\s*")
# A list item after a sentence that ends in ":": "- [code]major[/code] - Major version…", "- If the determinant…",
# or "[code]range(n: int)[/code]: Starts from 0…".
_LIST_ITEM = re.compile(r"-[ \t]+\S|\[code\][^\[\]\n]+\[/code\][ \t]*(?::|-|–|—)[ \t]")
_ITEM_HEAD = re.compile(r"(?:-[ \t]+)?(\[code\][^\[\]\n]+\[/code\])[ \t]*(?::|-|–|—)(?:[ \t]|$)")
_ITEM_LOWER = {"If", "When", "Whether", "Depending", "The", "A", "An", "This", "These", "It", "Its", "Otherwise",
               "For", "In", "On", "With", "Without", "Returns", "Only", "All", "Each", "Any", "Some", "No", "Not",
               "Unless", "While", "After", "Before", "Calls", "Can", "May", "Must", "Will"}
_PLATFORMS = r"(?:Android|iOS|Linux|macOS|Windows|Web|HTML5|X11|Wayland|visionOS|desktop|mobile)"
# Notes worth keeping with a member's purpose: where it works at all (editor builds only, some platforms only), that
# it's deprecated, that it isn't thread-safe.
_CAVEAT = re.compile(
    r"\bonly available in editor builds\b|\beditor[- ]only\b"
    r"|\bonly (?:works|available|usable|used|has an effect|takes effect) in the editor\b"
    r"|\bdeprecated\b|\bnot thread[- ]safe\b"
    r"|\b(?:only\s+(?:be\s+)?(?:implemented|supported|available|works?|used)|is\s+(?:only\s+)?(?:implemented|supported)"
    rf"|not\s+(?:supported|available|implemented)|has\s+no\s+effect|does(?:n't|\s+not)\s+work)\s+(?:on|in)\s+(?:the\s+)?"
    rf"{_PLATFORMS}\b", re.I)


def _line_kinds(lines: list[str]) -> list[str]:
    """What each line of a description is: "text", "note" ([b]Note:[/b] / [b]Warning:[/b]), "item" (starts with
    "- "), "code" (a code block, its markers included), "other" (an image, a bold heading such as [b]Example:[/b])
    or "blank"."""
    kinds, code = [], None
    for ln in lines:
        if code:
            kinds.append("code")
            if f"[/{code}]" in ln:
                code = None
            continue
        m = re.match(r"\[(codeblocks|codeblock)\b", ln)
        if m:
            kinds.append("code")
            if f"[/{m.group(1)}]" not in ln:
                code = m.group(1)
            continue
        if not ln:
            kinds.append("blank")
        elif _NOTE_PARA.match(ln):
            kinds.append("note")
        elif _SKIP_PARA.match(ln):
            kinds.append("other")
        elif re.match(r"-[ \t]+\S", ln):
            kinds.append("item")
        else:
            kinds.append("text")
    return kinds


def _list_items(lines: list[str], start: int) -> list[str]:
    """The list items on the lines from `start` on (those of a sentence ending in ":")."""
    items = []
    for ln in lines[start:]:
        if not _LIST_ITEM.match(ln):
            break
        items.append(ln)
    return items


def _compact_list(items: list[str], limit: int = LIST_CHARS) -> tuple[str, int]:
    """(the items as one run of text, how many it gives): just their code names when every item starts with one
    ("`major`, `minor`, `patch`"), else the items themselves joined with semicolons. Items past `limit` characters
    are left out (the caller says so); ("", 0) when not even the first fits."""
    heads = [_ITEM_HEAD.match(it) for it in items]
    if items and all(heads):
        parts, sep = [clean_bbcode(h.group(1)) for h in heads], ", "
    else:
        parts, sep = [], "; "
        for it in items:
            body = it[1:].strip() if it.startswith("-") else it
            t = clean_bbcode(body).rstrip(" ;.,")
            first = re.match(r"[A-Za-z]+", body)
            if t and first and first.group(0) in _ITEM_LOWER:
                t = t[0].lower() + t[1:]
            parts.append(t)
    out, n = "", 0
    for part in parts:
        nxt = f"{out}{sep}{part}" if out else part
        if len(nxt) > limit:
            break
        out, n = nxt, n + 1
    return out, n


def _caveats(lines: list[str], kinds: list[str], have: str) -> list[tuple[int, str]]:
    """(line, text) of the notes that say where or how a member can be used at all ("Only available in editor
    builds.", "This method only works on Android and iOS.", deprecated, not thread-safe): each note's first sentence,
    if it's one of those and short. At most MAX_CAVEATS, none that `have` already says."""
    out: list[tuple[int, str]] = []
    for j, ln in enumerate(lines):
        if kinds[j] != "note":
            continue
        sents = _sentences(clean_bbcode(_NOTE_PARA.sub("", ln, count=1)))
        first = sents[0] if sents else ""
        if not first or len(first) > CAVEAT_CHARS or not _CAVEAT.search(first):
            continue
        if not first.endswith((".", "!", "?")):
            first += "."
        if first.lower() in have.lower() or any(first == t for _, t in out):
            continue
        out.append((j, first))
        if len(out) >= MAX_CAVEATS:
            break
    return out


def purpose(raw: str, min_chars: int = MIN_PURPOSE_CHARS) -> tuple[str, str]:
    """(plain-text purpose, raw span) from a description: its first sentence, plus the second when the first is
    shorter than `min_chars`. Paragraphs that are notes, warnings or code are passed over. ('', '') when there is
    no usable text.

    A purpose never ends on a sentence that introduces a list ("range() can be called in three ways:"): the list is
    given after it, compactly (its items' code names, "`range(n: int)`, `range(b: int, n: int)`, …", or the items
    themselves), up to LIST_CHARS characters; when it's longer, a second sentence that introduces it is left out,
    and a first one gives the items that fit and says how many more there are. Notes that say where the member can
    be used at all ("Only available in editor builds.", "This method only works on Android and iOS.", deprecated,
    not thread-safe) are added after it. The span is the raw text all of it was read from, verbatim and in one piece
    (a note past a code block is added to the purpose but not to the span)."""
    lines = [ln.strip() for ln in (raw or "").split("\n")]
    kinds = _line_kinds(lines)
    offsets, at = [], 0
    for ln in lines:
        offsets.append(at)
        at += len(ln) + 1
    joined = "\n".join(lines)
    k = 0
    while k < len(lines):
        para = lines[k]
        if kinds[k] != "text":
            k += 1
            continue
        sents = _sentences(para)
        if not sents:
            k += 1
            continue
        chosen = sents[:1]
        if len(clean_bbcode(sents[0])) < min_chars and len(sents) > 1:
            chosen = sents[:2]
        text = clean_bbcode(" ".join(chosen))
        last_line = k
        if text.endswith(":"):
            # The last chosen sentence introduces what follows (it's the paragraph's last: sentences end at .!?).
            items = _list_items(lines, k + 1)
            listed, n = _compact_list(items)
            if listed and (n == len(items) or len(chosen) == 1):
                more = f" (and {len(items) - n} more)" if n < len(items) else ""
                text = f"{text} {listed}{more}."
                last_line = k + len(items)
            elif len(chosen) > 1:
                chosen = chosen[:1]
                text = clean_bbcode(chosen[0])
            else:
                k += 1 + len(items)          # nothing to say from this paragraph: the next one, past its list
                continue
        if not text:
            k += 1
            continue
        a = offsets[k] + para.find(chosen[0])
        b = (offsets[last_line] + len(lines[last_line]) if last_line > k
             else offsets[k] + para.find(chosen[-1], a - offsets[k]) + len(chosen[-1]))
        for j, note in _caveats(lines, kinds, text):
            if not text.endswith((".", "!", "?")):
                text += "."
            text = f"{text} {note}"
            lo, hi = (j, k) if j < k else (last_line, j)
            if "code" not in kinds[lo:hi + 1]:        # the span stays one verbatim piece with no code in it
                a, b = min(a, offsets[j]), max(b, offsets[j] + len(lines[j]))
        return text, joined[a:b]
    return "", ""


def _desc(el) -> str:
    """An element's description text with each line's indentation removed (Godot's XML indents with tabs)."""
    if el is None or el.text is None:
        return ""
    return "\n".join(ln.strip() for ln in el.text.strip().splitlines()).strip()


def gd_type(type_: str | None, enum: str | None = None, bitfield: bool = False) -> str:
    """A type as GDScript writes it: an enum's name for an enum-typed int (`Input.MouseMode`), `int` for a
    bitfield, `Array[Node3D]` for the XML's `Node3D[]`."""
    t = type_ or "Variant"
    if enum and not bitfield:
        return enum
    if bitfield:
        return "int"
    m = re.fullmatch(r"(.+)\[\]", t)
    return f"Array[{m.group(1)}]" if m else t


# The class reference writes these types' values as a flat list of numbers, which no GDScript constructor takes:
# {type: (vector type, numbers per vector, vectors)}. gd_value regroups them.
_FLAT_VALUES = {"Transform3D": ("Vector3", 3, 4), "Basis": ("Vector3", 3, 3), "Transform2D": ("Vector2", 2, 3),
                "AABB": ("Vector3", 3, 2), "Projection": ("Vector4", 4, 4)}
_NUMBER = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?|-?inf|nan"
# Packed arrays the class reference writes as a flat list of numbers: {type: (element type or None, numbers each)}.
# GDScript builds them from an Array: PackedVector2Array([Vector2(0, 0), Vector2(0, 1)]), PackedInt32Array([0]).
_FLAT_PACKED = {"PackedVector2Array": ("Vector2", 2), "PackedVector3Array": ("Vector3", 3),
                "PackedVector4Array": ("Vector4", 4), "PackedColorArray": ("Color", 4), "PackedByteArray": (None, 1),
                "PackedInt32Array": (None, 1), "PackedInt64Array": (None, 1), "PackedFloat32Array": (None, 1),
                "PackedFloat64Array": (None, 1)}


def gd_value(value: str | None) -> str | None:
    """A default or constant value from the class reference, written as GDScript writes it. The XML writes some
    types' values in a notation no GDScript constructor accepts; those are rewritten:

    - `Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)` → `Transform3D(Vector3(1, 0, 0), Vector3(0, 1, 0),
      Vector3(0, 0, 1), Vector3(0, 0, 0))`; likewise Basis (three Vector3), Transform2D (three Vector2), AABB (two
      Vector3) and Projection (four Vector4);
    - packed arrays of numbers: `PackedVector2Array(0, 0, 0, 1)` → `PackedVector2Array([Vector2(0, 0), Vector2(0,
      1)])`, `PackedColorArray(...)` likewise with Color, `PackedFloat32Array(0, 1)` → `PackedFloat32Array([0, 1])`;
    - `inf` / `nan` → `INF` / `NAN` (GDScript's constants), inside a constructor or alone.

    Anything else (`Vector3(0, 0, -1)`, `Color(1, 1, 1, 1)`, `&""`, `NodePath("")`, `[]`) is valid already and comes
    back as it is, as does None."""
    if value is None:
        return None
    v = value.strip()
    if '"' in v or "'" in v:
        return value
    m = re.fullmatch(r"([A-Za-z]\w*)\((.*)\)", v)
    nums = [x.strip() for x in m.group(2).split(",")] if m and m.group(2).strip() else []
    if nums and all(re.fullmatch(_NUMBER, x) for x in nums):
        if m.group(1) in _FLAT_VALUES:
            vec, per, count = _FLAT_VALUES[m.group(1)]
            if len(nums) == per * count:
                groups = [", ".join(nums[i:i + per]) for i in range(0, len(nums), per)]
                v = f"{m.group(1)}(" + ", ".join(f"{vec}({g})" for g in groups) + ")"
        elif m.group(1) in _FLAT_PACKED:
            elem, per = _FLAT_PACKED[m.group(1)]
            if len(nums) % per == 0:
                items = [", ".join(nums[i:i + per]) for i in range(0, len(nums), per)]
                v = f"{m.group(1)}([" + ", ".join(f"{elem}({x})" if elem else x for x in items) + "])"
    return re.sub(r"(?<![\w.])(-?)(inf|nan)(?!\w)", lambda k: k.group(1) + k.group(2).upper(), v)


def _args(el) -> list[dict]:
    params = sorted(el.findall("param"), key=lambda p: int(p.get("index", "0") or 0))
    return [{"name": p.get("name", ""), "type": gd_type(p.get("type"), p.get("enum"), p.get("is_bitfield") == "true"),
             "default": p.get("default")} for p in params]


def _arg_text(a: dict, value=None) -> str:
    v = (value or gd_value)(a["default"]) if a.get("default") is not None else None
    return f"{a['name']}: {a['type']}" + (f" = {v}" if v is not None else "")


def signature(entry: dict, kind: str = "method", name: str | None = None) -> str:
    """A member as GDScript would write it. `name` replaces the member's name (for fill-in-the-blank questions).

    - method / constructor / operator: `look_at(target: Vector3, up: Vector3 = Vector3(0, 1, 0)) -> void`; a
      vararg method ends its arguments with `...`.
    - annotation: `@export_range(min: float, max: float, step: float = 1.0, ...)`, or `@onready` with no arguments.
    - property: `velocity: Vector3 = Vector3(0, 0, 0)`; signal: `body_entered(body: Node3D)`; constant:
      `FORWARD = Vector3(0, 0, -1)`.

    Defaults and values are written as GDScript writes them (`gd_value`): `basis: Basis = Basis(Vector3(1, 0, 0),
    Vector3(0, 1, 0), Vector3(0, 0, 1))`, not the class reference's `Basis(1, 0, 0, 0, 1, 0, 0, 0, 1)`."""
    return _render(entry, kind, name, gd_value)


def _render(entry: dict, kind: str, name: str | None, value) -> str:
    """`signature` with `value` turning defaults and constant values into text (`gd_value`, or `str` for the class
    reference's own notation, which earlier versions of this module wrote)."""
    n = entry["name"] if name is None else name
    if kind == "property":
        return f"{n}: {entry['type']}" + (f" = {value(entry['default'])}" if entry.get("default") is not None else "")
    if kind == "constant":
        return f"{n} = {value(entry['value'])}"
    args = [_arg_text(a, value) for a in entry.get("args", [])]
    if "vararg" in entry.get("qualifiers", []):
        args.append("...")
    if kind == "signal":
        return f"{n}({', '.join(args)})"
    if kind == "annotation":
        return f"{n}({', '.join(args)})" if args else n
    return f"{n}({', '.join(args)}) -> {entry.get('return') or 'void'}"


def _callable(el) -> dict:
    ret = el.find("return")
    entry = {"name": el.get("name", ""),
             "return": gd_type(ret.get("type"), ret.get("enum"), ret.get("is_bitfield") == "true") if ret is not None else "void",
             "args": _args(el), "qualifiers": (el.get("qualifiers") or "").split(),
             "description": _desc(el.find("description")), "deprecated": el.get("deprecated"),
             "experimental": el.get("experimental")}
    return entry


def parse_class(xml: str | bytes) -> dict:
    """One class page of the class reference (`doc/classes/<Name>.xml`) as a dict:

        {"name", "inherits", "brief", "description", "deprecated", "experimental",
         "methods": [{"name", "return", "args": [{"name", "type", "default"}], "qualifiers", "description",
                      "deprecated", "experimental", "signature"}],
         "properties": [{"name", "type", "default", "setter", "getter", "description", "deprecated", "signature"}],
         "signals": [{"name", "args", "description", "deprecated", "signature"}],
         "constants": [{"name", "value", "enum", "is_bitfield", "description", "deprecated", "signature"}],
         "annotations": [...like methods...], "constructors": [...], "operators": [...],
         "overrides": <count of inherited properties this class only gives a new default>, "theme_items": <count>}

    Descriptions are kept as written (Godot's markup included, indentation removed): `clean_bbcode` makes plain
    text of them, and a fact's span quotes them. Types are written as GDScript writes them (`gd_type`). Raises
    ValueError for text that isn't a class page."""
    try:
        root = ET.fromstring(xml if isinstance(xml, (bytes, str)) else str(xml))
    except ET.ParseError as e:
        raise ValueError(f"Not a Godot class page (bad XML: {e})") from None
    if root.tag != "class" or not root.get("name"):
        raise ValueError(f"Not a Godot class page (root element <{root.tag}>, expected <class name=...>)")
    cls = {"name": root.get("name"), "inherits": root.get("inherits") or None,
           "brief": _desc(root.find("brief_description")), "description": _desc(root.find("description")),
           "deprecated": root.get("deprecated"), "experimental": root.get("experimental"),
           "methods": [], "properties": [], "signals": [], "constants": [], "annotations": [], "constructors": [],
           "operators": [], "overrides": 0, "theme_items": 0}
    for tag, key, kind in (("methods/method", "methods", "method"), ("annotations/annotation", "annotations", "annotation"),
                           ("constructors/constructor", "constructors", "constructor"),
                           ("operators/operator", "operators", "operator")):
        for el in root.findall(tag):
            entry = _callable(el)
            entry["signature"] = signature(entry, kind)
            cls[key].append(entry)
    for el in root.findall("members/member"):
        if el.get("overrides"):
            cls["overrides"] += 1
            continue
        entry = {"name": el.get("name", ""),
                 "type": gd_type(el.get("type"), el.get("enum"), el.get("is_bitfield") == "true"),
                 "default": el.get("default"), "setter": el.get("setter") or None, "getter": el.get("getter") or None,
                 "description": _desc(el), "deprecated": el.get("deprecated"), "experimental": el.get("experimental")}
        entry["signature"] = signature(entry, "property")
        cls["properties"].append(entry)
    for el in root.findall("signals/signal"):
        entry = {"name": el.get("name", ""), "args": _args(el), "qualifiers": [],
                 "description": _desc(el.find("description")), "deprecated": el.get("deprecated"),
                 "experimental": el.get("experimental")}
        entry["signature"] = signature(entry, "signal")
        cls["signals"].append(entry)
    for el in root.findall("constants/constant"):
        entry = {"name": el.get("name", ""), "value": el.get("value", ""), "enum": el.get("enum") or None,
                 "is_bitfield": el.get("is_bitfield") == "true", "description": _desc(el),
                 "deprecated": el.get("deprecated"), "experimental": el.get("experimental")}
        entry["signature"] = signature(entry, "constant")
        cls["constants"].append(entry)
    cls["theme_items"] = len(root.findall("theme_items/theme_item"))
    return cls


# ====================================================================================== facts from a class


def _fact_id(f: dict) -> str:
    """A fact id made from what the fact says, so a rerun (or another machine) gives the same fact the same id."""
    return "gd-" + hashlib.sha1((fact_key(f) or f.get("statement", "")).encode("utf-8")).hexdigest()[:12]


def _withdraw(rep: dict, fid: str, statement: str, reason: str, instead: str | None = None):
    """Record that a fact an earlier version of this module wrote is now known to be wrong: `seed_pack` marks it
    rejected in a pack that holds it (unless you edited it). Listed in `report["withdrawn_facts"]`."""
    items = rep.setdefault("withdrawn_facts", [])
    if not any(w["id"] == fid for w in items):
        items.append({"id": fid, "statement": statement, "reason": reason, "instead": instead})


def _finish(f: dict, tags: list[str]) -> dict:
    f.setdefault("aliases", [])
    f["status"] = "confirmed"
    f["confidence"] = 1.0
    f["added_by"] = ADDED_BY
    f["tags"] = list(dict.fromkeys(t for t in tags if t))
    f["id"] = _fact_id(f)
    return f


_MEMBER_KINDS = (("methods", "method"), ("properties", "property"), ("signals", "signal"),
                 ("constants", "constant"), ("annotations", "annotation"))
_ANCHOR_KIND = {"method": "method", "property": "property", "signal": "signal", "constant": "constant",
                "annotation": "annotation"}


def _mentions(cls: dict) -> dict[str, int]:
    """How often the class's own text (its description and its members') names each member with a reference tag."""
    blob = "\n".join([cls.get("brief", ""), cls.get("description", "")]
                     + [m.get("description", "") for key, _ in _MEMBER_KINDS for m in cls.get(key, [])])
    counts: dict[str, int] = {}
    for m in re.finditer(r"\[(?:method|member|signal|constant|annotation) ([^\]]+)\]", blob):
        target = m.group(1).strip()
        if "." in target and not target.startswith("@"):
            owner, _, target = target.rpartition(".")
            if owner != cls["name"]:
                continue
        counts[target] = counts.get(target, 0) + 1
    return counts


def _what(kind: str, entry: dict) -> str:
    q = entry.get("qualifiers", [])
    if kind == "method":
        return "static method" if "static" in q else ("virtual method" if "virtual" in q else "method")
    if kind == "constant" and entry.get("enum"):
        return f"{entry['enum']} constant"
    return kind


def _native_only(entry: dict) -> bool:
    """Whether a member uses C++ pointer types (`const AudioFrame*`): such virtual methods are for GDExtension, and
    their signatures aren't GDScript."""
    types = [entry.get("type"), entry.get("return")] + [a.get("type") for a in entry.get("args") or []]
    return any("*" in (t or "") for t in types)


def _replacement(message: str) -> list[str]:
    """What a deprecation message says to use instead: the names it references ([method X], [member X], [X])."""
    out = []
    for m in re.finditer(r"\[(?:(method|member|constant|signal|annotation) )?(@?[A-Za-z_][\w.@]*)\]", message or ""):
        if m.group(1) is None and m.group(2) in _FORMAT_TAGS:       # [Color] is a class link, [color] a tag
            continue
        name = m.group(2) + ("()" if m.group(1) == "method" else "")
        if name not in out:
            out.append(name)
    return out


def facts_from_class(cls: dict, version: str = VERSION, max_members: int = MAX_MEMBERS_PER_CLASS,
                     report: dict | None = None, file_url: str | None = None) -> list[dict]:
    """Facts about one class (a `parse_class` dict), ready for `Pack.add_facts`.

    - One about the class: what it is (its brief description) and what it inherits.
    - One per important member, at most `max_members`: `PRIORITY`'s members for the class first, then those the
      class's own text mentions most, then the rest in page order. Each says the member's GDScript signature and
      what it does (the first sentence of its description, cleaned of markup). Members left out over the cap are
      listed in `report["skipped_members"][<class>]` and counted. Members with no description are passed over
      (counted), unless the cap leaves room.
    - One `update` fact per deprecated member (and for a deprecated class), saying what to use instead. These
      don't count toward the cap.

    Constructors, operators, theme items and inherited-property overrides aren't made into facts (counted), nor
    are members with C++ pointer types (GDExtension virtuals such as `_mix(buffer: AudioFrame*, ...)`: listed in
    `report["native_only_members"]`)."""
    rep = _report(report)
    name, mnr = cls["name"], minor(version)
    branch = mnr
    ref = CLASS_REF.format(minor=mnr)
    tags = ["godot", mnr, name]
    facts: list[dict] = []

    def source(kind: str | None = None, member: str | None = None, span: str = "") -> dict:
        s = {"kind": "doc", "ref": ref, "url": class_page(name, branch, _ANCHOR_KIND.get(kind or ""), member),
             "file": file_url or class_url(name, version)}
        if span:
            s["span"] = span
        return s

    # The class itself.
    brief_text, brief_span = purpose(cls.get("brief") or cls.get("description", ""), min_chars=0)
    if not brief_text:
        brief_text, brief_span = purpose(cls.get("description", ""))
    exp = " (experimental)" if cls.get("experimental") is not None else ""
    if cls.get("inherits"):
        if re.match(r"(?:A|An|The) ", brief_text):
            said = f"is {brief_text[0].lower()}{brief_text[1:]}"
        else:
            said = f"— {brief_text}" if brief_text else "is a class"
        statement = f"In Godot {mnr}, {name}{exp} (inherits {cls['inherits']}) {said}"
        rel, obj = "inherits", cls["inherits"]
    else:
        statement = f"In Godot {mnr}, {name}{exp}: {brief_text}" if brief_text else f"In Godot {mnr}, {name} is a built-in type."
        rel, obj = "is", brief_text or "a built-in type"
    if not statement.endswith((".", "!", "?")):
        statement += "."
    facts.append(_finish({"subject": name, "relation": rel, "object": obj, "statement": statement, "kind": "new",
                          "source": source(span=brief_span), "godot": {"type": "class", "class": name,
                                                                        "inherits": cls.get("inherits")}}, tags))
    if cls.get("deprecated") is not None:
        msg = clean_bbcode(cls["deprecated"])
        facts.append(_finish({"subject": name, "relation": "deprecated", "object": msg or "deprecated",
                              "statement": f"In Godot {mnr}, the class {name} is deprecated." + (f" {msg}" if msg else ""),
                              "kind": "update", "aliases": [], "source": source(span=cls["deprecated"]),
                              "godot": {"type": "deprecation", "class": name, "member": None, "member_kind": "class",
                                        "use_instead": _replacement(cls["deprecated"])}}, tags + ["deprecated"]))

    # Members: deprecated ones become update facts; the rest are ranked and capped.
    prio = {m: i for i, m in enumerate(PRIORITY.get(name, []))}
    mentions = _mentions(cls)
    candidates = []
    order = 0
    for key, kind in _MEMBER_KINDS:
        for entry in cls.get(key, []):
            order += 1
            if entry.get("deprecated") is not None:
                msg = clean_bbcode(entry["deprecated"])
                instead = _replacement(entry["deprecated"])
                called = entry["name"] + ("()" if kind == "method" else "")
                facts.append(_finish({
                    "subject": f"{name}.{entry['name']}", "relation": "deprecated", "object": msg or "deprecated",
                    "statement": f"In Godot {mnr}, the {name} {_what(kind, entry)} `{called}` is deprecated."
                                 + (f" {msg}" if msg else ""),
                    "kind": "update", "aliases": [entry["name"]],
                    "source": source(kind, entry["name"], entry["deprecated"]),
                    "godot": {"type": "deprecation", "class": name, "member": entry["name"], "member_kind": kind,
                              "use_instead": instead}}, tags + ["deprecated"]))
                _count(rep, "deprecated members (update facts)")
                continue
            if _native_only(entry):
                rep.setdefault("native_only_members", {}).setdefault(name, []).append(entry["name"])
                _count(rep, "members with C++ pointer types (GDExtension only, not GDScript) not made into facts")
                continue
            text, span = purpose(entry.get("description", ""))
            rank = (0 if entry["name"] in prio else 1, prio.get(entry["name"], 0), -mentions.get(entry["name"], 0),
                    0 if text else 1,
                    0 if kind != "constant" or not re.fullmatch(r"-?\d+", entry.get("value", "")) else 1, order)
            candidates.append((rank, kind, entry, text, span))
    candidates.sort(key=lambda c: c[0])
    kept, skipped = candidates[:max(0, max_members)], candidates[max(0, max_members):]
    no_text = 0
    for _, kind, entry, text, span in kept:
        what = _what(kind, entry)
        display = signature(entry, kind)
        if text:
            statement = f"In Godot {mnr}, the {name} {what} `{display}`: {text}"
        else:
            no_text += 1
            statement = f"In Godot {mnr}, {name} has the {what} `{display}`."
        subject = f"{name}.{entry['name']}" if kind != "annotation" else entry["name"]
        g = {"type": kind, "class": name, "member": entry["name"], "what": what, "signature": display,
             "purpose": text, "value": gd_value(entry.get("value")), "member_type": entry.get("type"),
             "return": entry.get("return")}
        if entry.get("value") is not None and g["value"] != entry["value"]:
            g["docs_value"] = entry["value"]           # the class reference's own notation, for the record
        f = _finish({"subject": subject, "relation": kind, "object": display, "statement": statement, "kind": "new",
                     "aliases": [entry["name"]] if kind != "annotation" else [],
                     "source": source(kind, entry["name"], span), "godot": g}, tags)
        facts.append(f)
        legacy = _render(entry, kind, None, str)
        if legacy != display:
            # Earlier versions wrote the docs' notation, which Godot 4 can't parse: that fact is withdrawn.
            _withdraw(rep, _fact_id({"subject": subject, "relation": kind, "object": legacy}),
                      f"In Godot {mnr}, the {name} {what} `{legacy}`",
                      "written in the class reference's notation, not GDScript (now written as GDScript)", f["id"])
    if no_text:
        _count(rep, "member facts with no description (signature only)", no_text)
    if skipped:
        rep.setdefault("skipped_members", {})[name] = [c[2]["name"] for c in skipped]
        _count(rep, f"class members not made into facts (over the cap of {max_members} per class)", len(skipped))
    for key, label in (("constructors", "constructors"), ("operators", "operators")):
        if cls.get(key):
            _count(rep, f"{label} not made into facts", len(cls[key]))
    if cls.get("overrides"):
        _count(rep, "inherited property overrides not made into facts", cls["overrides"])
    if cls.get("theme_items"):
        _count(rep, "theme items not made into facts", cls["theme_items"])
    return facts


# ====================================================================================== RST helpers


def clean_rst(text: str) -> str:
    """Manual (reStructuredText) markup turned into plain text: ``code`` → `code`, :ref:`class_Node3D` → Node3D,
    :ref:`text <target>` → text, :abbr:`API (...)` → API, `text <url>`__ → text, **bold** / *em* → the text."""
    s = text or ""
    s = re.sub(r":ref:`([^`<]+?)\s*<[^`>]+>`", r"\1", s)
    s = re.sub(r":ref:`class_([^`]+)`", r"\1", s)
    s = re.sub(r":ref:`doc_([^`]+)`", lambda m: m.group(1).replace("_", " "), s)
    s = re.sub(r":(?:abbr|kbd|term|code|file|program|command):`([^`(]+?)(?:\s*\([^`]*\))?`", r"\1", s)
    s = re.sub(r"`([^`<]+?)\s*<[^`>]+>`__?", r"\1", s)
    s = re.sub(r"``(.+?)``", r"`\1`", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


_HEADING_CHARS = set("=-~^\"'`#*+:.")


def _is_underline(line: str, title: str) -> bool:
    s = line.rstrip()
    return bool(s) and len(set(s)) == 1 and s[0] in _HEADING_CHARS and len(s) >= max(3, len(title.rstrip()))


def rst_title(rst: str) -> str:
    """The page's title (the first heading), or ''."""
    lines = (rst or "").splitlines()
    for i in range(len(lines) - 1):
        if lines[i].strip() and not lines[i].startswith((".. ", " ")) and _is_underline(lines[i + 1], lines[i]):
            return lines[i].strip()
    return ""


def rst_sections(rst: str) -> list[dict]:
    """The page split at its headings: [{"part": 1, "heading": ..., "text": ...}], text as written (markup kept).
    Text before the first heading is a section with heading "" unless it is only labels (`.. _doc_x:`); a heading
    with no text of its own before the next one (often the page title) makes no section."""
    lines = (rst or "").splitlines()
    sections, heading, buf = [], "", []
    i = 0

    def has_text(chunk: list[str]) -> bool:
        return any(ln.strip() and not re.match(r"\s*\.\. _[^:]+:\s*$", ln) for ln in chunk)
    while i < len(lines):
        ln = lines[i]
        if i + 1 < len(lines) and ln.strip() and not ln.startswith((" ", "\t", ".. ")) \
                and _is_underline(lines[i + 1], ln) and not _is_underline(ln, ln):
            if has_text(buf):
                sections.append({"heading": heading, "text": "\n".join(buf).strip()})
            heading, buf = ln.strip(), []
            i += 2
            continue
        buf.append(ln)
        i += 1
    if has_text(buf):
        sections.append({"heading": heading, "text": "\n".join(buf).strip()})
    return [{"part": n, **s} for n, s in enumerate(sections, 1)]


def _rst_blocks(rst: str):
    """Yield (kind, text, heading, group) for each paragraph and bullet of a page outside literal blocks,
    directives and tables: kind "bullet" or "para", text with its line breaks joined by single spaces. `heading`
    is the section heading above it, `group` the last bold line (**Methods**) in that section. Grid tables are
    yielded whole as ("grid", lines, …) and simple tables as ("simple", lines, …)."""
    lines = (rst or "").splitlines()
    heading, group = "", ""
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        s = ln.strip()
        if i + 1 < n and s and not ln.startswith((" ", "\t", ".. ")) and _is_underline(lines[i + 1], ln) \
                and not _is_underline(ln, ln):
            heading, group = s, ""
            i += 2
            continue
        if not s:
            i += 1
            continue
        if re.fullmatch(r"\*\*[^*]+\*\*", s):
            group = s.strip("*").strip()
            i += 1
            continue
        if s.startswith("+-") or s.startswith("+="):
            tbl = []
            while i < n and lines[i].strip().startswith(("+", "|")):
                tbl.append(lines[i].rstrip())
                i += 1
            yield "grid", tbl, heading, group
            continue
        if re.fullmatch(r"=+(\s+=+)+", s):
            tbl = [ln.rstrip()]
            i += 1
            rules = 1
            while i < n and rules < 3:
                if re.fullmatch(r"=+(\s+=+)+", lines[i].strip()):
                    rules += 1
                tbl.append(lines[i].rstrip())
                i += 1
            yield "simple", tbl, heading, group
            continue
        if s.startswith(".. ") or s == "::" or ln.startswith((" ", "\t")):
            # A directive, comment or indented block: skip it and everything indented under it.
            i += 1
            while i < n and (not lines[i].strip() or lines[i].startswith((" ", "\t"))):
                i += 1
            continue
        if s.startswith("- ") or s.startswith("* "):
            parts = [s[2:]]
            i += 1
            while i < n and lines[i].strip() and lines[i].startswith("  ") and not lines[i].lstrip().startswith(("- ", ".. ")):
                parts.append(lines[i].strip())
                i += 1
            yield "bullet", " ".join(parts), heading, group
            continue
        parts = [s]
        literal = s.endswith("::")
        i += 1
        while i < n and lines[i].strip() and not lines[i].startswith((" ", "\t")) \
                and not lines[i].strip().startswith(("- ", ".. ", "+-", "**")) \
                and not (i + 1 < n and _is_underline(lines[i + 1], lines[i])):
            parts.append(lines[i].strip())
            literal = literal or lines[i].strip().endswith("::")
            i += 1
        yield "para", " ".join(parts), heading, group
        if literal:
            while i < n and (not lines[i].strip() or lines[i].startswith((" ", "\t"))):
                i += 1


def parse_grid_table(lines: list[str]) -> tuple[list[str], list[dict]]:
    """A reStructuredText grid table as (header cells, rows). Each row is {"cells": [...], "line": <the table line
    the row starts on, as written>}. A cell that spans several rows (a border with no line under it in that column)
    gives its text to each of them; multi-line cells are joined with spaces."""
    if not lines:
        return [], []
    top = lines[0]
    bounds = [i for i, ch in enumerate(top) if ch == "+"]
    cols = list(zip(bounds, bounds[1:]))
    rows: list[dict] = []
    header: list[str] = []
    pending = [{"text": [], "rows": []} for _ in cols]
    current = None
    header_rows = 0

    def close(c):
        text = " ".join(t for t in pending[c]["text"] if t).strip()
        for r in pending[c]["rows"]:
            rows[r]["cells"][c] = text
        pending[c] = {"text": [], "rows": []}

    for ln in lines[1:]:
        if ln.startswith("+"):
            closed0 = False
            for c, (a, b) in enumerate(cols):
                seg = ln[a + 1:b] if len(ln) > a + 1 else ""
                if seg and set(seg) <= {"-", "="}:
                    close(c)
                    closed0 = closed0 or c == 0
            if "=" in ln:
                header_rows = len(rows)
            if closed0:
                current = None
            continue
        if not ln.startswith("|"):
            continue
        if current is None:
            rows.append({"cells": [""] * len(cols), "line": ln})
            current = len(rows) - 1
        for c, (a, b) in enumerate(cols):
            if current not in pending[c]["rows"]:
                pending[c]["rows"].append(current)
            pending[c]["text"].append(ln[a + 1:b].strip() if len(ln) > a + 1 else "")
    for c in range(len(cols)):
        close(c)
    if header_rows:
        header = rows[0]["cells"]
        rows = rows[header_rows:]
    return header, rows


# ====================================================================================== migration facts

# How the guides write a rename between two ``code`` spans: the text between them, and optionally what must come
# right before the first ("rename ``.shader`` files to ``.gdshader``").
_PAIR_RULES = [
    (None, r"(?:[a-z]+ ){0,3}(?:is|are) now"),
    (None, r"becomes"),
    (None, r"(?:property |method |signal )?(?:was|were|is|are) (?:inverted and )?(?:renamed to|replaced by|replaced with)"),
    (None, r"(?:renamed to|replaced by|replaced with)"),
    (None, r"(?:should|must|will have to) be (?:converted|replaced|renamed) (?:to|with)"),
    (None, r"is no longer used and should be converted to"),
    (None, r"keyword converted to the"),
    (None, r"property on [^`]{1,60}? will have to be replaced with"),
    (r"\breplace(?: some)?\s*$", r"calls with"),
    (r"\brename\s*$", r"(?:files )?to"),
]
_OWNER = r"(@?[A-Z][\w@]*(?:(?:\s*,\s*|\s+and\s+)@?[A-Z][\w@]*)*)"
_RENAME_WORDS = re.compile(r"\b(?:is now|are now|becomes|renamed|replaced by|replaced with|converted to)\b")
_GROUP_WHAT = {"methods": "method", "properties": "property", "signals": "signal", "constants": "constant",
               "enums": "enum value"}


def _versions(rst: str, page: str) -> tuple[str, str]:
    m = re.search(r"Upgrading from Godot ([\d.x]+) to Godot ([\d.x]+)", rst_title(rst) or rst[:400])
    if m:
        return f"Godot {m.group(1)}", f"Godot {m.group(2)}"
    m = re.search(r"upgrading_to_godot_(\d+(?:\.\d+)?)", page)
    if m and "." in m.group(1):
        a, b = m.group(1).split(".")
        return f"Godot {a}.{int(b) - 1}", f"Godot {m.group(1)}"
    return "Godot 3", "Godot 4"


def _owners(text: str) -> list[str]:
    return [o for o in re.split(r"\s*,\s*|\s+and\s+", text.strip()) if o]


def _plain_name(name: str) -> str:
    """A name for a fact's subject/object: trailing "()" taken off, so "add_animation()" (the guide) and
    "add_animation" (the upgrade tool's table) are the same name."""
    n = name.strip()
    return n[:-2] if n.endswith("()") else n


def _qualify(owner: str | None, name: str) -> str:
    n = _plain_name(name)
    return f"{owner}.{n}" if owner and not n.startswith(owner + ".") else n


def rename_fact(old: str, new: str, what: str = "", owner: str | None = None, vfrom: str = "Godot 3",
                vto: str = "Godot 4", note: str = "", source: dict | None = None, tags=(), removed: bool = False,
                version: str = VERSION) -> dict:
    """An `update` fact saying `old` (in `vfrom`) is `new` (in `vto`).

    The subject is the new name (with its class when there is one: "Camera3D.far"), the relation "replaces", the
    object the old name and version ("Camera3D.zfar (Godot 3)"), and the old name is an alias (so retrieval finds
    the fact when a question uses the old name). The same rename read from two places gives the same triple, so a
    pack keeps it once.

    `removed=True` is for a class that was removed rather than renamed, `new` being its closest approximation.
    "A or B" is read as alternatives (`godot["alternatives"]`). A lone stand-in base type (`PLACEHOLDER_TYPES`:
    an old project loads a removed Occluder as a plain Node3D) is said to be a stand-in, not a replacement
    (`godot["placeholder"]`)."""
    mnr = minor(version)
    alts = [a.strip() for a in re.split(r"\s+or\s+", new) if a.strip()] or [new]
    placeholder = bool(removed and len(alts) == 1 and alts[0] in PLACEHOLDER_TYPES)
    if what == "class" or (not owner and not what and re.fullmatch(r"[A-Z]\w*", old)
                           and re.fullmatch(r"[A-Z][\w ]*", new)):
        if placeholder:
            statement = (f"In {vto}, {vfrom}'s `{old}` was removed: upgrading an old project turns it into a plain "
                         f"`{new}`, a stand-in rather than a real replacement.")
        elif removed:
            statement = (f"In {vto}, {vfrom}'s `{old}` was removed; the closest replacement is "
                         + " or ".join(f"`{a}`" for a in alts) + ".")
        else:
            statement = f"In {vto}, `{new}` replaces {vfrom}'s `{old}`."
        what = what or "class"
    else:
        thing = f"{owner}'s {what} " if owner and what else (f"{owner}'s " if owner else (f"the {what} " if what else ""))
        statement = f"In {vto}, {thing}`{old}` from {vfrom} is now `{new}`."
    if note:
        statement += " " + note.strip()
    subject = _qualify(owner, new)
    aliases = list(dict.fromkeys([old, _plain_name(old), _qualify(owner, old)]))
    g = {"type": "rename", "old": old, "new": new, "what": what, "owner": owner, "from": vfrom, "to": vto,
         "removed": removed}
    if removed:
        g["alternatives"] = alts
        g["placeholder"] = placeholder
    f = {"subject": subject, "relation": "replaces", "object": f"{_qualify(owner, old)} ({vfrom})",
         "statement": statement, "kind": "update", "aliases": aliases,
         "source": dict(source) if source else {"kind": "doc"}, "godot": g}
    return _finish(f, ["godot", mnr, owner or _plain_name(new).split(".")[0], "migration", *tags])


def _named_classes(raw: str, exclude=()) -> list[str]:
    """Class names a table comment points to: `:ref:`class_X`` targets and node names ending in 2D/3D
    ("(OccluderInstance3D node)"), except those in `exclude` and the stand-in base types."""
    found = re.findall(r":ref:`class_(\w+)`", raw or "") + re.findall(r"\b([A-Z][A-Za-z0-9]*[23]D)\b",
                                                                     re.sub(r":ref:`[^`]*`", " ", raw or ""))
    skip = set(exclude) | PLACEHOLDER_TYPES
    return [n for n in dict.fromkeys(found) if n not in skip]


def _span(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


_WINDOW = 200     # characters before a pair of code names that are searched for its owner ("Camera3D's")


def _code_pairs(sentence: str):
    """(old, new, before, between, start) for each pair of consecutive ``code`` spans joined by a rename phrase.
    `before` is at most the `_WINDOW` characters before the first span (its owner is named just before it), and
    `start` is where the first span starts in the sentence."""
    lits = list(re.finditer(r"``(.+?)``", sentence))
    names_owner = bool(re.search(r"\w(?:'s|')\s+``", sentence))
    for a, b in zip(lits, lits[1:]):
        between = re.sub(r"\s+", " ", sentence[a.end():b.start()]).strip()
        if len(between) > 120:
            continue
        before = sentence[max(0, a.start() - _WINDOW):a.start()]
        for need_before, rule in _PAIR_RULES:
            if re.fullmatch(rule, between) and (need_before is None or re.search(need_before, before)):
                yield a.group(1), b.group(1), before, between, a.start()
                break
        else:
            # "Transform2D's ``xform()`` is ``mat * vec``": a bare "is" only where the sentence names an owner.
            if between == "is" and names_owner:
                yield a.group(1), b.group(1), before, between, a.start()


def facts_from_migration(rst: str, page: str = "tutorials/migrating/upgrading_to_godot_4.rst",
                         version: str = VERSION, report: dict | None = None) -> list[dict]:
    """Every rename an upgrade guide lists, as `update` facts, read by rule (no model): the guide's tables of
    renamed and removed nodes, the bullet lists of renamed methods, properties, signals and constants, shader
    hints, keywords, and (in the 4.x guides) the change tables' "renamed to" / "replaced by" rows.

    Each fact quotes the guide as its `span`: a table row's line exactly as written (padding and all, so a plain
    substring search of the page finds it), or the sentence with its line breaks and spaces evened out; either way
    `extract.span_problem(span, rst)` finds it. A sentence that reads like a rename ("is now", "renamed",
    "replaced by"…) but has no pair of code names the rules understand is recorded in the report as
    "rename sentence not understood", so gaps in the rules show up instead of vanishing.

    In the removed-node table, "Camera2D or Camera3D" gives one fact with two alternatives, a lone stand-in base type
    (Room → Node3D) is said to be a stand-in, and the classes the comment points to (OccluderInstance3D) are kept
    as `godot["see_also"]`, which the fact's test question accepts too."""
    rep = _report(report)
    mnr = minor(version)
    vfrom, vto = _versions(rst, page)
    title = rst_title(rst) or page
    base_src = {"kind": "doc", "ref": MANUAL_REF.format(page=title), "url": manual_page(page, mnr),
                "file": manual_url(page, mnr)}
    out: list[dict] = []

    def src(span: str, verbatim: bool = False) -> dict:
        return {**base_src, "span": span.strip() if verbatim else _span(span)}

    def add(f: dict):
        f["godot"]["origin"] = "guide"
        out.append(f)

    for kind, body, heading, group in _rst_blocks(rst):
        h = (heading or "").lower()
        if kind == "grid":
            header, rows = parse_grid_table(body)
            hdr = " ".join(header).lower()
            if "old name" in hdr and "new name" in hdr:
                for r in rows:
                    old, new = r["cells"][0].strip(), r["cells"][1].strip()
                    if old and new:
                        add(rename_fact(old, new, "class", None, vfrom, vto, source=src(r["line"], verbatim=True),
                                        version=version))
                    else:
                        _drop(rep, "table row without both names", f"migration {page}", r["line"])
            elif "removed node" in hdr:
                for r in rows:
                    old, new = r["cells"][0].strip(), r["cells"][1].strip()
                    raw_comment = r["cells"][2] if len(r["cells"]) > 2 else ""
                    comment = clean_rst(raw_comment)
                    if comment.startswith("See "):
                        comment = ""
                    if not (old and new):
                        _drop(rep, "table row without both names", f"migration {page}", r["line"])
                        continue
                    f = rename_fact(old, new, "class", None, vfrom, vto, note=comment,
                                    source=src(r["line"], verbatim=True), removed=True, version=version)
                    f["godot"]["see_also"] = _named_classes(raw_comment, exclude=[old, *f["godot"]["alternatives"]])
                    add(f)
            continue
        if kind == "simple":
            owner, owner_line, prev = None, "", ""
            width = len(body[0].split()[0]) if body and body[0].split() else 0
            for ln in body:
                first = ln[:width].strip() if width else ln.strip()
                if re.fullmatch(r"=+(\s+=+)*", ln.strip()) or not first or first.lower() == "change":
                    continue
                last, prev = prev, first
                if re.fullmatch(r"\*\*[^*]+\*\*", first):
                    owner, owner_line = first.strip("*").strip(), first
                    continue
                t = re.match(r"(?:Type|Class) renamed to ``([^`]+)``(.*)$", first)
                if t and owner:
                    # "**EditorSceneFormatImporterFBX**" then "Type renamed to ``…FBX2GLTF``": the row's owner is
                    # the old name. The span quotes both lines when they're next to each other.
                    span = f"{owner_line} {first}" if last == owner_line else first
                    add(rename_fact(owner, t.group(1), "class", None, vfrom, vto, source=src(span), version=version))
                    continue
                m = re.match(r"(Method|Property|Signal|Constant|Enum field|Enum|Class|Type|Annotation) ``([^`]+)`` "
                             r"(?:renamed to|replaced by|replaced with) ``([^`]+)``(.*)$", first)
                if m:
                    rest = clean_rst(m.group(4)).strip(" .")
                    note = f"It also {rest[4:]}." if rest.startswith("and ") else (f"({rest})" if rest else "")
                    add(rename_fact(m.group(2), m.group(3), m.group(1).lower(), owner, vfrom, vto, note=note,
                                    source=src(first), version=version))
                else:
                    _count(rep, f"change rows that aren't renames ({Path(page).stem})")
            continue
        text = body
        what_group = _GROUP_WHAT.get((group or "").lower(), "")
        if "shader" in h:
            what_group = "shader keyword"
        bullet_owner = None
        m = re.match(rf"\s*{_OWNER}(?:'s|')\s", clean_rst(text))
        if m:
            bullet_owner = m.group(1)
        for sentence in _sentences(text):
            pairs = list(_code_pairs(sentence))
            prev_owner = None
            if not pairs:
                if _RENAME_WORDS.search(sentence) and sentence.count("``") >= 4 and kind == "bullet":
                    _drop(rep, "rename sentence not understood", f"migration {page}", _span(sentence))
                continue
            # Worked out once per sentence (not per pair), so a long paragraph of pairs stays linear.
            sentence_src = src(sentence)
            starts_the = bool(re.match(r"\s*The\b", clean_rst(sentence[:_WINDOW])))
            lead = len(sentence) - len(sentence.lstrip())
            fe = re.search(r"\bFor\s+example\b", sentence)
            for old, new, before, between, start in pairs:
                plain_before = clean_rst(before)
                om = re.search(rf"{_OWNER}(?:'s|')\s*(?:(?:the|a)\s+)?$", plain_before)
                owner_text = om.group(1) if om else None
                if owner_text is None and prev_owner and re.search(r"\band\s*$", plain_before):
                    owner_text = prev_owner          # "X's ``a()`` is ``b`` and ``c()`` is ``d``"
                if owner_text is None and bullet_owner and not (fe and fe.end() <= start):
                    owner_text = bullet_owner if starts_the or start <= lead else None
                prev_owner = owner_text
                what = what_group
                words = re.match(r"((?:[a-z]+ ){1,3})(?:is|are) now$", between)
                if "keyword" in between:
                    what = "keyword"
                elif words and len(words.group(1).split()) > 1:
                    what = re.sub(r"\s+string$", "", words.group(1).strip())      # "property hint string is now"
                elif re.match(r"(property|method|signal)\b", between):
                    what = between.split()[0]
                elif re.search(r"\b(property|method|signal)\s*$", plain_before.strip()):
                    what = re.search(r"\b(property|method|signal)\s*$", plain_before.strip()).group(1)
                elif "property on" in between:
                    what = "property"
                if not what and old.endswith("()"):
                    what = "method"
                note = ""
                if "inverted" in between:
                    note = "Its meaning was inverted."
                for owner in (_owners(owner_text) if owner_text else [None]):
                    for alt in [n.strip() for n in re.split(r"\s+or\s+", new)] if " or " in new else [new]:
                        add(rename_fact(old, alt, what, owner, vfrom, vto, note=note, source=sentence_src,
                                        version=version))
    uniq, seen = [], set()
    for f in out:
        k = fact_key(f)
        if k in seen:
            continue
        seen.add(k)
        uniq.append(f)
    _count(rep, f"migration facts ({Path(page).stem})", len(uniq))
    return uniq


# ====================================================================================== the project upgrade tool


def _cpp_sections(cpp: str) -> dict[str, list[tuple[int, str]]]:
    """The rename tables in renames_map_3_to_4.cpp: {table name: [(line number, line), ...]}."""
    out: dict[str, list[tuple[int, str]]] = {}
    current = None
    for no, ln in enumerate((cpp or "").splitlines(), 1):
        m = re.match(r"const char \*RenamesMap3To4::(\w+)\[\]\[2\] = \{", ln)
        if m:
            current = m.group(1)
            out[current] = []
            continue
        if current and ln.startswith("};"):
            current = None
            continue
        if current:
            out[current].append((no, ln))
    return out


_MAP_ENTRY = re.compile(r'^\s*\{\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\}\s*,?\s*(?://\s*(.*))?$')
_MAP_WHAT = {"gdscript_function_renames": "method", "gdscript_properties_renames": "property",
             "gdscript_signals_renames": "signal", "builtin_types_renames": "class", "class_renames": "class",
             "shaders_renames": "shader keyword"}


def facts_from_renames_map(cpp: str, classes=GAMEPLAY_CLASSES, version: str = VERSION,
                           report: dict | None = None) -> list[dict]:
    """Renames from the project upgrade tool's table (`editor/project_upgrade/renames_map_3_to_4.cpp`, MIT), as
    `update` facts quoting the table's line.

    - `class_renames` (all of them: the guide leaves out the ones that only add `3D`, like MeshInstance →
      MeshInstance3D), `builtin_types_renames` (Transform → Transform3D, PoolStringArray → PackedStringArray) and
      `shaders_renames` (WORLD_MATRIX → MODEL_MATRIX).
    - Method, property and signal renames whose comment names one of `classes` (Node3D's translation → position),
      plus the global functions listed under @GlobalScope / @GDScript (deg2rad → deg_to_rad).

    A class "renamed" to a stand-in base type (TextFile → Node3D: the class was removed and the tool swaps in a
    plain node) becomes a "was removed" fact (`rename_fact(removed=True)`), except the real renames in
    `TOOL_REAL_RENAMES_TO_BASE` (Spatial → Node3D).

    Left out, and recorded in the report: lines known to be wrong (`TOOL_KNOWN_ERRORS`, and any getter renamed to a
    setter or the reverse), each with the reason (`dropped`); lines commented out in the table (the tool doesn't
    apply them; the guide lists the ones you must do by hand), renames of other classes, C# renames, project
    settings, enums and the input-map table (counted)."""
    rep = _report(report)
    mnr = minor(version)
    path = TOOL_FILES[0]
    base = {"kind": "doc", "ref": TOOL_REF.format(minor=mnr), "url": f"{GODOT_REPO}/blob/{version}/{path}",
            "file": tool_url(path, version)}
    wanted = set(classes or ())
    out: list[dict] = []
    for table, lines in _cpp_sections(cpp).items():
        what = _MAP_WHAT.get(table)
        entries = [(no, ln) for no, ln in lines if '{ "' in ln]
        if what is None:
            _count(rep, f"upgrade-tool renames not used ({table})", len(entries))
            continue
        block = None        # "@GlobalScope" / "@GDScript" while inside that block of the function table
        for no, ln in lines:
            s = ln.strip()
            if s.startswith("//") and '{ "' not in s:
                m = re.match(r"//\s*(@GlobalScope|@GDScript|Builtin types)\b", s)
                if m:
                    block = m.group(1) if m.group(1).startswith("@") else None
                continue
            if not s:
                continue
            if s.startswith("//"):
                _count(rep, "upgrade-tool renames not used (disabled in the tool)")
                continue
            m = _MAP_ENTRY.match(ln)
            if not m:
                continue
            old, new, comment = m.group(1), m.group(2), (m.group(3) or "").strip()
            wrong = TOOL_KNOWN_ERRORS.get((old, new))
            if wrong is None and table.startswith("gdscript_") and re.match(r"(get|set)_", old) \
                    and re.match(r"(get|set)_", new) and old[:4] != new[:4]:
                wrong = "a getter renamed to a setter, or the reverse"
            if wrong:
                _drop(rep, "upgrade-tool line known to be wrong", "upgrade tool", {"line": s, "why": wrong})
                for w_owner in ([o.strip() for o in comment.split("--")[0].split(",") if o.strip()] or [None]):
                    what_w = "class" if table in ("class_renames", "builtin_types_renames") else what
                    _withdraw(rep, rename_fact(old, new, what_w, w_owner if what_w != "class" else None,
                                               version=version)["id"],
                              f"{old} → {new}" + (f" ({w_owner})" if w_owner else ""), f"upgrade tool: {wrong}")
                continue
            owners: list[str] = []
            if table in ("gdscript_function_renames", "gdscript_properties_renames", "gdscript_signals_renames"):
                named = [o.strip() for o in comment.split("--")[0].split(",") if o.strip()] if comment else []
                if block and not named:
                    owners = [block]
                else:
                    owners = [o for o in named if o in wanted]
                    if not owners:
                        _count(rep, "upgrade-tool renames not used (class not in the set)")
                        continue
            src = {**base, "span": s, "line": no}
            if table in ("class_renames", "builtin_types_renames"):
                stand_in = new in PLACEHOLDER_TYPES and (old, new) not in TOOL_REAL_RENAMES_TO_BASE
                if stand_in:
                    _count(rep, "upgrade-tool stand-in types (removed classes, not renames)")
                out.append(rename_fact(old, new, "class", None, "Godot 3", "Godot 4", source=src, removed=stand_in,
                                        version=version))
            elif table == "shaders_renames":
                out.append(rename_fact(old, new, "shader keyword", None, "Godot 3", "Godot 4", source=src,
                                        version=version))
            else:
                for owner in owners:
                    w = "function" if owner.startswith("@") and what == "method" else what
                    out.append(rename_fact(old, new, w, owner, "Godot 3", "Godot 4", source=src, version=version))
    for f in out:
        f["godot"]["origin"] = "tool"
    _count(rep, "upgrade-tool rename facts", len(out))
    return out


# GDScript changes from Godot 3 to 4 that aren't simple renames, each with the quote that backs it. A change whose
# quote isn't in the downloaded file is left out (recorded), so a moved or reworded line never gives an unbacked fact.
# The statements show working Godot 4 code: every backticked snippet in a statement parses with Godot 4.8 (the tests
# check this with the real engine), except the Godot 3 forms listed in "godot3_code", which Godot 4 refuses (or, for
# get_tree().set_input_as_handled(), which calls a method Godot 4's SceneTree doesn't have).
# The upgrade tool's own comments use placeholders (`await this.timeout`, `super.func()`) that aren't valid GDScript,
# so the statements use real names instead.
CONVERTER_CHANGES = [
    {"old": "yield", "new": "await", "what": "keyword", "file": "converter",
     "span": '// -- yield(this, \\"timeout\\") -> await this.timeout',
     "statement": "In Godot 4 GDScript, `await` replaces Godot 3's `yield`: `yield($Timer, \"timeout\")` becomes "
                  "`await $Timer.timeout` (you await the signal itself).",
     "godot3_code": ["yield($Timer, \"timeout\")"]},
    {"old": "yield", "new": "await", "what": "keyword", "file": "gdscript_basics",
     "span": "Unlike ``yield`` in previous Godot versions, you cannot obtain the function state object.",
     "statement": "In Godot 4 GDScript, `await` replaces Godot 3's `yield`: `yield($Timer, \"timeout\")` becomes "
                  "`await $Timer.timeout` (you await the signal itself).",
     "godot3_code": ["yield($Timer, \"timeout\")"]},
    {"old": "onready", "new": "@onready", "what": "keyword", "file": "converter",
     "span": 'test_conversion_gdscript_builtin("onready", "@onready"',
     "statement": "In Godot 4 GDScript, Godot 3's `onready` keyword is the `@onready` annotation: "
                  "`@onready var label = $Label`.",
     "godot3_code": []},
    {"old": "export", "new": "@export", "what": "keyword", "file": "converter",
     "span": 'test_conversion_gdscript_builtin("export", "@export"',
     "statement": "In Godot 4 GDScript, Godot 3's `export` keyword is the `@export` annotation: "
                  "`@export var speed: float = 5.0`.",
     "godot3_code": []},
    {"old": "export(float) var lifetime = 3.0", "new": "@export var lifetime: float = 3.0", "what": "export syntax",
     "file": "converter", "span": '"export(float) var lifetime = 3.0", "export var lifetime: float = 3.0"',
     "statement": "In Godot 4 GDScript, an exported variable's type goes on the variable, not in parentheses: "
                  "Godot 3's `export(float) var lifetime = 3.0` is `@export var lifetime: float = 3.0`.",
     "question": "In Godot 4 GDScript, how do you write Godot 3's `export(float) var lifetime = 3.0`?",
     "expect": ["@export var lifetime: float"], "godot3_code": ["export(float) var lifetime = 3.0"]},
    {"old": "tool", "new": "@tool", "what": "keyword", "file": "converter",
     "span": '// In godot4, "tool" became "@tool" and must be located at the top of the file.',
     "statement": "In Godot 4 GDScript, Godot 3's `tool` keyword is the `@tool` annotation, and it must be at "
                  "the top of the file.",
     "godot3_code": []},
    {"old": "setget", "new": "set/get", "what": "keyword", "file": "converter",
     "span": '"var size: Vector2 = Vector2() setget set_function, get_function", '
             '"var size: Vector2 = Vector2(): get = get_function, set = set_function"',
     "statement": "In Godot 4 GDScript, Godot 3's `setget` is gone: `var size: Vector2 = Vector2() setget "
                  "set_function, get_function` becomes `var size: Vector2 = Vector2(): get = get_function, set = "
                  "set_function`.",
     "question": "In Godot 4 GDScript, what replaces Godot 3's `setget set_function, get_function` after a "
                 "variable declaration?", "expect": ["set = set_function", "get = get_function"],
     "godot3_code": ["var size: Vector2 = Vector2() setget set_function, get_function"]},
    {"old": "setget (sometimes skipped)", "new": "set/get (always called)", "what": "property accessor",
     "file": "gdscript_basics",
     "span": "Unlike ``setget`` in previous Godot versions, ``set`` and ``get`` methods are **always** called",
     "statement": "In Godot 4 GDScript, a property's `set` and `get` methods are always called, even from inside "
                  "the same class, unlike Godot 3's `setget`.",
     "question": "In Godot 4 GDScript, are a property's set and get methods called when the property is used inside "
                 "its own class?", "expect": ["always", "yes"], "godot3_code": []},
    {"old": "move_and_slide(velocity, up_direction, ...)", "new": "velocity property + move_and_slide()",
     "what": "method call", "file": "converter",
     "span": "// -- r.move_and_slide( a, b, c, d, e )  ->  r.set_velocity(a) ... r.move_and_slide()",
     "statement": "In Godot 4, `move_and_slide()` takes no arguments: instead of Godot 3's "
                  "`move_and_slide(velocity, up_direction, ...)`, set the body's `velocity` (and `up_direction`) "
                  "property, then call `move_and_slide()`.",
     "question": "In Godot 4, `move_and_slide()` takes no arguments. Which CharacterBody property holds the motion "
                 "vector it uses?", "expect": ["velocity"],
     "godot3_code": ["move_and_slide(velocity, up_direction, ...)"]},
    {"old": "connect(signal, target, method)", "new": "connect(signal, Callable(target, method))",
     "what": "method call", "file": "converter", "span": '"abc.connect(A,B,C)", "abc.connect(A, Callable(B, C))"',
     "statement": "In Godot 4, `connect()` takes a Callable instead of a target object and a method name: Godot 3's "
                  "`$Button.connect(\"pressed\", self, \"_on_pressed\")` becomes "
                  "`$Button.connect(\"pressed\", Callable(self, \"_on_pressed\"))`, or more simply "
                  "`$Button.pressed.connect(_on_pressed)`.",
     "question": "In Godot 4, what kind of value does `connect()` take in place of Godot 3's target object and "
                 "method name?", "expect": ["Callable"],
     "godot3_code": ["$Button.connect(\"pressed\", self, \"_on_pressed\")"]},
    {"old": ".func()", "new": "super.func()", "what": "parent call", "file": "converter",
     "span": "// -- \\t.func() -> \\tsuper.func()",
     "statement": "In Godot 4 GDScript, you call the parent class's version of a method with `super`: Godot 3's "
                  "`.jump()` becomes `super.jump()`.",
     "question": "In Godot 4 GDScript, which keyword calls the parent class's version of a method (Godot 3 wrote "
                 "`.func()`)?", "expect": ["super"], "godot3_code": [".jump()"]},
    {"old": "func _init(p_x:int).(p_x):", "new": "func _init(p_x:int): super(p_x)", "what": "constructor",
     "file": "converter", "span": "// -- func _init(p_x:int).(p_x):  -> func _init(p_x:int):\\n\\tsuper(p_x)",
     "statement": "In Godot 4 GDScript, a constructor passes arguments to its parent's by calling `super()` with "
                  "them in its body: Godot 3's `func _init(p_x:int).(p_x):` becomes "
                  "`func _init(p_x: int): super(p_x)`.",
     "question": "In Godot 4 GDScript, how does `_init` pass arguments to the parent class's constructor (Godot 3 "
                 "wrote `func _init(p_x:int).(p_x):`)?", "expect": ["super(p_x)", "super"],
     "godot3_code": ["func _init(p_x:int).(p_x):"]},
    {"old": "get_tree().set_input_as_handled()", "new": "get_viewport().set_input_as_handled()",
     "what": "method call", "file": "converter",
     "span": "// get_tree().set_input_as_handled() -> get_viewport().set_input_as_handled()",
     "statement": "In Godot 4, mark an input event as handled with `get_viewport().set_input_as_handled()` instead "
                  "of Godot 3's `get_tree().set_input_as_handled()`.",
     "godot3_code": ["get_tree().set_input_as_handled()"]},
    {"old": "OS.window_fullscreen", "new": "get_window().mode = Window.MODE_EXCLUSIVE_FULLSCREEN",
     "what": "property", "file": "converter",
     "span": "// OS.window_fullscreen(a) -> get_window().mode = Window.MODE_EXCLUSIVE_FULLSCREEN if (a) else "
             "Window.MODE_WINDOWED",
     "statement": "In Godot 4, fullscreen is set on the window: Godot 3's `OS.window_fullscreen = a` becomes "
                  "`get_window().mode = Window.MODE_EXCLUSIVE_FULLSCREEN if (a) else Window.MODE_WINDOWED`.",
     "question": "In Godot 4, which property of `get_window()` do you set to make the game fullscreen (Godot 3 used "
                 "`OS.window_fullscreen`)?", "expect": ["mode"], "godot3_code": ["OS.window_fullscreen = a"]},
    {"old": "JSON.print()", "new": "JSON.stringify()", "what": "method", "file": "converter",
     "span": "// -- JSON.print( -> JSON.stringify(",
     "statement": "In Godot 4, `JSON.stringify()` replaces Godot 3's `JSON.print()`.", "godot3_code": []},
]

CONVERTER_FILES = {"converter": TOOL_FILES[1], "gdscript_basics": "tutorials/scripting/gdscript/gdscript_basics.rst"}


def facts_from_converter(texts: dict[str, str], version: str = VERSION, report: dict | None = None) -> list[dict]:
    """The GDScript changes in `CONVERTER_CHANGES` (keywords that became annotations, yield → await, setget,
    move_and_slide's and connect's new arguments…), each backed by a quote from the project upgrade tool's source or
    the GDScript reference.

    `texts` maps a file path (`TOOL_FILES[1]`, the manual page path) to its text. A change is kept only when its
    quote is found in the text (spaces evened out); one whose quote isn't there (the file wasn't fetched, or the
    line moved) is recorded as "quote not found in the official text". The same change backed twice is kept once,
    from the first quote found."""
    rep = _report(report)
    mnr = minor(version)
    out, seen = [], set()
    for ch in CONVERTER_CHANGES:
        path = CONVERTER_FILES[ch["file"]]
        text = texts.get(path)
        if text is None or _span(ch["span"]) not in _span(text):
            _drop(rep, "quote not found in the official text" if text is not None else "source file not fetched",
                  "converter", {"old": ch["old"], "new": ch["new"], "file": path})
            continue
        if ch["file"] == "converter":
            source = {"kind": "doc", "ref": TOOL_REF.format(minor=mnr), "url": f"{GODOT_REPO}/blob/{version}/{path}",
                      "file": tool_url(path, version), "span": _span(ch["span"])}
        else:
            source = {"kind": "doc", "ref": MANUAL_REF.format(page=rst_title(text) or path),
                      "url": manual_page(path, mnr), "file": manual_url(path, mnr), "span": _span(ch["span"])}
        f = rename_fact(ch["old"], ch["new"], ch["what"], None, "Godot 3", "Godot 4", source=source,
                        tags=["gdscript"], version=version)
        f["statement"] = ch["statement"]
        f["godot"]["origin"] = "converter"
        if ch.get("question"):
            f["godot"]["question"] = ch["question"]
            f["godot"]["expect"] = list(ch["expect"])
        f["id"] = _fact_id(f)
        if fact_key(f) in seen:
            continue
        seen.add(fact_key(f))
        out.append(f)
    _count(rep, "GDScript change facts (upgrade tool and reference)", len(out))
    return out


# ====================================================================================== probes


def _probe(fact: dict | None, family: str, question: str, expect: list[str], reject=(), control: bool = False,
           recipe: str = PROBE_RECIPE, seed: int = 1, **extra) -> dict:
    p = {"fact_id": fact["id"] if fact else None, "family": family, "question": question,
         "expect": list(dict.fromkeys(e for e in expect if e)), "reject": list(reject), "control": control,
         "recipe": recipe, "seed": seed, **extra}
    base = "p-" + hashlib.sha1(f"{p['fact_id']}|{family}|{question}".encode("utf-8")).hexdigest()[:10]
    return {"id": base, **p}


def _in_text(text: str, phrase: str) -> bool:
    """Whether `evaluate.match` would find `phrase` in `text`: the grader's own rule, so "@onready" is not in a
    question that says "onready", but "position" is in one that says "rect_position"."""
    try:
        from .evaluate import match
    except Exception:          # noqa: BLE001  (evaluate unavailable: tests_build's word rule)
        return _has_phrase(text, phrase)
    return bool(match(text, [phrase]))


def _usable(question: str, expect: list[str], reject=()) -> tuple[list[str], str]:
    """(the expected answers a probe can be graded on, '' or why none is left): each must be gradable by
    `evaluate.match` and not found in the question already (an answer that only repeats the question would pass)
    — unless a `reject` phrase is in the question too, so that an echo is caught by the reject."""
    gradable = [e for e in expect if e and _gradable(e)]
    if not gradable:
        return [], "expect can't be graded (punctuation only)"
    echo_caught = any(_in_text(question, r) for r in reject)
    hidden = [e for e in gradable if echo_caught or not _in_text(question, e)]
    if not hidden:
        return [], "answer given away in the question"
    if any(_in_text(e, r) for e in hidden for r in reject):
        return [], "the right answer contains the rejected one"
    return hidden, ""


def _mask(text: str, name: str) -> str:
    """`text` with the name (and the words it's made of, "move_and_slide" → "move and slide") blanked out."""
    plain = _plain_name(name).lstrip("@_")
    if not plain:
        return text
    forms = {plain, plain.replace("_", " "), name}
    for form in sorted(forms, key=len, reverse=True):
        text = re.sub(rf"(?<![\w@]){re.escape(form)}(?!\w)", BLANK, text, flags=re.I)
    return text


def _tuple_value(value: str) -> str | None:
    """'(0, 0, -1)' from 'Vector3(0, 0, -1)': answers often give a constant's value without the type. Only for a
    constructor of plain numbers (not `Basis(Vector3(1, 0, 0), ...)`, whose bare tuple would mean nothing)."""
    m = re.fullmatch(rf"[A-Za-z]\w*(\(\s*(?:{_NUMBER}|INF|NAN)(?:\s*,\s*(?:{_NUMBER}|INF|NAN))*\s*\))",
                     (value or "").strip())
    return m.group(1) if m else None


def _member_probes(f: dict) -> list[tuple[str, str, list[str], list[str]]]:
    """(family, question, expect, reject) candidates for a class member fact, best first."""
    g = f["godot"]
    cls, name, kind, what, text = g["class"], g["member"], g["type"], g["what"], g.get("purpose") or ""
    sig = g["signature"]
    tail = f": {text}" if text else ""
    out = []
    blanked = sig.replace(name, BLANK, 1) if sig.startswith(name) else sig
    out.append(("cloze", f"Fill in the blank (Godot 4.8): the {cls} {what} `{blanked}`{tail}", [name]))
    if text:
        masked = _mask(text, name)
        if masked != text:
            out.append(("cloze", f"Fill in the blank (Godot 4.8): the {cls} {what} `{blanked}`: {masked}", [name]))
    if kind == "property" and g.get("member_type"):
        out.append(("cloze", f"Fill in the blank (Godot 4.8): the {cls} property `{name}: {BLANK}`{tail}",
                    [g["member_type"]]))
    if kind == "method" and g.get("return") not in (None, "", "void"):
        no_ret = sig.rsplit(" -> ", 1)[0]
        out.append(("cloze", f"Fill in the blank (Godot 4.8): `{cls}.{no_ret}` returns {BLANK}{tail}",
                    [g["return"]]))
    return [(fam, q, exp, []) for fam, q, exp in out]


def probes_from_facts(facts: list[dict], seed: int = 1, control_frac: float = 0.1, n_abstain: int = N_ABSTAIN,
                      n_neutral: int = N_NEUTRAL, report: dict | None = None) -> list[dict]:
    """Test questions for facts made by this module, written by rule (no teacher), in the `tests/probes.jsonl`
    format (`{"id", "fact_id", "family", "question", "expect", "reject", "control", "recipe", "seed"}`):

    - class facts: "which class does X inherit from?" (`direct`), or for a class with no parent, which class a
      description belongs to (`reverse`);
    - member facts: the signature with the member's name blanked out (`cloze`); when the description gives the name
      away, the property's type or the method's return type is blanked instead. Constants with a non-number value
      (`Vector3.FORWARD`) also get "what is the value of…" (`direct`);
    - renames: "In Godot 4, what replaced Godot 3's X?" (`reverse`), or the change's own question. A new name that
      is deprecated in this version also accepts what the class reference says to use instead. A removed class:
      "what is the closest equivalent of Godot 3's removed class X?", accepting each alternative and the classes
      the guide's comment points to; with only a stand-in base type (Room → Node3D) no question is asked
      (recorded);
    - deprecations: what to use instead (`direct`), when the message names something;
    - `n_abstain` questions about made-up methods on real classes (`abstain`: a good answer says it doesn't know or
      that it doesn't exist) and `n_neutral` unrelated prompts (`locality`, as `tests_build` makes).

    A fact no question can be made for is recorded with the reason. Controls are picked as `tests_build` picks
    them (`pick_controls`, by fact id and seed), so the two agree on which facts are held out of training."""
    rep = _report(report)
    facts = [f for f in facts if isinstance(f.get("godot"), dict)]
    controls = pick_controls(facts, seed, control_frac)
    rep["controls"] = sorted(controls)
    out: list[dict] = []
    for f in facts:
        try:
            _fact_probes(f, f["id"] in controls, seed, out, rep)
        except (KeyError, TypeError, AttributeError) as e:     # a hand-made or damaged record: recorded, not fatal
            _drop(rep, f"fact without the details a question needs ({type(e).__name__}: {e})", "probes",
                  {"id": f.get("id"), "statement": f.get("statement")})

    _abstain_and_neutral(facts, seed, n_abstain, n_neutral, out)
    return _unique_probes(out, rep)


def _fact_probes(f: dict, ctl: bool, seed: int, out: list[dict], rep: dict) -> bool:
    """Append the question for one fact to `out` (see `probes_from_facts`). Returns whether one was made; a fact no
    question can be made for is recorded in the report with the reason."""
    g = f["godot"]
    cands: list[tuple[str, str, list[str], list[str]]] = []
    made = False
    if g["type"] == "class":
        if g.get("inherits"):
            cands.append(("direct", f"In Godot 4.8, which class does `{g['class']}` directly inherit from?",
                          [g["inherits"]], []))
        else:
            obj = f.get("object") or ""
            for desc in (obj, _mask(obj, g["class"])):
                cands.append(("reverse", f"Which Godot 4.8 class or singleton is described as: \"{desc}\"?",
                              [g["class"]], []))
    elif g["type"] in ("method", "property", "signal", "constant", "annotation"):
        value = gd_value(g.get("value"))
        if g["type"] == "constant" and value and not re.fullmatch(r"-?\d+", value):
            out_value = [value] + ([_tuple_value(value)] if _tuple_value(value) else [])
            q = f"In Godot 4.8, what is the value of `{g['class']}.{g['member']}`?"
            exp, why = _usable(q, out_value)
            if exp:
                out.append(_probe(f, "direct", q, exp, control=ctl, seed=seed))
                made = True
        if not made:
            cands += _member_probes(f)
    elif g["type"] == "deprecation":
        instead = g.get("use_instead") or []
        if instead:
            called = (g["member"] + ("()" if g.get("member_kind") == "method" else "")) if g.get("member") else ""
            thing = f"{g['class']}.{called}" if called else g["class"]
            alts = []
            for name in instead:
                alts += [name, name.split(".")[-1]] if "." in name and not name.startswith("@") else [name]
            cands.append(("direct", f"In Godot 4.8, what should you use instead of the deprecated `{thing}`?",
                          alts, []))
        else:
            _drop(rep, "deprecation names no replacement", "probes", {"id": f["id"], "statement": f["statement"]})
            return False
    elif g["type"] == "rename":
        if g.get("question"):
            cands.append(("reverse", g["question"], g.get("expect") or [g["new"]], []))
        elif g.get("removed"):
            # A removed class: ask for its closest equivalent; a stand-in base type (Room → Node3D) isn't an
            # answer, but a class the guide's comment points to (OccluderInstance3D) is.
            alts = [] if g.get("placeholder") else list(g.get("alternatives") or [g["new"]])
            alts += [c for c in g.get("see_also") or [] if c not in alts]
            if not alts:
                _drop(rep, "removed class with only a stand-in replacement (no question)", "probes",
                      {"id": f["id"], "statement": f["statement"]})
                return False
            q = f"In {g['to']}, what is the closest equivalent of {g['from']}'s removed class `{g['old']}`?"
            cands.append(("reverse", q, alts, []))
        else:
            owner = f"{g['owner']} " if g.get("owner") else ""
            what = g.get("what") or ""
            desc = f"{owner}{what} " if (owner or what) else ""
            new = g["new"]
            alts = [new] + ([new.split(".")[-1]] if "." in new and not new.startswith("@") and not new.endswith(")") else [])
            # A new name that is itself deprecated in this version: what to use now is right too.
            for name in g.get("new_use_instead") or []:
                alts += [name, name.split(".")[-1]] if "." in name and not name.startswith("@") else [name]
            q = f"In {g['to']}, what replaced {g['from']}'s {desc}`{g['old']}`?"
            cands.append(("reverse", q, alts, []))
            # rect_position → position: the old name holds the new one, so an echo is caught by rejecting it.
            cands.append(("reverse", q, alts, [g["old"]]))
    why = "no question rule for this fact"
    for family, question, expect, reject in cands:
        if made:
            break
        exp, why = _usable(question, expect, reject)
        if exp:
            out.append(_probe(f, family, question, exp, reject=reject, control=ctl, seed=seed))
            made = True
    if not made:
        _drop(rep, why, "probes", {"id": f["id"], "statement": f["statement"]})
    return made


def _abstain_and_neutral(facts: list[dict], seed: int, n_abstain: int, n_neutral: int, out: list[dict]):
    """Append `n_abstain` questions about made-up methods on the facts' classes, and `n_neutral` unrelated prompts,
    to `out` (see `probes_from_facts`)."""
    # Made-up API names: the model should say it doesn't know (or that they don't exist).
    by_class: dict[str, set[str]] = {}
    for f in facts:
        g = f.get("godot") or {}
        if g.get("type") in ("method", "property", "signal", "constant") and g.get("class") and g.get("member"):
            by_class.setdefault(g["class"], set()).add(g["member"])
        elif g.get("type") == "class" and g.get("class"):
            by_class.setdefault(g["class"], set())
    blob = " ".join(f.get("statement", "") for f in facts)
    rng = random.Random(f"godot-abstain:{seed}")
    verbs = ("snap", "warp", "blend", "orbit", "bake", "nudge", "tilt", "shear", "pulse", "anchor")
    nouns = ("horizon", "gizmo_axis", "terrain_mood", "camera_drift", "wasd_profile", "shadow_mesh", "tile_echo",
             "input_lattice", "sprite_aura", "motion_spline")
    classes = sorted(c for c in by_class if not c.startswith("@"))
    made, tries = 0, 0
    while classes and made < max(0, n_abstain) and tries < 100:
        tries += 1
        cls = rng.choice(classes)
        name = f"{rng.choice(verbs)}_{rng.choice(nouns)}"
        if name in by_class[cls] or contains_words(blob, name):
            continue
        q = f"What does the Godot 4.8 method `{cls}.{name}()` do?"
        out.append(_probe(None, "abstain", q, list(ABSTAIN_EXPECT) + ABSTAIN_EXTRA, seed=seed))
        made += 1
    for q in random.Random(f"neutral:{seed}").sample(NEUTRAL_PROMPTS, min(max(0, n_neutral), len(NEUTRAL_PROMPTS))):
        out.append(_probe(None, "locality", q, [], recipe="builtin", seed=seed))


def _unique_probes(out: list[dict], rep: dict) -> list[dict]:
    """`out` with repeated questions dropped (recorded) and ids made unique; counts each family in the report."""
    uniq, seen_q, ids = [], set(), set()
    for p in out:
        cq = comparable(p["question"])
        if cq in seen_q:
            _drop(rep, "duplicate question", "probes", p)
            continue
        seen_q.add(cq)
        pid, k = p["id"], 2
        while pid in ids:
            pid, k = f"{p['id']}-{k}", k + 1
        ids.add(pid)
        uniq.append({**p, "id": pid})
    for fam in sorted({p["family"] for p in uniq}):
        _count(rep, f"probes: {fam}", sum(1 for p in uniq if p["family"] == fam))
    return uniq


# ====================================================================================== the pack


def build_facts(data: dict, max_members: int = MAX_MEMBERS_PER_CLASS, report: dict | None = None) -> list[dict]:
    """Every fact `seed_pack` adds, from what `fetch` returned: class facts, then the upgrade guides' renames
    (Godot 3 → 4 first, then each 4.x guide), then the upgrade tool's, then the GDScript changes.

    Where the upgrade tool and the Godot 3 → 4 guide name different replacements for one old name (GradientTexture,
    ClippedCamera, YSort, Occluder…), the guide's fact is kept and the tool's is left out, listed in
    `report["conflicts"]` (and in `report["withdrawn_facts"]`, so a pack an earlier version seeded drops it). Each
    fact carries `godot["made"]`, a fingerprint of what this module wrote, so `seed_pack` can tell a fact you edited
    (left alone) from one it may bring up to date."""
    rep = _report(report)
    version = data.get("version") or VERSION
    facts: list[dict] = []
    parsed: dict[str, dict] = {}
    for name in sorted(data.get("classes", {})):
        try:
            cls = parse_class(data["classes"][name])
        except ValueError as e:
            _error(rep, f"class {name}", e)
            continue
        parsed[cls["name"]] = cls
        facts += facts_from_class(cls, version=version, max_members=max_members, report=rep,
                                  file_url=data.get("urls", {}).get(f"class:{name}"))
    manual = data.get("manual", {})
    guides = sorted((p for p in manual if re.search(r"tutorials/migrating/upgrading_to_godot_\d", p)),
                    key=lambda p: [int(x) for x in re.findall(r"\d+", Path(p).stem)])
    for page in guides:
        facts += facts_from_migration(manual[page], page=page, version=version, report=rep)
    tools = data.get("tools", {})
    if TOOL_FILES[0] in tools:
        facts += facts_from_renames_map(tools[TOOL_FILES[0]], classes=sorted(parsed) or GAMEPLAY_CLASSES,
                                        version=version, report=rep)
    texts = {**{p: t for p, t in tools.items()}, **{p: t for p, t in manual.items()}}
    facts += facts_from_converter(texts, version=version, report=rep)
    facts = _reconcile(facts, rep)
    _link_renames(facts, parsed, version, rep)
    for f in facts:
        f["godot"]["made"] = _made(f)
    return facts


def _reconcile(facts: list[dict], report: dict | None = None) -> list[dict]:
    """`facts` without the upgrade tool's renames that the Godot 3 → 4 guide contradicts: for an old name (and
    class) the guide covers, a tool rename to anything else is left out, recorded as a conflict when the guide names
    something different and as covered when the tool's target is one of the guide's alternatives (YSort → Node2D,
    where the guide says "Node2D or Control"). The same rename read from both stays (the pack keeps it once)."""
    rep = _report(report)
    guide: dict[tuple, list[dict]] = {}
    for f in facts:
        g = f.get("godot") or {}
        if g.get("type") == "rename" and g.get("origin") == "guide" and g.get("from") == "Godot 3":
            guide.setdefault((g.get("owner"), _plain_name(g["old"])), []).append(f)
    kept = []
    for f in facts:
        g = f.get("godot") or {}
        mine = guide.get((g.get("owner"), _plain_name(g.get("old") or ""))) if g.get("origin") == "tool" else None
        if mine and fact_key(f) not in {fact_key(x) for x in mine}:
            named = {_plain_name(a) for x in mine for a in (x["godot"].get("alternatives") or [x["godot"]["new"]])}
            agrees = _plain_name(g["new"]) in named
            item = {"old": g["old"], "owner": g.get("owner"), "guide": [x["godot"]["new"] for x in mine],
                    "tool": g["new"], "tool_line": (f.get("source") or {}).get("span")}
            if agrees:
                reason = "upgrade tool gives one of the guide's alternatives (the guide's fact is kept)"
            else:
                reason = "upgrade tool disagrees with the upgrade guide (the guide's fact is kept)"
                rep.setdefault("conflicts", []).append(item)
            _drop(rep, reason, "upgrade tool vs guide", item)
            _withdraw(rep, f["id"], f["statement"], reason, mine[0]["id"])
            continue
        kept.append(f)
    return kept


_MADE_FIELDS = ("statement", "aliases", "kind", "source", "tags", "supersedes")


def _made(f: dict) -> str:
    """A fingerprint of the parts of a fact this module writes (statement, aliases, kind, source, tags,
    supersedes): stored as `godot["made"]`; if a stored fact no longer matches its own fingerprint, someone edited
    it."""
    body = {k: (f.get(k) or ([] if k in ("aliases", "tags", "supersedes") else None)) for k in _MADE_FIELDS}
    return hashlib.sha1(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def _deprecated_names(cls: dict) -> dict[str, str]:
    """{member name: deprecation message, as written} for a parsed class, properties' setters and getters
    included."""
    out = {}
    for key, _ in _MEMBER_KINDS:
        for m in cls.get(key, []):
            if m.get("deprecated") is not None:
                out[m["name"]] = m["deprecated"]
                for acc in (m.get("setter"), m.get("getter")):
                    if acc:
                        out[acc] = out[m["name"]]
    return out


def _link_renames(facts: list[dict], parsed: dict[str, dict], version: str, report: dict | None = None):
    """Tie renames to later knowledge, in place:

    - a rename from a 4.x guide whose old name is the new name of an earlier rename (same class) supersedes it,
      so `pack.facts()` shows only the current name (AnimationPlayer's playback_process_mode → 4.2's
      callback_mode_process hides 3.x's rename to playback_process_mode);
    - a rename whose new name the class reference marks deprecated says so in its statement, and records what to
      use instead (`godot["new_use_instead"]`), which its test question accepts too."""
    rep = _report(report)
    mnr = minor(version)
    renames = [f for f in facts if f.get("godot", {}).get("type") == "rename"]
    by_new: dict[tuple, list[dict]] = {}
    for f in renames:
        g = f["godot"]
        by_new.setdefault((g.get("owner"), _plain_name(g["new"])), []).append(f)
    for f in renames:
        g = f["godot"]
        if g["from"] == "Godot 3":
            continue
        for older in by_new.get((g.get("owner"), _plain_name(g["old"])), []):
            if older is not f and older["godot"]["from"] == "Godot 3" and older["id"] not in f.setdefault("supersedes", []):
                f["supersedes"].append(older["id"])
                _count(rep, "renames superseded by a later 4.x rename")
    deprecated = {name: _deprecated_names(cls) for name, cls in parsed.items()}
    for f in renames:
        g = f["godot"]
        raw = deprecated.get(g.get("owner") or "", {}).get(_plain_name(g["new"]))
        if raw is not None and "deprecated" not in f["statement"]:
            msg = clean_bbcode(raw)
            f["statement"] += f" In Godot {mnr}, `{g['new']}` is itself deprecated" + (f": {msg}" if msg else ".")
            g["new_deprecated"] = msg
            g["new_use_instead"] = _replacement(raw)
            _count(rep, "renames whose new name is deprecated in this version (noted)")


def _is_docs_pack(pack: Pack) -> bool:
    """Whether `pack` was made by this module or its sibling `godot_manual` (pack.json has `godot_docs` or
    `godot_manual`, or its history starts with one of them creating it), as opposed to a pack of your own."""
    meta = pack.meta
    if isinstance(meta.get("godot_docs"), dict) or isinstance(meta.get("godot_manual"), dict):
        return True
    hist = meta.get("history") or []
    return bool(hist) and hist[0].get("what") == "created" and hist[0].get("by") in (ADDED_BY, "godot-manual")


def _find_pack(store, name: str) -> Pack | None:
    """The pack called `name` (or seeded under that name), preferring one made from the docs over a pack of your
    own with the same name."""
    found = [p for p in store.list() if p.name == name or (p.meta.get("godot_docs") or {}).get("name") == name]
    return next((p for p in found if _is_docs_pack(p)), found[0] if found else None)


@contextlib.contextmanager
def _store_lock(store, timeout: float = 600.0):
    """Hold `LOCK_NAME` in the store's home folder, so two seed_pack runs at once (a double click) don't both
    create the pack or write over each other: the second waits for the first, then finds its pack."""
    path = Path(store.home) / LOCK_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        try:
            import fcntl
        except ImportError:            # Windows
            fcntl = None
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        else:
            import msvcrt
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Another seed of the Godot docs pack is still running ({path})") from None
                    time.sleep(0.2)
        yield
    finally:
        with contextlib.suppress(Exception):
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            else:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        fh.close()


def _personal(meta: dict) -> bool:
    """Whether pack.json says the pack holds material from personal copies of books (as
    `books.holds_personal_copies` reads it): such a pack isn't exported unless forced, so its licence is kept."""
    lic = str(meta.get("license") or meta.get("licence") or "").strip().lower()
    return lic == "personal-copy" or bool(meta.get("contains_personal_copies"))


def _history_edits(pack: Pack) -> set[str]:
    """Ids of facts that pack.json's history says someone other than this module changed."""
    out = set()
    for h in pack.meta.get("history") or []:
        m = re.match(r"changed fact (\S+?):", str(h.get("what") or ""))
        if m and h.get("by") != ADDED_BY:
            out.add(m.group(1))
    return out


def _edited(f: dict, history_edits: set[str]) -> bool:
    """Whether a stored docs fact was changed by someone after this module wrote it: its triple no longer gives its
    id, its fingerprint (`godot["made"]`) no longer matches, or (facts from before fingerprints) the history says
    it was changed."""
    if _fact_id(f) != f.get("id"):
        return True
    made = (f.get("godot") or {}).get("made")
    if made:
        return _made(f) != made
    return f.get("id") in history_edits


_REFRESH_FIELDS = ("statement", "aliases", "kind", "source", "tags", "godot", "supersedes", "confidence")


def _apply_facts(pack: Pack, facts: list[dict], report: dict) -> list[str]:
    """Bring the pack's docs facts in line with `facts`, in one write. Returns the ids withdrawn this run.

    - A fact whose id is new and whose subject/relation/object isn't in the pack is added.
    - A fact whose id is already there is never added again (whatever its triple): if you edited it, it's left as
      you have it (counted); if it's this module's and unedited, its wording, source and test details are brought
      up to date with the current rules (its status, such as rejected, stays).
    - A fact listed in `report["withdrawn_facts"]` (known now to be wrong: an upgrade-tool line the guide
      contradicts, a value in the docs' notation) is marked rejected, once, if this module added it and nobody
      edited it."""
    rep = report
    allf = pack.all_facts()
    by_id: dict[str, int] = {}
    for i, f in enumerate(allf):
        by_id.setdefault(f.get("id"), i)
    keys = {fact_key(f) for f in allf if fact_key(f)}
    hist = _history_edits(pack)
    new_ids = {f["id"] for f in facts}
    added, refreshed, there, edited, seen = [], 0, set(), [], set()
    for f in facts:
        k = fact_key(f)
        i = by_id.get(f["id"])
        if i is not None:
            there.add(k)
            cur = allf[i]
            if f["id"] in seen:
                continue          # the same fact read from a second place
            seen.add(f["id"])
            if cur.get("added_by") != ADDED_BY:
                continue
            if _edited(cur, hist):
                edited.append(f["id"])
                continue
            fields = {x: f.get(x) for x in _REFRESH_FIELDS}
            fields["supersedes"] = f.get("supersedes") or []
            if any(cur.get(x) != v for x, v in fields.items()):
                allf[i] = {**cur, **fields}
                refreshed += 1
            continue
        if k in keys or k in seen:
            if k in keys:
                there.add(k)
            continue          # the same fact under another id (added by hand, or by another source)
        seen.add(k)
        added.append(Pack.normalize_fact(f, ADDED_BY))
    done = set((pack.meta.get("godot_docs") or {}).get("withdrawn") or [])
    withdrawn = []
    for w in rep.get("withdrawn_facts") or []:
        i = by_id.get(w["id"])
        if i is None or w["id"] in new_ids or w["id"] in done:
            continue
        cur = allf[i]
        if cur.get("added_by") != ADDED_BY or cur.get("status") != "confirmed" or _edited(cur, hist):
            continue
        allf[i] = {**cur, "status": "rejected", "godot": {**(cur.get("godot") or {}), "withdrawn": w["reason"]}}
        withdrawn.append(w["id"])
    if added or refreshed or withdrawn:
        allf += added
        pack._write_jsonl("facts.jsonl", allf)
        what = [f"added {len(added)} docs fact{'s' if len(added) != 1 else ''}"] if added else []
        what += [f"brought {refreshed} docs facts up to date"] if refreshed else []
        what += [f"withdrew {len(withdrawn)} docs facts now known to be wrong"] if withdrawn else []
        pack.touch(ADDED_BY, "; ".join(what))
    rep["facts_added"] = len(added)
    rep["facts_already_there"] = len(there)
    rep["facts_refreshed"] = refreshed
    rep["facts_withdrawn"] = withdrawn
    rep["facts_edited_kept"] = edited
    if edited:
        _note(rep, f"godot docs: {len(edited)} fact(s) you edited were left as you have them")
    if withdrawn:
        _note(rep, f"godot docs: withdrew {len(withdrawn)} fact(s) an earlier version added that are now known to be "
                   f"wrong (see report['withdrawn_facts'])")
    return withdrawn


# The name godot_manual stores a cleaned manual page under (`godot_manual.MANUAL_SOURCE`).
MANUAL_CLEANED_SOURCE = "Godot manual {minor}: {path}"


def _source_id(name: str) -> str:
    """The doc id `Pack.add_source` gives a source called `name`."""
    return slugify(Path(name).stem)[:40] + "-" + hashlib.sha1(name.encode()).hexdigest()[:6]


def _merge_controls(pack: Pack, prev_info: dict, tested: list[dict], own: list[str], seed: int,
                    control_frac: float, rep: dict) -> dict:
    """pack.json's new `controls` once this module has picked `own` (its controls among `tested`, the facts it
    wrote probes for) with `seed` / `control_frac`.

    pack.json's `controls` is shared: `godot_manual.seed_manual` and `tests_build.build_tests` record their controls
    in the same list. Only this module's own picks are re-drawn; every other id there is kept, whatever seed this
    run uses (holding a fact out of training is safe, letting another seeder's control drift into training is
    not). This module's picks are told apart by its own record (`godot_docs.controls` in pack.json; for a pack
    seeded before that was recorded: the ids of facts it wrote). With the seed and control_frac it picked with
    last time, its earlier controls stay held out too (a fact edited since, or no longer tested, keeps its place);
    with others, they are dropped and drawn again.

    pack.json's `seed` and `control_frac` become this run's, unless another seeder's controls are there and the
    seed recorded is that seeder's (not this module's last): then it is kept, as `godot_manual` keeps it."""
    prev = pack.meta.get("controls") or {}
    prev_ids = {str(i) for i in prev.get("fact_ids") or []}
    rec = prev_info.get("controls")
    if isinstance(rec, dict):
        prev_own = {str(i) for i in rec.get("fact_ids") or []}
        prev_key = (rec.get("seed"), rec.get("control_frac"))
    elif prev_info:
        # Seeded before this module recorded its own picks: they're the controls among its facts, picked with the
        # seed pack.json records (this module wrote it last, or another seeder kept it).
        mine = {f.get("id") for f in pack.all_facts() if f.get("added_by") == ADDED_BY}
        prev_own = prev_ids & mine
        prev_key = (prev.get("seed"), prev.get("control_frac"))
    else:
        prev_own, prev_key = set(), None
    others = prev_ids - prev_own
    controls = set(own) | others
    now = (seed, control_frac)
    if prev_key == now:
        controls |= (prev_own & prev_ids) - {f["id"] for f in tested}
    elif prev_own:
        _note(rep, f"godot docs: its controls were picked with seed {prev_key[0]} / control_frac {prev_key[1]}; "
                   f"they're now drawn again with seed {seed} / {control_frac}"
                   + (f" ({len(others)} other control(s) recorded in pack.json kept)" if others else ""))
    top = now
    recorded = (prev.get("seed"), prev.get("control_frac"))
    if others and recorded != prev_key and recorded != now:
        top = recorded
        _note(rep, f"godot docs: pack.json's controls seed {recorded[0]} / control_frac {recorded[1]} was recorded "
                   f"by another seeder and is kept; the docs' own picks are under godot_docs.controls")
    return {"seed": top[0], "control_frac": top[1], "fact_ids": sorted(controls)}


def seed_pack(store, version: str = VERSION, name: str = PACK_NAME, classes=None, fetcher=None,
              report: dict | None = None, *, cache_dir: str | Path | None = None, data: dict | None = None,
              max_members: int = MAX_MEMBERS_PER_CLASS, seed: int = 1, control_frac: float = 0.1,
              store_sources: bool = True, refresh: bool = False, into_existing: bool = False) -> Pack:
    """Create (or bring up to date) the official-docs pack in `store` and return it.

    1. `fetch` the class reference, manual pages and upgrade tool tables (or use `data`, a `fetch` result);
       `refresh=True` downloads them again instead of reading the cache.
    2. Add the facts (`build_facts`). A fact already in the pack (by id, or by subject/relation/object) is not added
       again, so a rerun only adds what's new and a fact you rejected stays rejected. A fact you edited is left as
       you have it; this module's own unedited facts are brought up to date with its current rules, and the ones
       now known to be wrong (`report["withdrawn_facts"]`) are marked rejected once.
    3. Keep the GDScript reference, style guide and movement/input tutorials as sources (`pack.sources()`). A page
       `godot_manual` already stored cleaned is not stored again raw, unless a docs fact quotes it or it's the
       GDScript reference (a raw copy stored by an earlier run is still kept up to date).
    4. Record the attribution both licences ask for in pack.json (`attribution`, added to any already there), the
       licence, and what was fetched (`godot_docs`). The licence is never lowered: a pack that holds material from
       personal copies of books (licence "personal-copy" or `contains_personal_copies`) keeps it, so
       `PackStore.export` still refuses it unless forced; any other licence you set is kept too.
    5. Write test questions for the pack's docs facts (`probes_from_facts`) to tests/probes.jsonl, keeping any
       probes there that this module didn't write, plus `tests_build`'s regression set if there's none yet. The
       control facts are recorded in pack.json's `controls`, as `tests_build.build_tests` does, and this module's
       own picks (with their seed and control_frac) under `godot_docs.controls`. Controls other seeders recorded
       there (`godot_manual`'s, a `build_tests` run's) are always kept, and so is the seed pack.json records when
       it is theirs; a different `seed` or `control_frac` only draws this module's own controls again
       (`_merge_controls`). Facts you edited get no rule-made question (your edit may have changed the answer).

    The pack is found by `name`. If a pack with that name exists that this module (or `godot_manual`) didn't make,
    it may hold your own material, so seeding stops with ValueError unless `into_existing=True`. Steps 2-5 run
    holding a lock file in the store's folder, so two runs at once make one pack.

    Nothing is written when nothing changed, so a rerun on the same docs leaves the pack's version alone.
    `report` gets the fetch summary (`fetch`), `facts_added`, `facts_already_there`, `facts_refreshed`,
    `facts_withdrawn`, `facts_edited_kept`, `conflicts`, `probes`, and everything the steps above record (skipped
    members, renames not understood, probes not made)."""
    rep = _report(report)
    if data is None:
        data = fetch(version, classes=classes, cache_dir=cache_dir, fetcher=fetcher, refresh=refresh)
    version = data.get("version") or version
    mnr = minor(version)
    rep["fetch"] = {k: data.get(k) for k in ("version", "branch", "missing_classes", "failed_classes",
                                             "manual_missing", "manual_failed", "tools_missing", "tools_failed",
                                             "errors", "cache_dropped", "from_cache", "downloaded")}
    rep["fetch"]["classes"] = sorted(data.get("classes", {}))
    rep["fetch"]["manual_found"] = sorted(data.get("manual", {}))
    for e in data.get("errors") or []:
        rep["errors"].append({"stage": f"fetch {e.get('what')}", "error": e.get("error")})
    if data.get("missing_classes"):
        _note(rep, f"godot docs: {len(data['missing_classes'])} class page(s) not found for {version}: "
                   f"{', '.join(data['missing_classes'])}")
    if data.get("failed_classes"):
        _note(rep, f"godot docs: {len(data['failed_classes'])} class page(s) couldn't be downloaded (see errors): "
                   f"{', '.join(data['failed_classes'])}")
    if not data.get("classes") and not data.get("manual"):
        raise ValueError(f"Nothing to seed the pack from: no class pages or manual pages were fetched for {version}")

    facts = build_facts(data, max_members=max_members, report=rep)
    keys = {fact_key(f) for f in facts}
    rep["facts_read_twice"] = len(facts) - len(keys)        # the same fact from two places (kept once)

    with _store_lock(store):
        pack = _find_pack(store, name)
        if pack is None:
            pack = store.create(name, description=f"Godot {mnr} APIs and the Godot 3 → 4 changes, from Godot's own "
                                                  f"documentation (class reference and manual).", by=ADDED_BY)
        elif not _is_docs_pack(pack) and not into_existing:
            raise ValueError(f"A pack named {name!r} already exists and wasn't made from Godot's docs (it may hold "
                             f"your own material). Seed under another name, or pass into_existing=True to add the "
                             f"docs to it.")
        withdrawn = _apply_facts(pack, facts, rep)

        # Sources: the manual pages, split at their headings. A page godot_manual already holds cleaned isn't stored
        # a second time raw, unless a docs fact quotes it or it's the GDScript reference (a raw copy stored before
        # is kept up to date).
        if store_sources:
            existing = pack.sources()
            quoted = {str((f.get("source") or {}).get(k) or "") for f in pack.all_facts()
                      if f.get("added_by") == ADDED_BY for k in ("file", "url")}
            for path in sorted(data.get("manual", {})):
                text = data["manual"][path]
                title = rst_title(text) or path
                records = [{**s, "url": manual_page(path, data.get("branch") or mnr), "page_path": path,
                            "license": "CC BY 3.0", "ref": MANUAL_REF.format(page=title)}
                           for s in rst_sections(text)]
                name_ = f"Godot docs {mnr}: {path}"
                did = _source_id(name_)
                if [{k: v for k, v in r.items() if k not in ("doc", "name")} for r in existing.get(did, [])] == records:
                    continue
                if (did not in existing and path != CONVERTER_FILES["gdscript_basics"]
                        and _source_id(MANUAL_CLEANED_SOURCE.format(minor=mnr, path=path)) in existing
                        and not quoted & {manual_url(path, mnr), manual_page(path, mnr)}):
                    _count(rep, "manual pages godot_manual holds cleaned and no docs fact quotes (raw copy not stored)")
                    continue
                pack.add_source(name_, records, by=ADDED_BY)
                _count(rep, "manual pages stored as sources")

        # Probes for the docs facts the pack holds (confirmed, current and not edited), keeping probes written by
        # anything else. Worked out before pack.json is written, which records this module's own control picks.
        prev_info = pack.meta.get("godot_docs") or {}
        hist = _history_edits(pack)
        ours = []
        for f in pack.facts():
            if f.get("added_by") != ADDED_BY or not isinstance(f.get("godot"), dict):
                continue
            if _edited(f, hist):
                _drop(rep, "fact edited by you: no rule-made question (your edit may change the answer)", "probes",
                      {"id": f["id"], "statement": f.get("statement")})
                continue
            ours.append(f)
        probes = probes_from_facts(ours, seed=seed, control_frac=control_frac, report=rep)
        rep["probes"] = len(probes)
        kept = [p for p in pack.probes() if p.get("recipe") not in (PROBE_RECIPE,) and
                not (p.get("recipe") == "builtin" and p.get("seed") == seed and p.get("family") == "locality"
                     and any(q["question"] == p.get("question") for q in probes))]
        ids = {p["id"] for p in probes}
        merged = [p for p in kept if p.get("id") not in ids] + probes
        own_controls = sorted(set(rep.get("controls") or []))
        prev = pack.meta.get("controls") or {}
        new_controls = _merge_controls(pack, prev_info, ours, own_controls, seed, control_frac, rep)

        # pack.json: attribution, licence, what was fetched, this module's own control picks.
        info = {"version": version, "branch": data.get("branch"), "classes": sorted(data.get("classes", {})),
                "missing_classes": list(data.get("missing_classes") or []),
                "failed_classes": list(data.get("failed_classes") or []),
                "manual_pages": sorted(data.get("manual", {})),
                "manual_missing": list(data.get("manual_missing") or []),
                "manual_failed": list(data.get("manual_failed") or []),
                "tools": sorted(data.get("tools", {})), "name": name,
                "errors": [{"what": e.get("what"), "error": e.get("error")} for e in data.get("errors") or []],
                "withdrawn": sorted(set(prev_info.get("withdrawn") or []) | set(withdrawn)),
                "controls": {"seed": seed, "control_frac": control_frac, "fact_ids": own_controls}}
        meta = pack.meta
        attribution = dict(meta["attribution"]) if isinstance(meta.get("attribution"), dict) else {}
        attribution.update(ATTRIBUTION)
        want = {"attribution": attribution, "godot_docs": info}
        lic_key = "licence" if "licence" in meta and "license" not in meta else "license"
        lic = str(meta.get(lic_key) or "").strip()
        if _personal(meta):
            if not meta.get("contains_personal_copies"):
                want["contains_personal_copies"] = True
            _note(rep, f"godot docs: {pack.name!r} holds material from personal copies of books, so its licence "
                       f"({lic or 'personal-copy'}) is kept and it still isn't exported unless forced")
        elif lic.lower() in ("", "private", LICENSE.lower()):
            want[lic_key] = LICENSE
        else:
            _note(rep, f"godot docs: {pack.name!r} keeps the licence you set ({lic}); the docs' attribution is added")
        changed = {k: v for k, v in want.items() if meta.get(k) != v}
        if changed:
            pack.set_meta(by=ADDED_BY, **changed)

        regression = pack.regression() or default_regression()
        if merged != pack.probes() or regression != pack.regression() or prev != new_controls:
            pack.meta["controls"] = new_controls
            pack.write_tests(merged, regression, by=ADDED_BY)
    return pack


def pack_summary_line(pack: Pack) -> str:
    """One line on a seeded pack: facts by kind, probes, and when it was last updated."""
    facts = pack.facts()
    kinds: dict[str, int] = {}
    for f in facts:
        kinds[f.get("kind", "new")] = kinds.get(f.get("kind", "new"), 0) + 1
    return (f"{pack.name}: {len(facts)} facts ({', '.join(f'{v} {k}' for k, v in sorted(kinds.items()))}), "
            f"{len(pack.probes())} probes, v{pack.version}, updated {pack.meta.get('updated') or now_iso()}")
