"""Knowledge packs: what your private models should know and do, kept as plain files, tested against any model,
and compiled into the models where that pays. See docs/knowledge-packs.md.

    from periscope.packs import PackStore, Teacher
    store = PackStore()
    pack = store.create("Godot 4")
"""
from .pack import Pack, PackStore, FORMAT, read_jsonl, now_iso, new_id, slugify  # noqa: F401
from .teacher import Teacher, TeacherError, extract_json, strip_thinking  # noqa: F401
