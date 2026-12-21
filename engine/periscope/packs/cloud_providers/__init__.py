"""Cloud training providers: one module per provider, imported only when someone asks for it.

    from periscope.packs.cloud_providers import discover, load
    for p in discover():                  # every provider this copy of Periscope knows, usable or not
        print(p["name"], p["available"], p["reason"])
    Together = load("together")           # the provider's class; ProviderUnavailable (with the reason) if it can't load

Each provider lives in its own module here (`hf_jobs.py`, `together.py`, `fireworks.py`, `ssh.py`, or any new
`<module>.py`) and defines ONE class following the Provider protocol written out in `cloud_train.py` (name, title,
key_env, docs, check, models, plan, submit, status, logs, fetch, cancel, forget). It registers itself:

    from . import register

    @register
    class TogetherProvider:
        name = "together"
        title = "Together AI"
        ...

Registration is forgiving on purpose. A module beside this file counts as a provider module when its source shows
any of these (read as text, without importing it, so helper modules such as hf_job_entry.py stay out):

- a registering decorator: `@register`, `@register_provider`, `@cloud_train.register`, `@ct.register_provider`, ...;
- a registering call: `register(TheClass)` / `register_provider(TheClass)`;
- `PROVIDER = TheClass`;
- or simply a top-level class with a `name = "..."` string and a `def submit(...)` method.

Once imported, a module that registered nothing has its `PROVIDER` class, else its provider-shaped classes (a `name`
string and a callable `submit`), registered for it.

**Lazy, one at a time.** Nothing here is imported until a provider is asked for (`load`, `discover`). A provider
module that fails to import (most often an optional SDK that isn't installed, raised as ImportError when the module
loads) disables only that provider; `discover()` lists it with `available: False` and the reason in plain words, and
every other provider keeps working. A class may also name optional packages in `requires = ("huggingface_hub",)`:
if one isn't installed the provider is listed as unavailable with "needs the Python package ..." rather than failing
later in the middle of a job. A class may define `unavailable_reason()` (a classmethod returning a string, or None
when it's fine) for any other check that needs no network.

Provider names are the short ids used on the command line and in job records: 'hf-jobs', 'together', 'fireworks',
'ssh'. A module's name is the provider name with '-' turned into '_'.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import pkgutil
import re
import sys

#: The providers this copy of Periscope is meant to ship, name -> module (also listed when the module is missing,
#: so a half-installed copy says what's absent instead of silently showing fewer providers).
KNOWN = {"hf-jobs": "hf_jobs", "together": "together", "fireworks": "fireworks", "ssh": "ssh"}

#: Credentials each known provider reads, used only when its module can't be imported (to still say what it needs).
KNOWN_KEY_ENV = {"hf-jobs": ("HF_TOKEN",), "together": ("TOGETHER_API_KEY",),
                 "fireworks": ("FIREWORKS_API_KEY", "FIREWORKS_ACCOUNT_ID"), "ssh": ()}

#: Human titles for the known providers (the class's own `title` wins when it loads).
KNOWN_TITLES = {"hf-jobs": "Hugging Face Jobs", "together": "Together AI", "fireworks": "Fireworks AI",
                "ssh": "Any GPU machine over SSH"}

REGISTRY: dict[str, type] = {}       # provider name -> class, filled as modules register
_FAILED: dict[str, str] = {}         # module name -> why it couldn't be imported (cached; reset() clears it)
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")


class ProviderUnavailable(RuntimeError):
    """A provider that can't be used here, with the reason in plain words (`.name`, `.reason`)."""

    def __init__(self, name: str, reason: str):
        super().__init__(f"{name}: {reason}")
        self.name = name
        self.reason = reason


class UnknownProvider(KeyError):
    """No provider of that name, in this copy of Periscope or any module beside this file."""

    def __init__(self, name: str, known: list[str]):
        super().__init__(name)
        self.name = name
        self.known = known

    def __str__(self) -> str:
        return f"no cloud provider called {self.name!r}; known: {', '.join(self.known) or 'none'}"


def register(cls: type) -> type:
    """Class decorator: add a provider class to the registry under `cls.name` (a short id like 'hf-jobs')."""
    name = getattr(cls, "name", None)
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(f"{cls.__qualname__}.name must be a short lower-case id like 'hf-jobs', not {name!r}")
    REGISTRY[name] = cls
    return cls


def module_for(name: str) -> str:
    """The module that should hold provider `name` ('hf-jobs' -> 'hf_jobs')."""
    return KNOWN.get(name) or name.replace("-", "_")


def name_for(module: str) -> str:
    """The provider name a module is expected to register ('hf_jobs' -> 'hf-jobs')."""
    for n, m in KNOWN.items():
        if m == module:
            return n
    return module.replace("_", "-")


#: A registering decorator (@register, @register_provider, @ct.register, @cloud_train.register_provider), a
#: registering call (register(X), ct.register_provider(X)) or PROVIDER = X.
_PROVIDER_MARK = re.compile(r"^\s*@(?:\w+\.)*register(?:_provider)?\b|^\s*PROVIDER\s*=|\bregister(?:_provider)?\(",
                            re.M)
#: ... or the shape of one: a top-level class with a `name = "..."` string and a `def submit(` method.
_CLASS_MARK = re.compile(r"^class\s+\w+", re.M)
_NAME_MARK = re.compile(r"^\s+name\s*(?::\s*str\s*)?=\s*[\"']", re.M)
_SUBMIT_MARK = re.compile(r"^\s+def\s+submit\s*\(", re.M)


def _looks_like_provider(modname: str) -> bool:
    """Whether an unlisted module beside this file declares a provider, judged from its source without importing
    it (helper modules such as hf_job_entry.py, the script a Hugging Face job runs, are not providers)."""
    try:
        spec = importlib.util.find_spec(f"{__name__}.{modname}")
        origin = spec.origin if spec else None
        if not origin or not origin.endswith(".py"):
            return False
        with open(origin, encoding="utf-8", errors="replace") as fh:
            src = fh.read()
    except (ImportError, ValueError, OSError):
        return False
    if _PROVIDER_MARK.search(src):
        return True
    return bool(_CLASS_MARK.search(src) and _NAME_MARK.search(src) and _SUBMIT_MARK.search(src))


def module_names() -> dict[str, str]:
    """Every provider name -> module: the known ones plus any other module beside this file (or on a folder added
    to this package's __path__) whose source declares a provider (see the module docstring for what counts)."""
    out = dict(KNOWN)
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_") or info.ispkg or info.name in out.values():
            continue
        if _looks_like_provider(info.name):
            out.setdefault(name_for(info.name), info.name)
    return out


def _registered_from(modname: str) -> list[type]:
    full = f"{__name__}.{modname}"
    return [c for c in REGISTRY.values() if getattr(c, "__module__", None) == full]


def _adopt(mod, modname: str) -> list[type]:
    """Classes a module provides when it didn't call register(): PROVIDER = cls, else its provider-shaped classes."""
    found = []
    explicit = getattr(mod, "PROVIDER", None)
    if inspect.isclass(explicit):
        found = [explicit]
    else:
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if obj.__module__ == mod.__name__ and isinstance(getattr(obj, "name", None), str) \
                    and callable(getattr(obj, "submit", None)) and _NAME_RE.match(obj.name):
                found.append(obj)
    for c in found:
        register(c)
    return found


def _missing_requirement(cls: type) -> str | None:
    """Why the class can't run here without touching the network (missing optional package, own check), or None."""
    for pkg in getattr(cls, "requires", ()) or ():
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            pip = getattr(cls, "pip", {}).get(pkg, pkg) if isinstance(getattr(cls, "pip", None), dict) else pkg
            return f"needs the Python package {pkg} (pip install {pip})"
    check = getattr(cls, "unavailable_reason", None)
    if callable(check):
        try:
            why = check()
        except Exception as e:  # noqa: BLE001 — a broken self-check disables the provider, with what it said
            why = f"its own check failed: {type(e).__name__}: {e}"
        if why:
            return str(why)
    return None


_OWN_PACKAGE = __name__.split(".")[0]          # 'periscope': a name inside it is a mismatch, not a missing package


def import_failure(e: ImportError) -> str:
    """Why a provider module couldn't be imported, in plain words.

    - A package that isn't installed (ModuleNotFoundError naming something outside Periscope): "needs the Python
      package X (pip install X)".
    - A name the installed package doesn't have (`from huggingface_hub import run_job` on an old huggingface_hub; a
      plain ImportError): "X is installed but has no Y (upgrade it: pip install -U X)".
    - Anything inside Periscope itself (a renamed helper, a missing file): the error as Python wrote it, labelled as a
      mismatch between the provider module and this copy of Periscope; no pip advice, since pip can't fix it."""
    name = getattr(e, "name", None) or ""
    top = name.split(".")[0]
    inside = top == _OWN_PACKAGE or name.startswith(".")
    if isinstance(e, ModuleNotFoundError):
        if name and not inside:
            return f"needs the Python package {top} (pip install {top})"
        return (f"couldn't be imported: {e.msg if hasattr(e, 'msg') else e} (a file this copy of Periscope "
                f"doesn't have: update Periscope or the provider module)")
    wanted = getattr(e, "name_from", None)            # Python 3.12+
    if not wanted:
        m = re.search(r"cannot import name '([^']+)'", str(e))
        wanted = m.group(1) if m else None
    if name and not inside and wanted:
        return f"{top} is installed but has no {wanted} (upgrade it: pip install -U {top})"
    if inside:
        return (f"couldn't be imported: {e.msg if hasattr(e, 'msg') else e} (the provider module and this copy of "
                f"Periscope don't match: update one of them)")
    return f"couldn't be imported: {e}"


def _import(modname: str) -> list[type]:
    """Import one provider module (once) and return the classes it registered. Raises ProviderUnavailable."""
    if modname in _FAILED:
        raise ProviderUnavailable(name_for(modname), _FAILED[modname])
    full = f"{__name__}.{modname}"
    if full in sys.modules:
        return _registered_from(modname) or _adopt(sys.modules[full], modname)
    try:
        spec = importlib.util.find_spec(full)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        why = f"not included in this copy of Periscope (no cloud_providers/{modname}.py)"
        _FAILED[modname] = why
        raise ProviderUnavailable(name_for(modname), why)
    try:
        mod = importlib.import_module(full)
    except ImportError as e:
        why = import_failure(e)
        _FAILED[modname] = why
        sys.modules.pop(full, None)
        raise ProviderUnavailable(name_for(modname), why) from None
    except Exception as e:  # noqa: BLE001 — a broken module disables only itself
        why = f"couldn't be loaded: {type(e).__name__}: {e}"
        _FAILED[modname] = why
        sys.modules.pop(full, None)
        raise ProviderUnavailable(name_for(modname), why) from None
    classes = _registered_from(modname) or _adopt(mod, modname)
    if not classes:
        why = f"cloud_providers/{modname}.py defines no provider class"
        _FAILED[modname] = why
        raise ProviderUnavailable(name_for(modname), why)
    return classes


def load(name: str) -> type:
    """The class of provider `name`, importing its module if needed. Raises UnknownProvider for a name nobody
    provides and ProviderUnavailable (with `.reason`) for one that can't be used here."""
    if name in REGISTRY:
        cls = REGISTRY[name]
    else:
        names = module_names()
        if name not in names:
            raise UnknownProvider(name, sorted(names))
        classes = _import(names[name])
        if name not in REGISTRY:
            got = ", ".join(sorted(c.name for c in classes))
            raise ProviderUnavailable(name, f"cloud_providers/{names[name]}.py registers {got}, not {name}")
        cls = REGISTRY[name]
    why = _missing_requirement(cls)
    if why:
        raise ProviderUnavailable(name, why)
    return cls


def discover() -> list[dict]:
    """Every provider name this copy knows, each as {"name", "module", "available", "reason", "cls"} (cls None when
    unavailable). Importing one module never stops the others from being listed."""
    out, seen = [], set()
    for name, modname in sorted(module_names().items()):
        try:
            cls = load(name)
            out.append({"name": name, "module": modname, "available": True, "reason": None, "cls": cls})
        except ProviderUnavailable as e:
            out.append({"name": name, "module": modname, "available": False, "reason": e.reason, "cls": None})
        except UnknownProvider:
            continue
        seen.add(name)
    for name, cls in sorted(REGISTRY.items()):           # registered from somewhere else (tests, plugins)
        if name in seen:
            continue
        why = _missing_requirement(cls)
        out.append({"name": name, "module": getattr(cls, "__module__", None), "available": why is None,
                    "reason": why, "cls": None if why else cls})
    return out


def reset() -> None:
    """Forget cached import failures (after installing a missing package, or between tests)."""
    _FAILED.clear()


def unregister(name: str) -> None:
    """Remove a provider from the registry (tests)."""
    REGISTRY.pop(name, None)
