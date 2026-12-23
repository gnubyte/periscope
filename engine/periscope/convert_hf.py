"""The other side of convert.py: runs llama.cpp's converter for Hugging Face models, in a process of its own.

    python -m periscope --convert CONVERTER MODEL OUT.gguf TYPE NAME        (in the packaged app: periscope-engine --convert …)

CONVERTER is the folder engine/native/build.py makes (llama.cpp's convert_hf_to_gguf.py and what it needs); TYPE is auto, f16,
bf16, f32 or q8_0. It ends with code 0 when OUT.gguf is written. Otherwise the last line it says starts with FAILED and
holds {"kind", "message"} as JSON.

A download may bring programs along: .py files that the converter would run (transformers' trust_remote_code), or weights in
Python's pickle format, which can hold any program. None of that is ever run here. The converter is told that there is no such
code; where it asks for it all the same it is refused; and whatever still tried to start a program from the model's folder
is stopped by Python itself (`guard`). Nor does this process talk to the network: all it needs is on the disk.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading

FAILED = "PERISCOPE_CONVERT_FAILED "


class Refused(RuntimeError):
    """The model wants something run that came with it, or something fetched."""


def guard(folders: list[str]):
    """From now on, nothing in these folders can be run as a program, nothing is unpickled, and nothing goes over the network.
    (An audit hook: Python asks it before it does any of these, and it can't be taken out again.)"""
    folders = [os.path.join(os.path.realpath(f), "") for f in folders]

    def inside(name) -> bool:
        try:
            return isinstance(name, (str, bytes)) and os.path.realpath(os.fsdecode(name)).startswith(tuple(folders))
        except (OSError, ValueError):
            return False

    def hook(event, args):
        if event == "exec":
            if inside(getattr(args[0], "co_filename", None)):
                raise Refused(f"it wants to run {os.path.basename(args[0].co_filename)}")
        elif event == "import":
            if inside(args[1]):
                raise Refused(f"it wants to run {os.path.basename(args[1])}")
        elif event == "pickle.find_class":
            raise Refused("its weights are in Python's pickle format")
        elif event == "socket.connect":
            raise Refused("it wants to fetch something from the internet")
    sys.addaudithook(hook)


def without_code():
    """transformers and torch, but a model's own code doesn't exist for them, and pickled weights are refused."""
    import torch
    import transformers
    from transformers.models.auto import tokenization_auto as TA

    def no_pickle(*args, **kw):
        raise Refused("a part of it is in Python's pickle format (.bin, .pt or .pth)")
    torch.load = no_pickle

    def trusting_nothing(cls):
        real = cls.from_pretrained.__func__

        def from_pretrained(c, *args, **kw):
            kw["trust_remote_code"] = False
            return real(c, *args, **kw)
        cls.from_pretrained = classmethod(from_pretrained)
    trusting_nothing(transformers.AutoConfig)
    trusting_nothing(transformers.AutoTokenizer)
    read = TA.get_tokenizer_config

    def get_tokenizer_config(*args, **kw):          # "auto_map" names the .py files: without it, tokenizer.json is what counts
        found = read(*args, **kw)
        if isinstance(found, dict):
            found.pop("auto_map", None)
        return found
    TA.get_tokenizer_config = get_tokenizer_config


def any_name():
    """sentencepiece can't open a file on Windows whose folder has letters in its name that are not of that computer's own language."""
    try:
        from sentencepiece import SentencePieceProcessor as P
    except ImportError:
        return

    def load(self, path):
        with open(path, "rb") as f:
            return self.LoadFromSerializedProto(f.read())
    P.LoadFromFile = load


def follow_parent(home: str):
    """Ends this process when Periscope is gone, which would have deleted `home`: it holds the other end of stdin, which closes with it."""
    def wait():
        try:
            until_closed()
        except OSError:
            pass
        shutil.rmtree(home, ignore_errors=True)
        os._exit(1)
    threading.Thread(target=wait, daemon=True).start()


def until_closed():
    """Returns when the other end of stdin has closed."""
    if os.name != "nt":
        while os.read(0, 4096):
            pass
        return
    # While one thread reads from a pipe on Windows, whoever only asks what kind of file it is waits too, and every DLL with a C
    # library of its own asks that as it is loaded: importing torch would never end. So look at the pipe now and then instead.
    import ctypes
    import msvcrt
    import time
    kernel, pipe = ctypes.WinDLL("kernel32"), msvcrt.get_osfhandle(0)
    peek, kernel.GetFileType.argtypes = kernel.PeekNamedPipe, [ctypes.c_void_p]
    peek.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, *[ctypes.c_void_p] * 3]
    if kernel.GetFileType(pipe) != 3:                # no pipe: somebody runs this by hand
        threading.Event().wait()
    while peek(pipe, None, 0, None, None, None):
        time.sleep(0.5)


def main(argv: list[str]):
    converter, model, out, kind, name = argv
    given = os.environ.get("PERISCOPE_CONVERT_HOME")            # (convert.py deletes it, also when it ended this process)
    home = given or tempfile.mkdtemp(prefix="periscope-convert-")       # transformers would copy a model's .py files there
    follow_parent(home)
    for f in (sys.stdout, sys.stderr):
        f.reconfigure(encoding="utf-8", errors="replace")
    sys.dont_write_bytecode = True                   # nothing may be added to a signed app
    own = None if getattr(sys, "frozen", False) else os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    sys.path[:] = [os.path.join(converter, "gguf-py"), converter] + [p for p in sys.path if p and os.path.realpath(p) != own]
    try:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HOME=home, HF_MODULES_CACHE=os.path.join(home, "modules"),
                          TOKENIZERS_PARALLELISM="false")
        try:
            guard([model, home])
            without_code()
            any_name()
            import convert_hf_to_gguf
            sys.argv = ["convert_hf_to_gguf.py", model, "--outfile", out, "--outtype", kind, *(["--model-name", name] if name else [])]
            convert_hf_to_gguf.main()
        finally:
            if not given:
                shutil.rmtree(home, ignore_errors=True)
    except SystemExit as e:
        if e.code:
            print(FAILED + json.dumps({"kind": "Exit", "message": ""}), flush=True)
            raise SystemExit(1) from None
    except BaseException as e:  # noqa: BLE001 - convert.py says it in plain words
        import traceback
        traceback.print_exc()
        why = e
        while why is not None and not isinstance(why, Refused):       # libraries wrap what stopped them into their own words
            why = why.__cause__ or why.__context__
        e = why or e
        print(FAILED + json.dumps({"kind": type(e).__name__, "message": str(e)}), flush=True)
        raise SystemExit(1) from None
