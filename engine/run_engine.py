"""Entry point used by PyInstaller (the package's __main__ uses a relative import)."""
import sys

if __name__ == "__main__":
    if sys.argv[1:2] == ["--convert"]:      # a process of its own for llama.cpp's converter (periscope/convert.py starts it)
        from periscope.convert_hf import main
        main(sys.argv[2:])
    else:
        from periscope.server import main
        main()
