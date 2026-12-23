import sys

if sys.argv[1:2] == ["--convert"]:      # a process of its own for llama.cpp's converter (convert.py starts it)
    from .convert_hf import main
    main(sys.argv[2:])
else:
    from .server import main
    main()
