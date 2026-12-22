"""Models that are bigger than the computer's memory: weights stay in the GGUF, in the file's own quantization, and
are read, expanded and used piece by piece (`store`), under a memory budget (`memory`)."""
