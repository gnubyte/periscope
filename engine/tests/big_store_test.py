"""Weights bigger than memory (periscope/big/quants, store, memory) and the GGUF readers under them.

    cd engine && .venv/bin/python -W ignore -m unittest tests/big_store_test.py -v

What is held against what:
- every quantization against ggml's C code. GOLDEN holds blocks that llama.cpp's `ggml_quantize_chunk` made (commit
  d0a75b3, with an importance matrix) and the hash of what its `to_float` turns them into; gguf-py is the second
  opinion on random bits. With a llama.cpp build at hand (PERISCOPE_GGML=/path/to/libggml-base.so) the C code is run too;
- the store against plain matmuls with the whole weights in memory, under any budget, also from several threads at once;
- what can go wrong with a file or a drive: always one sentence, never a hang or a crash;
- the operations the GPU path uses against the list of those PyTorch has for MPS. No Mac was used: that they also give
  the right numbers there is what `quants.check` finds out, on the user's machine, before trusting them.
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from periscope import gguf_io  # noqa: E402
from periscope.big import memory, quants as Q, store as S  # noqa: E402
from periscope.gguf_io import GGUFFile, GGUFSet, Place  # noqa: E402

GT = Q.GT

# type -> (sha256 of the float32 bytes ggml gives, base64 of 2 rows of 256 weights as ggml quantized them; 64 for F16 …)
GOLDEN = {
    "F16": ("d9c5197b6b2af3f1cbe78ddd943c08cc",
        "vSEjpRygOyV9KIClKicDFzes4BZNqTUnQ6BjFvYZM6RKIDsc2iMjqX4bmB6mnbWhyKLTprsa1qauIWgkRaAmKeKQZJghIzUfa6crJcwd"
        "daXzonwknaUwnuei+qdeoFUeKyipKEUlWyW4H7+mWpRmJNKPLZzaqAmmxahHomQYh6gotBU1pTYatD81TTf8NJI03blGqx6wk7T/MI60"
        "p7AOupe5cDQPtDe4I7aeIAs1kDG+OeCz1S18tH+0JTHXLbi6yqj3ODW8QzBROH63eDfbNAcxvrHGMaqydrsoNSCw67RwtN8xRrI7K12w"
        "WTnyuHA39rKSHD2zgDWDMiS6FrF/sQ=="),
    "BF16": ("90392c820424c6894e323b16da4dcc15",
        "ODykvAS8pzwQPbC85TzgOoe93Doqvec8CLzMOj87hrwJPIc7ezwkvXA70zu1uze8WbzavFc727w2PI08CbwlPRy6DbtkPOc77bylPLk7"
        "r7xevI88tLzGu128/7wMvMs7BT0VPak8qzz3O9i8i7qNPPq5hrsbvcG8Gb1JvAw7Eb2FvqM+1T6Dvqg+6j6gPpI+PL9pvQS+kr4gPpK+"
        "Fb5CvzO/jj6Cvge/xL4UPKE+Mj44P3y+uz2QvpC+JT67PVe/Gb0fP4e/CD4KP/C+7z6bPiE+OL45PlW+b7+lPgS+nb6Ovjw+Sb5nPQy+"
        "Kz8ev+4+X76SO2i+sD5QPkS/I74wvg=="),
    "F8_E4M3": ("f67cd02521ffcd9bf05a88f73ca24b9c",
        "BoqEChGLDgGYAZMOhAEBiAQCCJICA4OGh44CjgYJhBKAgQcEjwoDi4cJi4OHkIQDEBELCwSNgQmAgpKMkoYBkagqLagqLyoptJegqSKp"
        "obSzKaiwrAUqIzOoHKmpIhy1kjK4ITGvLyoioySltyqgqqkkpRahM7IvpgKmKyW0oqM="),
    "Q8_0": ("bf674adcb3c57a4c3a6f2d49abd90389",
        "PxAW2fEnRNc2A4EDsDbwAwbgEAgeswcM9evmzQbNFSHwTuQM/vkvGJ9EE7nTO7fs05jjFW16RUYZqPw6/vKBsYPXB4nYDP0s1KMAxR0P"
        "yBNZTBIeF/ICgc3cHeRJ/UEG0dB61cThPg2/OtfNKi3I9eqjxpBJ+SkD0MnXT/RFDn/Yyxk/1DfoHzsN6tDeJwEVzNA47ue3z05/p9By"
        "oI4nA7hVIPIf/nAW5zRaDtsTRw7Wqge7+PLPTBb3Dx/+JX8L7jwVAisKJRVMUhL9EQtLnz/VJM/EQ/kh2BHGLdX2DaVTwpUmpcb+ueDc"
        "c7v1gawN0DUwgcMW3yGfvdgoDO/O2MwdBQ4FBRDh89EAzhka6c/FHtkwP9kyRS8rkfft1RjV6o6WKtqwxgEwGm3bDtbVGA6BPiD7S4EQ"
        "Qcc4JRPqFuePJ/Db3xboB/BRtTjmAeUqGaPt66cduOAtLAJW1dql4+sr0Ycz0ajZgTuYyOLhveUGRFs3k9zbH97F4/3tEuGQD/x/KqHM"
        "EEI+0y/S6QjS0inbNRzhr+PbTSDus6w4JPUfTgl/ERQo79J8XQi9IOHFQ/sG+ybACS4LKRAfEEcd9knSN/Q3QviofysRfK/UAZAqnCXp"
        "Du3sqdkIQhy7HlftKho82AvtSsUKHv1//mQu0potzr4D4sfLSeK+NQY+0h4cRfsJudPz7/ghIrkgtNoOjy2h1NSwIeVeDIH+pVeoww=="),
    "Q4_0": ("dce3aa2ae863e38dd2ce952ef51dbc5c",
        "MSCZlqc6jJV7eGBYg1uXqHjWsRz4+MvaoiyJw4V8AzcFUYYJ+ByIC1ViqGTKicWJXV35Wkln4Zy8xLs7lTV8CbrObE+zSaVoB525G+r1"
        "WIfbK2SZao0bc6BeAJ6KZwN3m054jVl5a3M3OXeGBhudItxFGqUkTIhKZWn0S3UH4BxFrIuQhIqWanFThVupp2VVri4Wu2w2S4y7q/Fn"
        "l1VZpZcBLTBonWCJfNQ8ymmHabahKnd2Ri40Zhu6KF1mZkN2h8rVsStlzq9KvFq4mXe6v1eoUGWu26ekObApjc1kpslGg4eAZ8d1WXtQ"
        "2q/XpIbpZOtlmXWUmN2hhkdhYq9TueZWtcqHqbS7R6bIUYhCpC4avChZUzWnZ+eaCoMq4yZJ"),
    "Q4_1": ("312804d83b390e9a7a6b538c6903972a",
        "wB82rKqWuDudpox5cFmTXKi5iedKHd6o5+e6uZIreLN1ewM2BVGGGVodyah3CkVSl2S5eLSIXEvoWUhWeh18qEM6RLNpuXPmRTGDoEum"
        "WYevHeqoRuQVCZd4NMSaZpVy5IxeojIdIahjmPx3U7CHYaZ1k4zIxodp8Rrapp0i3EUapSRMhzplafRLdQeOHKapZs6usKWst42SZadt"
        "y8mGZ6ousLoWu2w2S4y7q/Fnl1VapZcBQi8qvHm/cKqO9U3ce5h7x7EsiIZNLWi5I2YLyxhOZWZCZpfb5cAcZc0v17q1Q6VHZohFQKhX"
        "r5pRJFhb6S9zucRgEIk4JahbZl6HF2iUYo4TL126KEx5BqwUm2aLa2ciX4q4n28uPLmsNQmYOiR3VTszt1gmr3a9Ki7VuhvOKWpkNrh4"
        "+KsLlDv0Nlo="),
    "Q5_0": ("172ac069600bda7e375afe86717618ea",
        "LRzZaje0IxtOZRkr99DQkBaXPkDhrNgYbYLfQeD/lpM0WQJ3CucHbQqzHBP8GNN+0RMAFavFQNmUAokSq6nytJPOR5nNrxdTaHlVZit6"
        "5wFTfNeOV5E7wESZ155tSmMmxOuwDZZWySLDCSbWMKsDmrEnkYAFvQf+JovfCaHyttZtUe4MxBaVKiURKkO4iiVaSIkPdMuy+Hb6D1kZ"
        "phh+NJpHFiAYEyzE46cLlTI+2ZvAKvYQ4mU7VrhrlglmNeK/LruzOy0COyzaJaoazznQEuipd3XSDdNdMkXu26UpPEgIPFe8BnYwm8vL"
        "hdwdlbpxJrrQq98y2vKEZ6RgMv5kbr5QkMtMpk5YMawnYLQKQvqbyUuBfBb/EL6N+6L2sPmqqAyvHq5nDOG31rky6Sgxu1D7jsAcq6JS"
        "9hu2Ysu9aYUPQndnf0yAofCUvCoLlkIrJGlPoadqTt7PJAQHRLZbgg=="),
    "Q5_1": ("bc350228bd7a8a4d2023af16f2a01049",
        "NRs1rN169/RWTXB4TV0bA/CzR7tggwTuEhnzqGyCn0Df74WDNFjyd/rnB20asxwSBhnSqMJ+URMPBZq0P8iD8XkCqqjio4LOAhmOqDJQ"
        "6KyGdpmY1IQH/ZyCJ3CYbrQ/MhmaqChhkrWLyCoDPvFYmCXMK+XIGL5ThRk3qASIJjXHL+buplD90ivqJfd/i/7B6BYKp5UqJREqVLiL"
        "NVpZmQ91y8P5hvsPFBiXqeY4/nXev36Ae3qQHEXqb92ooy3fciq/uvYS4mU8Z8lslxp3RvLAPru0Sz4CGisxvNtnutribvBFDfqLuPYw"
        "9p9yWQENAimmuTxICDxo3QioMq7s7ZXuP8j7oTnbzyvZuiDNBQ1qh0qOvPCKgDCeXiOiSKCWPyuYudiSSaSq4SAVgkthyN7PLz/iOuUv"
        "uyoaulfzUOFBmPINSBk2zQbHzTOfBHEvMippuR2pCaRKiwRCdlnvq2h2j6JeX/5sQirAug+XQisle0GyuGtv7+A2BhhW11yT"),
    "Q2_K": ("7cb94661c4d866faff022e7db687c33b",
        "/6lld0SYljZ3dXYUI2WWQ1rpTUrSzWqhhC1wNuWh5ZkuDhqYKpJl6SUlUpEylhVTdcntCmWCSeEWZUXciadLWCHHvJSDqoRTaxaXFv/e"
        "ZQNhGmocvs3tq5qZz5mei4ypOal4q1leYmlutl4aiFnZpRJNqZTEWsV5RZ5SXtdZ5rl5MkZUpchYlipFWkZpi5URnjlUrzOVCHJdEK9Z"
        "2Zk6kBX6LXoVKXks"),
    "Q3_K": ("dc046c542f0147cca680b24f2df6fc1e",
        "V77zI12KN91gVxT1vG0tem6byqO/0Y83Xy+REdyQSzCBo+iVgq+WFOhYtT7bEJw3j5x7exS4IAVhgvS6t79h9bmGvSeoY9J2Al2pnybh"
        "pIcCryBgFhhto8kjPTy3pY8SIBriWGAK/3J0UwF8MJCa252uD3VLa5rJ8jTJGlyASJM4RjAb4RO5kk2eFuVxYGO9UhdJ6nn1JTw33/GX"
        "H73dtY+i3iy1ua+zzGv3Idy8XNo+M2uUy9IoaUB8Q0yNUSRoQ+PpU0X85Cw+N1ziSLYW9NYS1ODqLg+Pg/vGIQ=="),
    "Q4_K": ("13e135fb0a5a81b2ffdfa36c4460bc9f",
        "5gdKFL+ra6y/ZGShXvqcpXp2qJsttow5ULkzbFgZaYfq6buzmSp4t3dlCTUKW4gON6pFMpeUOWhUGDwMuGmZdkcwRLVptnvnSziFpU6l"
        "VIVGhMV5Nwh0FGpWNsOEa46SZJ7xcFm3g3ypdpmHzdiGam3i7AVaxXTMJ1p12bSbZXdpwq20oaqydJhjpmXPw4dgBhg4JPX66v6z/6n0"
        "nwiDQZb7DKbrXNvLoYi3dRrFh2Fxu3ajhPhL2n+WecW1KomAUzZbe2iOVQaCdverFUCMtbJGoExhhEZGpFapnV4sUVaEwJB5yEW4a7a+"
        "dyf4pIL+LEZxCKMRmmWGZWghVom2mLzlmahLZIeFi7O3SbZPZq0axCBqYzK3dfOjC5Uy+jdb"),
    "Q5_K": ("e0e169bb1b3242f03b13b7e5615beef8",
        "qQNJFL/sbKy/ZWSiLfCupEOM4xNJmofFEEcE5Y3VHSJHs+OKl+mNm/YEuQj1uYMZBv1QOU2NK3Ogc3fboDPELtX0h4c0VfFwD+sEaxa4"
        "EB5vZZqET0hz0ckiegiC40L+gHCZm9N8CP+XgCp6nmq4PHv4auNuAdgotaxbdfi47hPIHeLgo1/1ySLcEv58gfvF6vToC7WqCMlfpfvS"
        "iTbb/9K0e4hzdZUZQOds3K+nL9D4Ez0k9Pno/7O/q/Sq5pIy4qPl1ncNsxPqs4pMsWIu+FiDCFYiA7EDqYJdjgb1I3Is5wlc16q3hmIA"
        "bvskmw7S42b8Rgnxh7T/PPKba1QCAKh+qenDD6wNBe7vOCyBCmxmjUCLtPqOjjmfUyyvSqOdGoEg1YKbYdhuf98/8koV/0qd8gFIFDbM"
        "DczCM54DfiJauxQxhrkP+whmb4Jtf848JIhAtLdlburmNwgaVdVflg=="),
    "Q6_K": ("9cb55b9649cd6073bfc5807147f8cf4c",
        "9fYcCgHGrlHQYeyubKGBuBoNNH99myT5CiRNRPdTFoHvDl4nssUW2qJyCipC4LcWy+6hwTb63w6g3aEMsSZig4YMWSbAC81s4bU2Y938"
        "INczr0YRa5GsJ/n8iH/O9tkeQ9fJFRFRgoeNC2+rOM1FawAnMJ00MavfhT4HG/0MLCEW5VlKo41qYkQucDblYqaZrY2dH6kRdhq6p1FT"
        "sVWaUHaKvhlmkUqyFWZSr4pkWFspx7CUiqaEF1YFlhWzwlUKgFHDtcq3t09Nt7xh18mo3Q6B5Y2xtQ5jXWyRnru0RxTaQKVrBvxhIIyH"
        "+5cTFXXmU3Cf83AUULKOycUbBVqE2sz3hfco4ns75+MHEFe+SAFaGaVTVZIXo9hc3vDsixYEDHHgLRflG8QZcv4CY3bNACwyzN7pQy7b"
        "opPS7/Im4AUMYUmzgFBcw4uZhDsKB5VioxiFnqOprnea2kiVGWXSiWUUxBrFKEWeEh7HWea5eSJGVIbjV5kRKlVoRaCZHaEGZoAglQth"
        "WgOoVsmWNZMF+S15W2R/X1NUi0uAopdcnFM8ZUcM"),
    "IQ4_NL": ("d94c5700cd3a94269b449aa300df6bfb",
        "URCalacrjZV8aGBIgkynuHjVrwz499zaoS2KwoR9AiYEQZUKHQ2IC0VSqGTaidSJTk35WjpXd43NxLsslTR8CbrObD+zSaVYO43KHOv1"
        "WIbcLFSZWo0cYqBO7I2LVgJ3qz5njUl5XGImKWeF9gqdIe00G7QjPYc7VVnzPHQHuA1ErIyQg4qVW3FDhUuppmRF4B4VvF0lPI3Mq/FX"
        "llRapJYBcSBYrWCJfdQ8y2mGarahK2dlrx0jVQvLGE5UVTJlhtvkwBxU1J87vErIqnbKz1e4QGSu7KezJaAZft5Ttdk1gneAVtZ1SXxA"
        "4p7ms4X5QvxUqXSjqe6wdDZQfp5CyvRGw9uHqsLNJ6XYQHgxGh8avSdJUyS3Z+ebC4Mq4yU5"),
    "IQ4_XS": ("c16370bd5df2c7b1a592906cdf208e1d",
        "FIHAH/BNY7OalacrjZV8aGBIgkynuHjV+Pfc2qEditKEfQImBEGVCogLRVKoZNqJ1IlOTflaOlfNxLsslTR8CbrObD+zSaVYygzr9ViG"
        "3CxTmVqNHGKgTotWAnerPmeNSXlcYiYpZ4WdIe00G7QjPYc7VVnzPHQHRKyMkIOKlVtxQ4VLqaZkRXGMwD8HzJ5nFbxdJUyNzKvxV5ZU"
        "WqSWAVitYIl91DzLaYZqtqErZ2UjVQzLGD5UVTJlhtvkwBxUO7xKyKp2ys9XuEBUruynsxl+3lO12TWCd4BW1nVJfEDms4X5Q/xUqXSj"
        "qe6wdDZgQsr0RsPbh7rCzSe12EB4MRq9J1lTJLdn55oLgyrjJTk="),
    "IQ3_XXS": ("4d538affde7c3a58cd98539d29d04ff9",
        "QAo8HFg6lABvjUqwMVC5kcPx4xLTR4Amm3oeHPkZzvKXQW9+jtrn0Ax3KbLSajUUSxWDeUwHor9w3fh/fH4/RWVvpgp6+ZM+2GetgMtt"
        "xddlaldNE3mxUwRw6sr2Vdlz4GmpGE55bMadTWzfYKFHZw+9akR/e2yfwmeuMxPfiLChdBxphsYW81hUnGUUHrLx2yDJUhk/QsinQSmQ"
        "CUK1FIWeN6iJdkfjJE31/MPbbahXmF7vJzBN8SDGy9NiiX3D8HSPug=="),
    "IQ3_S": ("ecee8aae2651eacf270c14f4278f8c02",
        "xgjNQf5tb20fZ41rTor8JY3GpoaKHqQ85582P9EcdONph+nyaLq5gRrfp5lxbmcjjiWuOy0hhE+G4vOE7zlz29As0OIFdTwGsokmlchL"
        "k31gvz2BruzNLxdTx55NSrEnEYBq1drvWeeBy5+YuYbXGJ6Tx6ByjnS+wfmDzB4D5hL3++FDWnpfwCPEFCHq5vbkA2WL8qZAMs0jkmHG"
        "lIpnmY8heaII0aogD3lxNAmKE1KYIFgOS1yY1AnvHZol2lXlw7f3w98y2vInYLQKqAyrHqJSthv0ab3c/unfvA=="),
    "IQ2_XXS": ("1e50d4b0e1e4c2e878b0b356dc40af7a",
        "3Q5RCCWKpgp6+ek9n+aTPth3Kw8OvK2Ay30YG9UlxddlioX+t5ZXTRN5qhEkNrFTBHCxLZrl6sr2VZVVhI/Zc+BpwB4i07bTiXZHs6Ec"
        "WTokTfXsIGMefcPbbZjqobAiV5he74nYsCUnME3xtfFnTCDGy8MVpzAYYol9wxYlYGDwdI+6"),
    "IQ2_XS": ("44537893c720d07ef71ff441d97ab346",
        "2w6aTBIqF9CZlz0nfPo5wap9VloVAoxcp9yviqVemS9fplSv7zV/myGRRmMTT0siVwCL1VwqL7a1XzOyh84AA7Wfn4Z2h2eGc0j/HlwS"
        "kdsrOpE1N0k1NIqrdM5ChsFuZm7qhpmvGmHK9Ub1Dk+TwetoMRW7QNkZx16kPB/EQiVh7Fo3wOB30kd6bKm6rpqNr5ycxw=="),
    "IQ2_S": ("18799e1d9188cab311dbfe5d17177630",
        "ww7tEhk9g7spHm0V1RNACW1/j+5ZEnjxWnIwOBSCO9DZxiaVyEuTfWC/PYGu7M0vF1PHnk1KsScRgGrV2u9Z54HLwKNANb4G19CflnaH"
        "d4ZjOOke1jQtND0+KqpRU4a7PVqUZek2KF01YLQEIod8RZJjVjwJ7x2aJdpV5cO398PfMtryJ2C0CqgMqx6iUrYb9Gm93M4xRKsdTYxE"
        "uq6qnM+sm8Y="),
    "IQ1_S": ("b5d8c349bba2da308fb64effe4a2ec2a",
        "khtFE/DRimaLB3Yfy6oFJDRwbTv6+tIUkKrKaV86HmwHteX8mbMjNeM5kLwgOSWhBqPFK448nj66Zjycj94dVzpmG47I9WfwsO6A9a87"
        "zK7SgXeWzeOn92TGMXbud/NoM1zb0A=="),
    "IQ1_M": ("86d9f0399af150a10e41edce5bc0093f",
        "RRPw0YpmZwfOf8uqUyQ0cF47Rg3SFJKqyh0O7x5sIrXN4zme3CRLR6BuQES1kY6at7aZJNPEkRKOPL0+QmY8nI/eHVc6ZoymyPVnI0ju"
        "qBpVO24ca8uGlp2Tzb7MuWmgVvdt22xr04v126QHr8vdKg=="),
}

# What llama-quantize (llama.cpp d0a75b3, `Q4_K_M`) wrote for the weights of `mini_weights`: every shape has four dims.
LLAMA_QUANTIZE = (
    "c-n=O2Ut^A8-Q71t84-;uprPXZdOqdS-~m@WFjOXxfu`wgaimPYzR;gA?zh2kT9hTnF`7f_h4v6kpdbVrNtmvlplWWQ}l29pXWKx_uPBm^M2p?&b`;"
    "(9%?5kCMG5&_Gu`5j%uGH5ugGzEX5d0!;#2z07qxg0NK_1pwG`K6s#{+dHsd47sU_fgU0zWsPr|f_&VDs0Ov=g10i%Y1)vh?q&3EBb!vRU0KQ%T9#5"
    "tc*HLRKtuH770N~LCKUy%BhF=FttWNDOKrEdOQ0Zhpsxb+`;{PgcZK`~kIK&^I(f=aWnxpx51S1ewCt6Fn^B+=DuuOo4ruxx*(KO#cG~gddrub2%SI"
    "L?_1Jf;Ebvl57U0oK6U0aF{0%(D&@y`s(U$F!-1whl8{=gcrX&pfK^8u*n)h6PNg8?#;ME|pYV(ZRY{HwT8?62|XX?Rh5jQ6hXh5FwOth34fgGGFu1"
    "ta+>s()c45U6OpUoiD=N|X4P(paBm;Qx^^{L!n268JAZ$*+8hYcCy0?Eep!Tg-iVAeGvMsLH#T*V{)P4+J~J9z!R++IIR7`(^9!H;Lmzp_5bKt1o=A"
    "6rstw6Oi|!IVl4^SWkb;m`Is?QN=|nyD`J_{^dDc5N9~s?YnpB@pZe(K;#TXHMD<5>ok9=0b8tnMeMNC1Q~Q(_LwuJ_E*#f$kLdM$sopE05vh;vx#1"
    "{N&yLKe9Q%x^IXgK51#Z*_0=nQ?^b2o^7)Q5AA)E3bAPx7K_k?w$T?o$g|ETo6H>jKvCgFyu8v&$@~b69CmL)bS>(u=kW=}9!*pSsQYBGhqMem>QDv"
    "k-X)yD)ZTJ!S)7W^B&kRQm7%@}#R8=QF5>1!NDaWxkjpSG!TZR>6X+A%iA@3SKB`p0`%~JHFL3+tF)ue1;^3m18SG~%e<Ilj>oayKtb~mgl0zmtASa"
    "}}U&@)JjN=#8Uqhq9^pITl#!poDcXh#uHGg<_8bw24VbSXJ<VOS0|*;O{JsC_uPdWI<QQ--4MwR`a6PV|@qJgsx%nR2LM9`F2FX9y2bnq+v#%KFZM5"
    "?kwD*41lfvDY%c(`g8JOq*4FmDMz+;{Lk<Lw@13*Svzo!3}-xkKA9^?3H*z8z)K2P+U`#FAp6v+^SsOLRa_p&Jcfp2(w^FHzd8V>Zv=b*9MLq`|%}*"
    "pX@M5IJ;9@e8&afWf#w+@P~7dQ_)}_xJ&AdI#%vXB4;U9>du*(t#2?^cH)-WE>#5~4(<dkRLpGO`P6Jrvus`OrhT0Gw#w`GiXNZVr|wo(pUPK@K%WM"
    "cd!OfOJ<`y%+Z_&1U=p~-d5v7mnUa%@{>hc;OdD3NXGySHjHBH1<u{UQ+s)+0m7O@~Zbi+Hy7djcOuL0R#uc9b{3*R?2N5MRqf3?+ak+B_!6~?5)9r"
    "8b=%=G;6SpPQVY2;o4fh=!@2W=JJd=X|Sn*c#LVNb2tVl^`e+c@rOGkudj6@Er{p8iA;kJ+n#k=>x2FgnBi~fj;FqCaMS(L!$KAd(ZJ9<M7!SL2$Eg"
    "_Jyll;Q7Ij$9%a0h+5p=V0o?6&xCc)6R;AYpw4BW^`JZd-Z6RgSJ3UV9ogl}sHxF?b)_S>1S@!aAGgVu_6Tr|-)G(QgTM;vQbyqtiuoF6h{DgL2sS$"
    "K0+HE?JgE?C{RAAGWbzTStdR-pU*>bQ1JSJS_NdhRiEGOp;gMAw0m^75T6@<Hq~&B?HjY*YKX*=ktaKvY2u=BMDpegs!YfNzaWfL&dnwQ|){8wj6bi"
    "(cx^I%k>x;LbwHkpXNaS&}woN`bP>J)Nl@DTslq(nrv&7qc7HSqC<_j#SELq;k)S7CGE<GX6XG^M%H<4!ObW-j(iPppY6Ow9BB+czX)wP7c<WW3B#t"
    "F%&UOvphXgZI)-fQV%wREP}xpAt0GURv*S;=ES7%bU<Wa#*G|u`U3h#0IJ!DL%PXyP;MG1sv$)*#qKf5Mms=1eP9iflzT}Q;O%y`}Y8DGi)T=F@!sL"
    "<)750SYFS5GR$JvYaAGV9V)$h`N@j&CQCiqGk#^<I^pE=a%u}0cU?VYomdf@@vF@{gPY_5#H<Gej!S#KPfxS9D;f&3%pT`Rq;9qOE!-d5$O2ivyWPC"
    "Xx1_eSRwRCjY`xm{h%FI*40wNTbdA1XlHO7QepBqh~CDvO)l?uwonxaenSTwqoG(13E=-_e%FFAHtw(Ix)v|LME|s@2^(&b?GW+MxDL38~*4MPQN{;"
    "bB2CY*V!kvj`+I-60{l8sJ@P$Y#HLF!?j;U8OK(ETlU(FSY*gi{}}L=x2{OLR{KFEnDWnfR#3!-;tGX@m=vOutya-A8hGC&W75Cm3LH<Hrf{JB48~R"
    "hSeYxS;w?G&#v-;S*%FV8U(*3VEAYz!x((3f)RLW`O@2}-&!hlSE@Vt51*!-lT4>;_;#5LWZ)P){dZ1?0bYMcrioW#uzUyA!)8gTE@0^fMehEn0sni"
    "8P3;Lqqx{@bBc_2V?&60Y&3@#=s>Tq3-qU!=F%f3OcYB;5C#Ob`NQ+KLLWDAhlFU+k&+H{o+_%Wnqb8~R3&beceNCX(=VVYyPKcZ0R;|~+FI*~{;I?"
    "Ia=)SET=Eb-U$z}hcYHfXKe}8`gOD22^GRU*kN6rY0=!hAdjM`a`Yl@oBZFbvuF26m{*{Y(I6hyGdyBG&aeDJoddF~!K51H7TnLO>0d5KHr4>YuNmt"
    "%8UB>P$j%z`Rg?<9QuC<MX@hUL+#&L-uIPNX1BWo-}zsw=}nI#N*;ydwB*Zl!E_?(|0qTQE>_aG~=yTzYRBA~V#S*Kd);40D&irlyzAG_rs}b}@dw#"
    "10}Lb0WP;#Fx0c5)L68dKEC+LVOKIUct+m<Rh&|?Oz;4I=4yQqmyj{pXb}+O5?+73QXl{MUDYK7sESexh%IlA*d<(Zm{_CgS@EV1b9rUAU>%N5|i5{"
    "u4ttB`>!kWFXvWXejk45E^k0ROkD_D=z&S=T)``0mnU5_s<q*SEU0Q8^4mS+PPlvNLEH$Nas1n1#I$(}D!Dr`OVaiQG#p_gtv-hLicLNsrIJaJhDwp"
    "`;6w(a;cc-O$KKH?{-@d2A_!f`qaL(DY?{dGJQx*MkO;ZolRx~+e0gf%FcsQ*vES{s0u(G-SrpB!2zZXT>2cxXpn=5V!q~>@U;(p`#t|}YW_Tef#DR"
    "vUdR>o7F<v=D!$;P@mF$GMQgn?MYN&=snWePh!;jleDU)6Csk=ryp-Z=dgg1vng7Hky8^nM^m3^*B&`>FtBu5N6!bbLGqX>k0H==#B%Sn|ABo0oLvE"
    "M(_l`87g+u{EoTvW54")


def mini_weights() -> dict:
    r = np.random.default_rng(0)
    return {n: (r.standard_normal(sh) * 0.05).astype(np.float32) for n, sh in (
        ("token_embd.weight", (4, 256)), ("blk.0.attn_norm.weight", (8,)), ("blk.0.ffn_up_exps.weight", (3, 2, 256)),
        ("blk.0.ffn_down.weight", (2, 256)))}


def same(a, b) -> bool:
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


# ---------------------------------------------------------------------- expanding
class Quants(unittest.TestCase):
    def both_ways(self, raw, t):
        """expand() as the CPU does it, and with the GPU's one-step multiply."""
        out = []
        for one in (False, True):
            Q.ONE_STEP = one
            try:
                out.append(Q.expand(torch.from_numpy(raw), t).numpy())
            finally:
                Q.ONE_STEP = None
        return out

    def test_every_type_is_ggmls(self):
        self.assertEqual({t.name for t in Q.EXPAND} - {"F32"}, set(GOLDEN))
        for name, (want, b64) in GOLDEN.items():
            raw = np.frombuffer(base64.b64decode(b64), dtype=np.uint8).reshape(2, -1).copy()
            for w in self.both_ways(raw, name):
                self.assertEqual(hashlib.sha256(w.tobytes()).hexdigest()[:32], want, name)

    def test_random_bits_against_gguf_py(self):
        for t in Q.EXPAND:
            block, size = Q.SIZES[t]
            raw = np.random.default_rng(int(t)).integers(0, 256, (6, size * 32), dtype=np.uint8)
            with np.errstate(all="ignore"):
                want = Q.expand_numpy(raw, t)
            for w in self.both_ways(raw, t):
                self.assertEqual(w.dtype, np.float32)
                self.assertTrue(same(w, want), t.name)

    def test_leading_axes_chunks_and_half(self):
        for t in ("Q4_K", "IQ2_XXS", "Q8_0", "F32", "BF16"):
            block, size = Q.SIZES[GT[t]]
            raw = torch.from_numpy(Q.sample_blocks(t, 3 * 4 * 2)).view(3, 4, -1)
            w = Q.expand(raw, t)
            self.assertEqual(tuple(w.shape), (3, 4, 2 * block))
            self.assertTrue(torch.equal(Q.expand(raw, t, chunk=block), w))
            self.assertTrue(torch.equal(Q.expand(raw[1, 2], t), w[1, 2]))
            self.assertTrue(torch.equal(Q.expand(raw, t, torch.float16), w.half()))
            self.assertTrue(torch.equal(Q.expand(raw, int(GT[t])), w))

    def test_result_is_its_own_memory(self):
        a = np.arange(8, dtype=np.float32)
        raw = torch.from_numpy(a.view(np.uint8).reshape(2, 16).copy())
        Q.expand(raw, "F32").zero_()
        self.assertTrue(same(raw.numpy().view(np.float32).ravel(), a))
        odd = torch.cat([torch.zeros(1, dtype=torch.uint8), raw.reshape(-1)])[1:].view(2, 16)      # not aligned
        self.assertTrue(same(Q.expand(odd, "F32").ravel(), a))

    def test_other_types_go_through_numpy(self):
        for t in ("TQ2_0", "MXFP4", "Q2_0"):
            raw = Q.sample_blocks(t, 8).reshape(4, -1)
            self.assertTrue(same(Q.expand(torch.from_numpy(raw), t), Q.expand_numpy(raw, t)), t)
        ints = np.arange(-3, 5, dtype=np.int32)
        self.assertTrue(same(Q.expand(torch.from_numpy(ints.view(np.uint8).copy()), "I32"), ints.astype(np.float32)))
        with self.assertRaisesRegex(ValueError, "Q8_K"):
            Q.expand(torch.zeros(Q.SIZES[GT.Q8_K][1], dtype=torch.uint8), "Q8_K")
        with self.assertRaisesRegex(ValueError, "whole number"):
            Q.expand(torch.zeros(100, dtype=torch.uint8), "Q4_K")

    def test_a_device_that_gets_it_wrong_is_not_trusted(self):
        class Bad:              # stands in for a GPU: `b.to(device)` and `.cpu()` are what check() needs of it
            type = "bad"
        real, seen = Q.EXPAND[GT.Q4_K], []

        def broken(b):
            seen.append(1)
            w = real(b)
            return w if len(seen) == 1 else w * 1.001
        orig, printed = torch.Tensor.to, []
        try:
            Q.EXPAND[GT.Q4_K] = broken
            torch.Tensor.to = lambda self, *a, **k: self if a and isinstance(a[0], Bad) else orig(self, *a, **k)
            dev, torch.device = torch.device, lambda d: d if isinstance(d, Bad) else dev(d)
            Q.print = lambda *a, **k: printed.append(" ".join(map(str, a)))
            self.assertFalse(Q.check("Q4_K", Bad()))
            self.assertIn("expanded on the CPU instead", printed[0])
            for e in (RuntimeError("MPS backend out of memory\nmore"), NotImplementedError()):      # also one without a word
                def fails(b, e=e, calls=[]):
                    calls.append(1)
                    if len(calls) > 1:
                        raise e
                    return real(b)
                Q.EXPAND[GT.Q4_K] = fails
                Q._checked.clear()
                self.assertFalse(Q.check("Q4_K", Bad()))
                self.assertIn(e.__class__.__name__, printed[-1])
            Q.EXPAND[GT.Q4_K] = real
            Q._checked.clear()
            self.assertTrue(Q.check("Q4_K", Bad()))
        finally:
            torch.Tensor.to, torch.device, Q.EXPAND[GT.Q4_K] = orig, dev, real
            del Q.print
            Q._checked.clear()

    @unittest.skipUnless(os.environ.get("PERISCOPE_GGML"), "set PERISCOPE_GGML to a libggml-base to run ggml itself")
    def test_against_ggml_itself(self):
        class Traits(ctypes.Structure):
            _fields_ = [("name", ctypes.c_char_p), ("block", ctypes.c_int64), ("inter", ctypes.c_int64),
                        ("size", ctypes.c_size_t), ("quant", ctypes.c_bool), ("to_float", ctypes.c_void_p),
                        ("from_float", ctypes.c_void_p)]
        lib = ctypes.CDLL(os.environ["PERISCOPE_GGML"])
        lib.ggml_get_type_traits.restype = ctypes.POINTER(Traits)
        lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
        fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
        w = (np.random.default_rng(5).standard_normal((32, 1024)) * 0.05).astype(np.float32)
        im = np.ascontiguousarray((w ** 2).mean(0) + 1e-3, dtype=np.float32)
        for t in Q.EXPAND:
            tr = lib.ggml_get_type_traits(int(t)).contents
            if not tr.to_float:
                continue
            raw, c = np.zeros((32, Q.row_bytes(t, 1024)), np.uint8), np.zeros_like(w)
            n = lib.ggml_quantize_chunk(int(t), w.ctypes.data, raw.ctypes.data, 0, 32, 1024, im.ctypes.data)
            self.assertEqual(n, raw.nbytes)
            fn(tr.to_float)(raw.ctypes.data, c.ctypes.data, c.size)
            for y in self.both_ways(raw, t):
                self.assertEqual(y.tobytes(), c.tobytes(), t.name)


class MpsOps(unittest.TestCase):
    """The operations and number types of the GPU path, recorded while it runs here on the CPU."""

    def test_only_what_mps_has(self):
        import importlib.util

        from torch.utils._python_dispatch import TorchDispatchMode
        spec = importlib.util.find_spec("torchgen")
        yaml = Path(spec.origin).parent / "packaged/ATen/native/native_functions.yaml" if spec else None
        if yaml is None or not yaml.exists():
            self.skipTest("this PyTorch comes without its list of operations")
        entry = {}
        for blk in re.split(r"\n(?=- func: )", yaml.read_text()):
            m = re.match(r"- func: ([\w.]+)\(", blk)
            if m:
                entry[m.group(1)] = blk

        def on_mps(name):
            blk = entry.get(name, "")
            d = re.search(r"structured_delegate: ([\w.]+)", blk)
            if d:
                blk = entry[d.group(1)]
            return bool(blk) and (bool(re.search(r"^\s+[\w, ]*\bMPS\b[\w, ]*:", blk, re.M)) or "Composite" in blk
                                  or "dispatch:" not in blk)
        self.assertFalse(on_mps("embedding_renorm_"))               # the list does tell: about 300 of its entries lack MPS
        self.assertFalse(on_mps("cudnn_convolution"))
        ops, kinds = set(), set()

        class Watch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                ops.add(func.name().removeprefix("aten::").removesuffix(".default"))
                for x in torch.utils._pytree.tree_leaves((args, out)):
                    if isinstance(x, torch.Tensor):
                        kinds.add(x.dtype)
                return out
        with tempfile.TemporaryDirectory() as d:
            gf, _ = toy(d)
            st = as_gpu(S.Store(gf, "cpu", budget=1e8))
            for t in Q.EXPAND:                      # the tables are made on the CPU: before the watch starts
                Q.expand(torch.from_numpy(Q.sample_blocks(t, 4)), t)
            Q.ONE_STEP = True
            try:
                with Watch():
                    for t in Q.EXPAND:
                        Q.expand(torch.from_numpy(Q.sample_blocks(t, 4)), t)
                    st.matrix("blk.0.a.weight").mm(torch.randn(2, 512))
                    x = torch.randn(3, 2, 512, requires_grad=True)
                    st.experts("blk.0.ffn_up_exps.weight").mm_many([0, 2, 5], x).sum().backward()
                    st.rows("blk.0.a.weight", torch.tensor([[3, 1], [3, 3]], dtype=torch.int32))
            finally:
                Q.ONE_STEP = None
                st.close()
        self.assertGreater(len(ops), 15)
        self.assertEqual([n for n in sorted(ops) if not on_mps(n)], [])
        self.assertLessEqual(kinds, {torch.uint8, torch.int8, torch.int16, torch.int32, torch.float16, torch.float32})


# ---------------------------------------------------------------------- the store
def quantize(w, t):
    """Any bytes do for a matrix: random blocks of the type (gguf-py can't quantize to the K and IQ types)."""
    n = w.size // Q.SIZES[GT[t]][0]
    return Q.sample_blocks(t, n, seed=int(abs(w.flat[0]) * 1e6)).reshape(*w.shape[:-1], -1)


def toy(folder, name="toy.gguf", split=0, big=0):
    """A small GGUF with the shapes that matter, and its float weights."""
    rng = np.random.default_rng(0)
    p = Path(folder) / name
    w = gguf_io._Writer(str(p), arch="toy", **({"split_max_tensors": split} if split else {}))
    w.add_uint32("toy.block_count", 2)
    w.add_uint32("toy.expert_used_count", 2)
    w.add_string("general.name", "Toy")
    w.add_array("tokenizer.ggml.tokens", ["a", "bé", "", "d" * 300])
    w.add_array("tokenizer.ggml.token_type", [1, 2, 3, 4])
    w.add_array("toy.layer_kinds", [0, 1])
    kinds = {"blk.0.a.weight": ((700, 512), "Q4_K"), "blk.0.ffn_up_exps.weight": ((6, 300, 512), "IQ2_XXS"),
             "blk.0.ffn_down_exps.weight": ((6, 512, 256), "Q6_K"), "blk.1.a.weight": ((300, 512), "Q8_0"),
             "blk.0.n.weight": ((512,), "F32"), "blk.1.heads.weight": ((4, 16, 32), "F16"),
             "token_embd.weight": ((900, 64), "F16"), "output.weight": ((900, 512), "Q5_K")}
    if big:
        kinds["blk.1.big.weight"] = ((big, 4096), "Q4_K")
    for n, (sh, t) in kinds.items():
        a = rng.standard_normal(sh, np.float32) if n != "blk.1.big.weight" else np.zeros(sh, np.uint8)
        if t in ("F32", "F16"):
            w.add_tensor(n, a.astype(np.float32 if t == "F32" else np.float16))
        else:
            w.add_tensor(n, quantize(a, t), raw_dtype=GT[t])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    gf = GGUFSet.open(sorted(Path(folder).glob("toy-00001-of-*"))[0]) if split else GGUFFile.open(str(p))
    return gf, {n: gf.load(n) for n in kinds if n != "blk.1.big.weight"}


def as_gpu(st):
    """The code path of a GPU (batched matmuls, one upload for several pieces), on the CPU."""
    st.gpu, st.block, st.batch = True, S.PIECE, 1 << 26
    return st


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.gf, self.w = toy(self.dir.name)
        self.path = Path(self.dir.name) / "toy.gguf"

    def store(self, **kw):
        st = S.Store(self.gf, "cpu", **{"budget": 1e8, **kw})
        self.addCleanup(st.close)
        return st

    def near(self, a, b, tol=2e-5):
        a, b = torch.as_tensor(a).detach(), torch.as_tensor(b).detach()
        self.assertEqual(a.shape, b.shape)
        self.assertLessEqual(float((a - b).abs().max()), tol * max(1.0, float(b.abs().max())))


class Handles(Base):
    WAYS = ({}, {"expanded": 0}, {"budget": 0}, {"budget": 200e3}, {"budget": 1.2e6, "expanded": 8e5})

    def every_way(self):
        """Stores that keep everything, nothing, or a part; with pieces of a few rows; as a CPU and as a GPU works."""
        for kw in self.WAYS:
            for piece, gpu in ((S.PIECE, False), (1 << 14, False), (S.PIECE, True), (1 << 15, True)):
                was, S.PIECE = S.PIECE, piece
                try:
                    st = self.store(**kw)
                    if gpu:
                        as_gpu(st)
                    yield st
                    s = st.stats()
                    self.assertLessEqual(s["held"] + s["held_expanded"] + s["held_ahead"], s["budget"] + 1)
                finally:
                    S.PIECE = was

    def test_matrix(self):
        W = torch.from_numpy(self.w["blk.0.a.weight"])
        for st in self.every_way():
            M = st.matrix("blk.0.a.weight")
            self.assertEqual(M.shape, (700, 512))
            for _ in range(3):
                x = torch.randn(2, 3, 512, requires_grad=True)
                y = M.mm(x)
                self.near(y, x @ W.T)
                g = torch.randn_like(y)
                self.near(torch.autograd.grad(y, x, g)[0], g @ W)
                self.assertTrue(same(M.numpy(), W))
                idx = torch.tensor([[5, 699], [0, 5]])      # a tensor: as nested lists torch takes one index per axis
                self.assertTrue(same(M.full(idx), W[idx]))
            self.assertEqual(tuple(M.mm(torch.randn(512)).shape), (700,))
            self.assertEqual(M.mm(torch.randn(2, 512).double()).dtype, torch.float32)

    def test_experts(self):
        for name in ("blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"):
            W = torch.from_numpy(self.w[name])
            for st in self.every_way():
                X = st.experts(name)
                self.assertEqual(X.shape, tuple(W.shape))
                for es in ([4, 1, 1, 5], [0], [1, 4, 2, 3, 5, 0], torch.tensor([5, 4])):
                    es_ = [int(e) for e in es]
                    x = torch.randn(len(es), 3, W.shape[2], requires_grad=True)
                    y = X.mm_many(es, x)
                    self.near(y, torch.bmm(x, W[es_].transpose(1, 2)))
                    g = torch.randn_like(y)
                    self.near(torch.autograd.grad(y, x, g)[0], torch.bmm(g, W[es_]))
                    self.near(X.mm(es[0], x[0]), y[0], 1e-6)
                self.assertTrue(same(X.full(3), W[3]))
                self.assertEqual(tuple(X.mm_many([], torch.zeros(0, 3, W.shape[2])).shape), (0, 3, W.shape[1]))
                with self.assertRaises(IndexError):
                    X.full(6)

    def test_what_is_in_memory_never_changes_a_result(self):
        x, xs = torch.randn(4, 512), torch.randn(3, 4, 512)
        for gpu in (False, True):
            got = []
            for kw in self.WAYS:
                st = self.store(**kw)
                if gpu:
                    as_gpu(st)
                M, X = st.matrix("blk.0.a.weight"), st.experts("blk.0.ffn_up_exps.weight")
                for _ in range(4):
                    got.append((M.mm(x), X.mm_many([5, 0, 2], xs)))
            for a, b in got[1:]:
                self.assertTrue(torch.equal(a, got[0][0]) and torch.equal(b, got[0][1]))

    def test_only_what_is_there(self):
        """The bytes after a tensor's last expert are another tensor's: never handed out as weights."""
        name = "blk.0.ffn_up_exps.weight"
        for st in self.every_way():
            for e in (6, 100, -7):
                with self.assertRaisesRegex(IndexError, "6 experts"):
                    st.read(name, e)
            self.assertTrue(same(st.read(name, -1), self.w[name][5]))
            X, M = st.experts(name), st.matrix("blk.0.a.weight")
            for k in (1, 3):
                with self.assertRaisesRegex(ValueError, "2 experts need"):
                    X.mm_many([0, 1], torch.ones(k, 2, 512))
            self.assertEqual(tuple(X.mm_many([0, 1], torch.ones(2, 0, 512)).shape), (2, 0, 300))
            self.assertEqual(tuple(M.mm(torch.ones(0, 512)).shape), (0, 700))
        st = self.store()
        for _ in range(3):
            st.read(name, torch.tensor(2))                         # however the number is written, it is one piece
            st.read(name, np.int32(2))
        self.assertEqual(st.stats()["reads"], 1)

    def test_gradient_of_a_gradient(self):
        W = torch.from_numpy(self.w["blk.0.a.weight"])
        for st in self.every_way():
            M, x, got = st.matrix("blk.0.a.weight"), torch.randn(2, 512, requires_grad=True), []
            for mm in (M.mm, lambda x: x @ W.T):
                g, = torch.autograd.grad(mm(x).pow(3).sum(), x, create_graph=True)
                got.append(torch.autograd.grad(g.pow(2).sum(), x)[0])
            self.near(*got)

    def test_no_gradients_no_graph(self):
        st = self.store()
        with torch.no_grad():
            self.assertFalse(st.matrix("blk.0.a.weight").mm(torch.randn(2, 512, requires_grad=True)).requires_grad)

    def test_edits(self):
        for st in self.every_way():
            M, X = st.matrix("blk.0.a.weight"), st.experts("blk.0.ffn_up_exps.weight")
            new = M.numpy()
            new[3] = 7
            self.assertTrue(same(M.numpy(), self.w["blk.0.a.weight"]))      # a copy: nothing changed yet
            M.set(new)
            new[4] = 9                                                      # and the edit is a copy too
            self.assertEqual(float(M.full([3])[0, 0]), 7)
            self.assertNotEqual(float(M.full()[4, 0]), 9)
            self.assertAlmostEqual(float(M.mm(torch.ones(512))[3]), 7 * 512, places=2)
            M.reset()
            self.assertTrue(same(M.numpy(), self.w["blk.0.a.weight"]))
            X.set(np.ones((300, 512)), e=2)
            y = X.mm_many([1, 2], torch.ones(2, 1, 512))
            self.near(y[1], torch.full((1, 300), 512.0))
            self.near(y[0], torch.ones(1, 512) @ torch.from_numpy(self.w["blk.0.ffn_up_exps.weight"][1]).T)
            self.assertTrue(same(X.numpy(2), np.ones((300, 512), np.float32)))
            X.set(np.zeros((6, 300, 512), np.float32))
            self.assertEqual(float(X.mm(0, torch.ones(1, 512)).abs().max()), 0)
            X.reset()
            self.assertTrue(same(X.numpy(), self.w["blk.0.ffn_up_exps.weight"]))
            for bad in (lambda: M.set(np.ones((3, 3))), lambda: X.set(np.ones((3, 3)), e=0), lambda: X.set(np.ones((5, 300, 512)))):
                with self.assertRaises(ValueError):
                    bad()

    def test_vectors_rows_and_other_shapes(self):
        for st in self.every_way():
            self.assertTrue(same(st.vector("blk.0.n.weight"), self.w["blk.0.n.weight"]))
            self.assertEqual(st.shape("blk.1.heads.weight"), (4, 16, 32))
            self.assertTrue(same(st.read("blk.1.heads.weight"), self.w["blk.1.heads.weight"]))
            self.assertTrue(same(st.matrix("blk.1.heads.weight").full(), self.w["blk.1.heads.weight"]))
            E, before = self.w["token_embd.weight"], st.stats()["bytes_read"]
            idx = np.random.default_rng(1).integers(0, 900, (40, 3))
            self.assertTrue(same(st.rows("token_embd.weight", idx), E[idx]))
            self.assertLessEqual(st.stats()["bytes_read"] - before, 120 * 128)            # those rows and no others
            self.assertTrue(same(st.rows("token_embd.weight", 7), E[7]))
            self.assertEqual(tuple(st.rows("token_embd.weight", []).shape), (0, 64))
            with self.assertRaisesRegex(IndexError, "900"):
                st.rows("token_embd.weight", [900])
            before = st.stats()
            soon = st.rows_soon("token_embd.weight", idx)                                  # begun now, and given twice
            self.assertTrue(same(soon(), E[idx]) and same(soon(), E[idx]))
            self.assertEqual(st.stats()["rows_read"] - before["rows_read"], len(np.unique(idx)))
            self.assertTrue(same(st.matrix("token_embd.weight").soon(idx)(), E[idx]))
            with patch.object(st._files, "read_each", side_effect=OSError("gone")):
                soon = st.rows_soon("token_embd.weight", idx)
                with self.assertRaisesRegex(S.StoreError, "token_embd"):                # only by who asks for them
                    soon()
            self.assertTrue(st.has("output.weight"))
            self.assertFalse(st.has("nothing"))

    def test_as_one_layer_of_threads(self):
        """Several threads with a cache far too small, and hints flying: every result stays right."""
        st = self.store(budget=300e3)
        A, X = torch.from_numpy(self.w["blk.0.a.weight"]), torch.from_numpy(self.w["blk.0.ffn_up_exps.weight"])
        M, E, bad = st.matrix("blk.0.a.weight"), st.experts("blk.0.ffn_up_exps.weight"), []

        def work(seed):
            rng = np.random.default_rng(seed)
            try:
                for _ in range(25):
                    es = rng.choice(6, 3, replace=False).tolist()
                    st.prefetch([("blk.0.ffn_up_exps.weight", e) for e in es] + ["blk.1.a.weight", "blk.0.a.weight"])
                    x = torch.from_numpy(rng.standard_normal((3, 2, 512), np.float32))
                    self.near(E.mm_many(es, x), torch.bmm(x, X[es].transpose(1, 2)))
                    self.near(M.mm(x[0]), x[0] @ A.T)
                    r = rng.integers(0, 700, 5)
                    self.assertTrue(same(st.rows("blk.0.a.weight", r), A[r]))
            except BaseException as e:   # noqa: BLE001
                bad.append(repr(e))
        ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        self.assertEqual((bad, [t for t in ts if t.is_alive()]), ([], []))
        self.assertLessEqual(st.stats()["held"], 300e3)


class Memory(Base):
    def test_rank_and_scan(self):
        """Matrices come round in the same order with every token. When they don't all fit, plain LRU would miss every
        time; here the ones that are in stay in, and experts never push them out."""
        c = S._Cache(1000)
        for tok in range(6):
            hits = 0
            for i in range(15):                                     # 15 x 100 bytes needed, 1000 fit
                if c.get(("m", i)) is None:
                    c.put(("m", i), i, 100, 0)
                else:
                    hits += 1
                if c.get(("e", tok, i)) is None:
                    c.put(("e", tok, i), i, 100, 1)
            self.assertLessEqual(c.held, 1000)
        self.assertGreaterEqual(hits, 9)
        for _ in range(8):                                          # other work: the old ones make room in the end
            for i in range(5):
                if c.get(("n", i)) is None:
                    c.put(("n", i), i, 100, 0)
        self.assertTrue(all(("n", i) in c for i in range(5)))
        c.resize(150)
        self.assertLessEqual(c.held, 150)

    def test_nothing_goes_for_a_piece_that_cannot_stay(self):
        c = S._Cache(1000)
        for i in range(6):
            c.put(("m", i), i, 100, 0)
        for i in range(4):
            c.put(("e", i), i, 100, 1)
        self.assertFalse(c.put("wide", 0, 500, 0))                  # 600 bytes are matrices: 400 is all there is
        self.assertEqual((c.held, c.evicted), (1000, 0))
        self.assertTrue(c.put("fits", 0, 300, 0))
        self.assertEqual((c.held, c.by_rank, [k for k in c.q[1]]), (1000, [900, 100], [("e", 3)]))
        self.assertFalse(c.put(("e", 9), 0, 200, 1))
        self.assertIn(("e", 3), c)

    def test_less_budget_is_less_also_for_what_was_read_ahead(self):
        for less in ("budget", "clear"):
            st = self.store(budget=8e6)
            st.prefetch(["blk.0.a.weight", "blk.1.a.weight"])
            end = time.time() + 10
            while st.stats()["reads"] < 2 and time.time() < end:
                time.sleep(0.01)
            self.assertGreater(st.stats()["held_ahead"], 300e3)
            if less == "budget":
                st.budget = 2e6
                self.assertLessEqual(st.stats()["held_ahead"], 2e6 / 8)
                st.budget = 0
            else:
                st.clear()
            self.assertEqual(st.stats()["held_ahead"], 0)
            self.assertTrue(same(st.read("blk.0.a.weight"), self.w["blk.0.a.weight"]))

    def test_closed_in_the_middle_of_a_call(self):
        """What a call still had in hand when the store was closed isn't kept."""
        for gpu in (False, True):
            st = self.store()
            if gpu:
                as_gpu(st)
            expand = st._expand
            st._expand = lambda raw, t: (st.close(), expand(raw, t))[1]
            st.matrix("blk.0.a.weight").mm(torch.ones(1, 512))
            s = st.stats()
            self.assertEqual((s["held"], s["held_expanded"], s["held_ahead"], st._files._fd), (0, 0, 0, {}))

    def test_second_use_reads_nothing(self):
        st = self.store()
        M, X = st.matrix("blk.0.a.weight"), st.experts("blk.0.ffn_up_exps.weight")
        for _ in range(4):
            M.mm(torch.ones(1, 512))
            X.mm_many([1, 2], torch.ones(2, 1, 512))
        s = st.stats()
        self.assertEqual(s["reads"], 3)
        self.assertGreater(s["hits_expanded"], 0)                   # it all fits, so the rest of the budget holds floats
        st.budget = 100e3
        self.assertLessEqual(st.stats()["held"] + st.stats()["held_expanded"], 100e3)
        st.clear()
        self.assertEqual(st.stats()["held"], 0)
        M.mm(torch.ones(1, 512))
        self.assertEqual(st.stats()["reads"], 4)

    @unittest.skipUnless(sys.platform.startswith("linux"), "reads the peak from /proc")
    def test_peak(self):
        """100M weights (57 MB as Q4_K, 400 MB as float32) through a store that may keep 20 MB."""
        toy(self.dir.name, "big.gguf", big=24576)
        code = """
import sys, torch
sys.path.insert(0, sys.argv[2])
torch.set_num_threads(1)
from periscope.big.store import Store
from periscope.gguf_io import GGUFFile
def peak(): return next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmHWM")) / 1e3
st = Store(GGUFFile.open(sys.argv[1]), "cpu", budget=20e6)
st.matrix("blk.1.a.weight").mm(torch.randn(4, 512))
a, x = peak(), torch.randn(4, 4096, requires_grad=True)
st.matrix("blk.1.big.weight").mm(x).sum().backward()
print(peak() - a, st.stats()["held"] / 1e6)
"""
        out = subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(Path(self.dir.name) / "big.gguf"),
                              str(Path(__file__).resolve().parents[1])], capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        grew, held = map(float, out.stdout.split())
        self.assertLess(grew, 130)
        self.assertLessEqual(held, 20)

    def test_prefetch(self):
        st = self.store()
        st.prefetch(["blk.0.a.weight", ("blk.0.ffn_up_exps.weight", 3), ("blk.0.ffn_up_exps.weight", np.int64(4))])
        end = time.time() + 10
        while st.stats()["reads"] < 3 and time.time() < end:
            time.sleep(0.01)
        self.assertGreater(st.stats()["held_ahead"], 0)
        st.matrix("blk.0.a.weight").mm(torch.ones(1, 512))
        st.experts("blk.0.ffn_up_exps.weight").mm_many([3, 4], torch.ones(2, 1, 512))
        s = st.stats()
        self.assertEqual((s["reads"], s["prefetched"], s["held_ahead"]), (3, 3, 0))
        st.prefetch(["no such tensor", ("blk.0.ffn_up_exps.weight", 3)])                       # neither raises
        self.assertEqual(st.stats()["hint_errors"], 1)
        st.prefetch(["blk.1.a.weight", "no such tensor"])                                      # the good one is read
        while st.stats()["reads"] < 4 and time.time() < end:
            time.sleep(0.01)
        self.assertEqual(st.stats()["reads"], 4)
        st.prefetch([("blk.0.ffn_down_exps.weight", 1)])                                       # never taken up
        for _ in range(80):
            st.prefetch([])
        time.sleep(0.05)
        st.prefetch([])
        self.assertEqual(st.stats()["held_ahead"], 0)
        small = self.store(budget=100e3)
        small.prefetch(["blk.0.a.weight", "blk.1.a.weight", "output.weight"])                  # more than there is room for
        self.assertLessEqual(small.stats()["held_ahead"], 100e3 / 8)
        self.assertGreater(small.stats()["hints_dropped"], 0)


class Trouble(Base):
    def one_sentence(self, fn, pattern):
        t0 = time.time()
        with self.assertRaises(S.StoreError) as c:
            fn()
        self.assertRegex(str(c.exception), pattern)
        self.assertNotIn("\n", str(c.exception))
        said = str(c.exception).replace(os.path.realpath(self.dir.name), "").replace(self.dir.name, "")   # may hold "0x"
        self.assertIsNone(re.search(r"Errno|Traceback|0x", said), said)
        self.assertLess(time.time() - t0, 5)

    def calls(self, st):
        return (lambda: st.matrix("output.weight").mm(torch.ones(1, 512)), lambda: st.read("blk.0.a.weight"),
                lambda: st.rows("output.weight", [1, 800]),
                lambda: st.experts("blk.0.ffn_up_exps.weight").mm_many([0, 5], torch.ones(2, 1, 512)))

    def test_moved(self):
        st = self.store()
        self.path.rename(self.path.with_name("elsewhere.gguf"))
        for f in self.calls(st):
            self.one_sentence(f, "toy.gguf is no longer in .*moved, renamed or deleted")

    def test_cut_short(self):
        for used in (False, True):
            gf, _ = toy(self.dir.name, f"cut{used}.gguf")
            st = S.Store(gf, "cpu", budget=0)
            if used:
                st.read("blk.0.n.weight")
            os.truncate(gf.path, os.path.getsize(gf.path) - 300_000)
            self.one_sentence(lambda: st.read("output.weight"), "is cut short")
            st.close()

    def test_replaced(self):
        st = self.store()
        self.path.write_bytes(self.path.read_bytes() + b"0" * 64)
        self.one_sentence(lambda: st.read("output.weight"), "replaced by a different file")

    def test_a_path_of_any_form(self):
        """`./model.gguf` too: a changed file is noticed, and a new working folder changes nothing."""
        was = os.getcwd()
        self.addCleanup(os.chdir, was)
        for path in ("./toy.gguf", "toy.gguf", os.path.join(self.dir.name, ".", "toy.gguf")):
            os.chdir(self.dir.name)
            for cls in (GGUFFile, GGUFSet):
                st = S.Store(cls.open(path), "cpu", budget=0)
                self.addCleanup(st.close)
                os.chdir(was)
                self.assertTrue(same(st.read("blk.0.a.weight"), self.w["blk.0.a.weight"]))
                os.chdir(self.dir.name)
        st = S.Store(GGUFFile.open("./toy.gguf"), "cpu", budget=0)
        self.addCleanup(st.close)
        self.path.write_bytes(self.path.read_bytes() + b"0" * 64)
        self.one_sentence(lambda: st.read("output.weight"), "replaced by a different file")

    def test_drive_that_hangs_while_a_file_is_opened(self):
        """open() itself can hang (a network drive, a disk that is asleep). Nothing else may, closing least of all."""
        st, go, real = self.store(budget=8e6), threading.Event(), S._Files._open
        st.stall = 0.4
        st._files._open = lambda path, cached: (go.wait(30), real(path, cached))[1]
        self.addCleanup(go.set)
        st.prefetch(["output.weight"])
        self.one_sentence(lambda: st.read("blk.0.a.weight"), "has not answered")
        t = threading.Thread(target=st.close, daemon=True)
        t.start()
        t.join(5)
        self.assertFalse(t.is_alive())
        go.set()
        end = time.time() + 5
        while any(x.name == "periscope-weights" and x.is_alive() for x in threading.enumerate()) and time.time() < end:
            st._pool.idle_s = 0
            time.sleep(0.01)
        self.assertEqual(st._files._fd, {})                         # opened too late: closed again

    def test_drive_gone(self):
        st = self.store(budget=0)
        st.read("blk.0.a.weight")

        def dead(fd, offset, out):
            raise OSError(5, "Input/output error")
        st._files._fill = dead
        for f in self.calls(st):
            self.one_sentence(f, "can't be read any more .*drive unplugged")
        st.prefetch(["blk.0.a.weight", "output.weight"])
        time.sleep(0.1)
        self.assertEqual(st.stats()["held_ahead"], 0)
        del st._files._fill                                         # plugged in again
        self.assertTrue(same(st.read("blk.0.a.weight"), self.w["blk.0.a.weight"]))

    def test_one_bad_read_is_tried_again(self):
        st, fill, n = self.store(budget=0), S._Files._fill, []

        def once(fd, offset, out):
            n.append(1)
            if len(n) == 1:
                raise OSError(6, "Device not configured")
            fill(st._files, fd, offset, out)
        st._files._fill = once
        self.assertTrue(same(st.read("blk.0.a.weight"), self.w["blk.0.a.weight"]))

    def test_drive_that_stops_answering(self):
        st, go = self.store(budget=8e6), threading.Event()
        st.stall = 0.4
        st._files._fill = lambda fd, offset, out: go.wait(30)
        t0 = time.time()
        st.prefetch(["blk.0.a.weight", "output.weight"])
        self.assertLess(time.time() - t0, 0.2)
        for f in self.calls(st):
            self.one_sentence(f, "has not answered for 0 seconds")
        st.close()                                                  # nor does closing wait for it
        self.assertLess(time.time() - t0, 10)
        go.set()

    def test_closed(self):
        st = self.store()
        calls = self.calls(st)
        calls[0]()
        st.close()
        st.close()
        st.prefetch(["blk.0.a.weight"])
        for f in calls:
            self.one_sentence(f, "was closed")
        self.assertEqual(st.stats()["held"], 0)
        self.assertEqual(st._files._fd, {})

    def test_reader_threads_go_away(self):
        def readers():
            return sum(t.name == "periscope-weights" for t in threading.enumerate())
        st = self.store(budget=0)
        st._pool.idle_s = 0.05
        for f in self.calls(st):
            f()
        end = time.time() + 15
        while readers() and time.time() < end:
            time.sleep(0.02)
        self.assertEqual(readers(), 0)
        self.assertTrue(same(st.read("blk.0.a.weight"), self.w["blk.0.a.weight"]))         # and come back


# ---------------------------------------------------------------------- the files
class Files(Base):
    def test_a_split_model_is_a_model(self):
        with tempfile.TemporaryDirectory() as d:
            g, w = toy(d, split=3)
            one, f = GGUFSet.open(self.path), self.gf
            self.assertEqual(len(g.paths), 3)
            for m in (g, one):
                self.assertEqual({k: v for k, v in m.meta.items() if not k.startswith(("split.", "GGUF."))},
                                 {k: v for k, v in f.meta.items() if not k.startswith("GGUF.")})
                self.assertNotIn("tokenizer.ggml.tokens", m.meta)
                self.assertEqual((m.arch(), m.hp("block_count"), m.hp("nope", 5)), ("toy", 2, 5))
                self.assertEqual(m.field("tokenizer.ggml.tokens"), f.field("tokenizer.ggml.tokens"))
                self.assertEqual(list(m.tensors), list(f.tensors))
                for n, t in f.tensors.items():
                    u = m.tensors[n]
                    self.assertEqual((u.name, u.dtype, list(u.shape), u.n), (t.name, t.dtype, t.shape, t.n))
                    self.assertTrue(same(m.load(n), f.load(n)))
                    self.assertTrue(same(m.raw(n).data, f.raw(n).data))
                    self.assertEqual(m.where(n)[2:], f.where(n)[2:])
                    p = m.where(n)
                    with open(p.path, "rb") as h:
                        h.seek(p.offset)
                        self.assertEqual(h.read(p.n_bytes), f.raw(n).data.tobytes())
            with self.assertRaises(KeyError):
                f.raw("nope")
            self.assertEqual(f.path, one.path)
            self.assertIs(one.reader, one.readers[0])
            self.assertFalse(hasattr(g, "reader"))
            m = g.merged()
            self.assertEqual([t.name for t in m.tensors], list(f.tensors))
            self.assertEqual([k for k in m.fields if k.startswith("split.")], [])
            with S.Store(g, "cpu", budget=1e6) as st:
                x = torch.randn(2, 512)
                self.near(st.matrix("output.weight").mm(x), x @ torch.from_numpy(w["output.weight"]).T)
                g.close()                                           # the store has its own way to the files
                self.assertTrue(same(st.read("blk.0.a.weight"), w["blk.0.a.weight"]))

    def test_shapes_padded_to_four_dimensions(self):
        """llama-quantize writes every tensor's shape with four dimensions, the converters only with its own."""
        rng, p = np.random.default_rng(0), str(Path(self.dir.name) / "padded.gguf")
        m, e = rng.standard_normal((6, 64), np.float32), rng.standard_normal((3, 5, 32), np.float32)
        w = gguf_io._Writer(p, arch="toy")
        w.add_tensor("blk.0.a.weight", m[None, None])
        w.add_tensor("blk.0.ffn_up_exps.weight", e[None])
        w.add_tensor("blk.0.n.weight", m[0][None, None, None])
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        self.assertEqual(len(gguf_io.GGUFReader(p).tensors[0].shape), 4)       # so the file is what this is about
        for cls in (GGUFFile, GGUFSet):
            g = cls.open(p)
            self.assertEqual(list(g.tensors["blk.0.a.weight"].shape), [64, 6])
            self.assertEqual(g.load("blk.0.a.weight").shape, (6, 64))
            with S.Store(g, "cpu", budget=1e6) as st:
                self.assertTrue(same(st.matrix("blk.0.a.weight").numpy(), m))
                self.assertTrue(same(st.experts("blk.0.ffn_up_exps.weight").full(2), e[2]))
                self.assertTrue(same(st.vector("blk.0.n.weight"), m[0]))

    def test_a_file_from_llama_quantize(self):
        p = Path(self.dir.name) / "quantized.gguf"
        p.write_bytes(zlib.decompress(base64.b85decode("".join(LLAMA_QUANTIZE))))
        self.assertEqual({len(t.shape) for t in gguf_io.GGUFReader(str(p)).tensors}, {4})
        for cls in (GGUFFile, GGUFSet):
            g = cls.open(str(p))
            with S.Store(g, "cpu", budget=1e6) as st:
                self.assertEqual({t.dtype for t in g.tensors.values()}, {"F32", "Q4_K", "Q6_K"})
                for n, w in mini_weights().items():
                    self.assertEqual((st.shape(n), list(g.tensors[n].shape), g.load(n).shape), (w.shape, list(w.shape[::-1]), w.shape))
                    self.assertLess(float(np.abs(st.read(n).numpy() - w).max()), 0.012, n)
                    self.assertTrue(same(st.read(n), g.load(n)))
                w = g.load("blk.0.ffn_up_exps.weight")
                self.assertTrue(same(st.experts("blk.0.ffn_up_exps.weight").full(2), w[2]))
                self.assertTrue(same(st.rows("token_embd.weight", [3, 0]), g.load("token_embd.weight")[[3, 0]]))
                self.assertEqual(memory.sizes(g)["active"], g.where("blk.0.ffn_up_exps.weight").n_bytes * 2 // 3)

    def test_an_older_model_from_llama_quantize(self):
        """The models Periscope loads whole (here Gemma 3) read padded shapes through the same reader."""
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from tiny_model import write_tiny_gemma

        from periscope.transformer import Transformer
        own, padded = write_tiny_gemma(str(Path(self.dir.name) / "a.gguf"), layers=2), str(Path(self.dir.name) / "b.gguf")
        a, src = GGUFFile.open(own), GGUFFile.open(own)
        src.reader.tensors = [t._replace(data=t.data.reshape(*[1] * (4 - t.data.ndim), *t.data.shape)) for t in src.reader.tensors]
        gguf_io.write_edited_gguf(src, padded, {})
        self.assertEqual({len(t.shape) for t in gguf_io.GGUFReader(padded).tensors}, {4})
        out = []
        for g in (a, GGUFFile.open(padded)):
            self.assertEqual({n: t.shape for n, t in g.tensors.items()}, {n: t.shape for n, t in a.tensors.items()})
            m = Transformer(g, device="cpu", log=lambda *_: None)
            out.append(m.forward([1, 5, 9, 11], m.new_state())[0])
        self.assertTrue(torch.equal(*out))

    @unittest.skipIf(os.name == "nt", "needs a file with holes")
    def test_weights_past_four_gigabytes(self):
        """A real expert tensor (GLM's: 288 of 2048 x 4096) with nothing but holes before its last expert."""
        t, sh = GT.Q4_K, (288, 2048, 4096)
        size, p = Q.row_bytes(t, sh[2]), Path(self.dir.name) / "far.gguf"
        w = gguf_io._Writer(str(p), arch="toy")
        for i in range(5):
            w.add_tensor_info(f"blk.{i}.ffn_up_exps.weight", (*sh[:2], size), np.dtype(np.uint8), sh[0] * sh[1] * size, raw_dtype=t)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        w.close()
        with open(p, "r+b") as f:
            f.truncate(p.stat().st_size + 64 + 5 * sh[0] * sh[1] * size)
            place = GGUFFile.open(str(p)).where("blk.4.ffn_up_exps.weight")
            blocks = Q.sample_blocks(t, sh[1] * sh[2] // 256)
            f.seek(place.offset + place.n_bytes - blocks.nbytes)
            f.write(blocks.tobytes())
        self.assertGreater(place.offset, 1 << 32)
        W = torch.from_numpy(Q.expand_numpy(blocks.reshape(sh[1], size), t))
        with S.Store(GGUFFile.open(str(p)), "cpu", budget=1e8) as st:
            X, x = st.experts("blk.4.ffn_up_exps.weight"), torch.randn(2, 3, 4096)
            for gpu in (False, True):
                y = (as_gpu(st) and X if gpu else X).mm_many([287, 5], x)
                self.near(y[0], x[0] @ W.T)
                self.assertEqual(float(y[1].abs().max()), 0)
            self.assertTrue(same(st.rows("blk.4.ffn_up_exps.weight", [288 * 2048 - 1]), W[-1:]))
            self.assertLess(st.stats()["bytes_read"], 3 * sh[1] * size)

    def test_a_damaged_part_is_named(self):
        with tempfile.TemporaryDirectory() as d:
            g, _ = toy(d, split=3)
            second = Path(g.paths[1])
            g.close()
            whole = second.read_bytes()
            for data, said in ((whole[:-40], "is cut short or damaged"), (whole[:10], "is cut short"), (b"", "is cut short"),
                               (b"<html>404</html>" * 9, "is not a GGUF file"), (whole[:4] + b"\x09" + whole[5:], "can't be read: .*version")):
                second.write_bytes(data)
                for f in (GGUFSet.open, GGUFFile.open):
                    with self.assertRaisesRegex(ValueError, f"^{re.escape(second.name)} {said}"):
                        f(str(second))

    def test_a_real_dimension_of_one(self):
        """Some tensors end in a 1 of their own. As the converter writes them, as today's llama-quantize pads them, as
        an older one cut them short: always the converter's shape, which fingerprints and adapters go by."""
        rng, own, got = np.random.default_rng(0), {}, []
        for n, sh in (("blk.0.ffn_gate_inp_shexp.weight", (1, 64)), ("blk.0.ssm_conv1d_q.weight", (1, 48, 1, 4)),
                      ("blk.0.attn_norm.weight", (64,)), ("blk.0.attn_q.weight", (3, 64)), ("blk.0.ffn_up_exps.weight", (2, 3, 64))):
            own[n] = rng.standard_normal(sh, np.float32)
        for kind in ("converter", "padded", "cut"):
            p = str(Path(self.dir.name) / f"{kind}.gguf")
            w = gguf_io._Writer(p, arch="toy")
            for n, a in own.items():
                while kind == "cut" and a.ndim > 1 and a.shape[0] == 1:
                    a = a[0]
                w.add_tensor(n, a.reshape(*[1] * (4 - a.ndim), *a.shape) if kind == "padded" else a)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            for cls in (GGUFFile, GGUFSet):
                g = cls.open(p)
                got.append({n: list(t.shape) for n, t in g.tensors.items()})
                self.assertEqual(got[-1], {n: list(a.shape[::-1]) for n, a in own.items()}, kind)
                with S.Store(g, "cpu", budget=1e6) as st:
                    for n, a in own.items():
                        self.assertTrue(same(g.load(n), a) and same(st.read(n), a) and st.shape(n) == a.shape, n)
        self.assertEqual(len(got), 6)

    def test_metadata_as_gguf_reads_it(self):
        a, b = gguf_io.GGUFReader(str(self.path)), gguf_io._Reader(str(self.path))
        self.assertEqual(list(a.fields), list(b.fields))
        for k, x in a.fields.items():
            y = b.fields[k]
            self.assertEqual((x.offset, x.types, list(x.data), len(x.parts)), (y.offset, y.types, list(y.data), len(y.parts)), k)
            self.assertTrue(all(same(p, q) and p.dtype == q.dtype for p, q in zip(x.parts, y.parts)), k)
            self.assertTrue(same(x.parts[-1], y.parts[-1]))
            self.assertEqual(x.contents(), y.contents())
        t = b.fields["tokenizer.ggml.tokens"]
        self.assertEqual((t.contents(1), t.contents(slice(1, 3)), t.contents(-1)), ("bé", ["bé", ""], "d" * 300))
        for cut in (60, 200, 500):
            p = Path(self.dir.name) / "short.gguf"
            p.write_bytes(self.path.read_bytes()[:cut])
            for R in (gguf_io.GGUFReader, gguf_io._Reader):
                with self.assertRaises((ValueError, IndexError)):
                    R(str(p))

    def test_opening_reads_no_weights_and_is_quick(self):
        """A vocabulary of 150k with its merges: gguf's own reader needs over ten seconds here."""
        p = Path(self.dir.name) / "vocab.gguf"
        w = gguf_io._Writer(str(p), arch="toy")
        w.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(150_000)])
        w.add_array("tokenizer.ggml.token_type", [1] * 150_000)
        w.add_array("tokenizer.ggml.merges", [f"a{i} b{i}" for i in range(300_000)])
        w.add_tensor("x.weight", np.zeros((4, 8), np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        for cls in (GGUFFile, GGUFSet):
            t0 = time.process_time()
            g = cls.open(str(p))
            self.assertLess(time.process_time() - t0, 3)
            self.assertEqual(g.field("tokenizer.ggml.merges")[-1], "a299999 b299999")


# ---------------------------------------------------------------------- the plan
class Shapes:
    """Just the shapes of a real model: what the plan looks at, without its hundred gigabytes."""

    def __init__(self, arch, meta, tensors, path="/Users/me/model.gguf"):
        self.meta = {"general.architecture": arch, **{f"{arch}.{k}": v for k, v in meta.items()}}
        self.paths, self.tensors, self.places = [path], {}, {}
        for name, shape, t in tensors:
            n = int(np.prod(shape, dtype=np.int64))
            block, size = Q.SIZES[GT[t]]
            self.tensors[name] = SimpleNamespace(shape=shape, n=n, dtype=t)
            self.places[name] = Place(path, 0, n * size // block, GT[t], shape)

    def where(self, name):
        return self.places[name]


def qwen4(experts=256, path="/Users/me/model.gguf"):
    """Qwen4 35B-A3B with the release's shapes (256 experts, 8 of them a token, streams of rank 256, an n-gram table of
    160,003,584 rows; 512, 10 and 320 are transformers' defaults, not the model's), quantized about as UD-Q4_K_XL is:
    24.7 GB and its 11.5 GB table. Block 41 is the MTP one, which Periscope leaves out."""
    D, R, ts = 2048, 256, [("token_embd.weight", (2048, 248320), "Q5_K"), ("output.weight", (2048, 248320), "Q8_0"),
                           ("output_norm.weight", (2048,), "F32"), ("per_layer_token_embd.weight", (128, 160_003_584), "Q4_0")]
    for l in range(41):
        b, up, down = f"blk.{l}.", "Q4_K" if l % 5 < 3 else "Q5_K", "Q5_K" if l % 2 else "Q6_K"
        ts += [(b + "ffn_gate_exps.weight", (D, 512, experts), up), (b + "ffn_up_exps.weight", (D, 512, experts), up),
               (b + "ffn_down_exps.weight", (512, D, experts), down), (b + "ffn_gate_inp.weight", (D, experts), "F32"),
               (b + "ffn_gate_shexp.weight", (D, 512), "Q8_0"), (b + "ffn_up_shexp.weight", (D, 512), "Q8_0"),
               (b + "ffn_down_shexp.weight", (512, D), "Q8_0")]
        ts += [(b + k + ".weight", s, "Q8_0") for k, s in (
            (("attn_q", (D, 4096)), ("attn_k", (D, 512)), ("attn_v", (D, 512)), ("attn_output", (4096, D))) if l % 4 == 3 else
            (("attn_qkv_gate", (D, 12288)), ("ssm_out", (4096, D))))]
        ts += [(b + f"hc_{k}.weight", s, "Q8_0") for k, s in (("attn_up", (R, 8192)), ("attn_down", (8192, R)),
                                                              ("ffn_up", (R, 8192)), ("ffn_down", (8192, R)))]
    return Shapes("qwen4exp", {"block_count": 41, "nextn_predict_layers": 1, "expert_count": experts, "expert_used_count": 8},
                  ts, path)


def glm(t="Q3_K"):
    """GLM-5.3-Flash: 45 layers and an MTP block Periscope leaves out."""
    D, ts = 4096, [("token_embd.weight", (4096, 154880), "Q4_K"), ("output.weight", (4096, 154880), "Q6_K")]
    for l in range(46):
        b = f"blk.{l}."
        if l < 3:
            ts += [(b + "ffn_gate.weight", (D, 12288), "Q5_K"), (b + "ffn_up.weight", (D, 12288), "Q5_K"),
                   (b + "ffn_down.weight", (12288, D), "Q5_K")]
        else:
            ts += [(b + "ffn_gate_exps.weight", (D, 2048, 288), t), (b + "ffn_up_exps.weight", (D, 2048, 288), t),
                   (b + "ffn_down_exps.weight", (2048, D, 288), t), (b + "ffn_gate_shexp.weight", (D, 2048), "Q5_K"),
                   (b + "ffn_up_shexp.weight", (D, 2048), "Q5_K"), (b + "ffn_down_shexp.weight", (2048, D), "Q5_K")]
        ts += [(b + f"attn_{k}.weight", (D, 8192), "Q5_K") for k in "qkv"] + [(b + "attn_output.weight", (8192, D), "Q5_K")]
    return Shapes("glm5-next", {"block_count": 46, "nextn_predict_layers": 1, "expert_count": 288, "expert_used_count": 8}, ts)


class Plan(unittest.TestCase):
    MACS = (16, 24, 32, 48, 64, 96, 128)

    def test_sizes(self):
        s = memory.sizes(glm())
        self.assertAlmostEqual(s["experts"], 42 * 3 * 288 * 4096 * 2048 * 110 / 256, delta=1)
        self.assertAlmostEqual(s["active"], s["experts"] * 8 / 288, delta=200)
        self.assertGreater(s["unused"], s["experts"] / 43)                                     # the MTP block
        q = memory.sizes(qwen4())
        table = 160_003_584 * 72                                                               # 128 four-bit weights a row
        self.assertAlmostEqual((q["file"] - table) / 1e9, 24.7, delta=0.3)                     # Unsloth's file, 24.72 GB
        self.assertAlmostEqual((q["rows"] - table) / 1e9, 0.35, delta=0.01)                    # the words' own table
        self.assertLess(q["always"], 3e9)
        self.assertAlmostEqual(sum(t.n for t in qwen4().tensors.values()) / 1e9, 56, delta=1)  # as published
        self.assertEqual(q["file"], sum(p.n_bytes for p in qwen4().places.values()))

    def test_every_mac_opens_both(self):
        for g in (qwen4(), qwen4(512), glm(), glm("Q4_K"), glm("IQ1_S")):
            last = None
            for gb in self.MACS:
                total = gb * 2 ** 30
                p = memory.plan(g, total, "mps")
                self.assertFalse(p["refused"])
                self.assertLess(p["budget"], 0.75 * total)                                    # room for macOS and the rest
                self.assertGreater(p["budget"], 0.4 * total)
                lo, hi = p["tokens_per_second"]
                self.assertTrue(0 < lo < hi < 100)
                self.assertIn("Estimated", p["text"])
                self.assertEqual(p["fits"], p["read_per_token"] == 0)
                self.assertLessEqual(p["read_per_token"], p["read_per_token_max"])
                if last:
                    self.assertLessEqual(p["read_per_token"], last["read_per_token"])
                    self.assertGreaterEqual(p["budget"], last["budget"])
                    self.assertGreaterEqual(hi, last["tokens_per_second"][1])
                last = p
        self.assertTrue(memory.plan(qwen4(), 48 * 2 ** 30, "mps")["fits"])
        self.assertFalse(memory.plan(qwen4(), 16 * 2 ** 30, "mps")["fits"])
        self.assertFalse(memory.plan(glm(), 128 * 2 ** 30, "mps")["fits"])

    def test_reads_follow_from_the_budget(self):
        g, total = glm(), 64 * 2 ** 30
        p, s = memory.plan(g, total, "mps"), memory.sizes(g)
        room = p["budget"] - memory.ahead(p["budget"])
        self.assertAlmostEqual(p["read_per_token"], s["active"] * (1 - (room - s["always"]) / s["experts"]), delta=1e3)
        slow = memory.plan(g, total, "mps", drive=0.5e9)
        self.assertTrue(slow["drive_measured"])
        self.assertLess(slow["tokens_per_second"][0], p["tokens_per_second"][0])
        out = memory.plan(qwen4(path="/Volumes/Stick/model.gguf"), 16 * 2 ** 30, "mps")
        self.assertIn("external drive", out["text"])

    def test_refused_only_with_nowhere_to_work(self):
        p = memory.plan(glm(), 3 * 2 ** 30, "mps")
        self.assertTrue(p["refused"])
        self.assertRegex(p["text"], r"can’t run in this Mac’s 3 GB of memory: \d\.\d GB must be in memory")
        self.assertIsNone(p["tokens_per_second"])

    def test_this_computer(self):
        with tempfile.TemporaryDirectory() as d:
            gf, _ = toy(d, big=8192)
            p = memory.plan(gf, device="cpu")
            self.assertTrue(p["fits"])
            st = S.Store(gf, "cpu")
            self.assertAlmostEqual(st.budget, p["budget"], delta=1)               # what is promised is what is done
            self.assertAlmostEqual(st._raw.limit + st._hot.limit, p["budget"] - memory.ahead(p["budget"]), delta=1)
            st.close()
            self.assertGreater(memory.measure_drive(gf, seconds=0.2), 1e6)


if __name__ == "__main__":
    unittest.main()
