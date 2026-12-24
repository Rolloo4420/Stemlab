# Third-party notices

StemLab itself is the work of its owner. It builds on the open-source software and models below. Each keeps its own licence;
please check the upstream projects for the full texts.

## Included in this repository
| Component | Licence | Where |
|---|---|---|
| **SCNet** model code (condensed), © 2024 starrytong and © 2024 Roman Solovyev (ZFTurbo) | MIT | `app/scnet.py` (notice in the file) |
| **Basic Pitch** ONNX model (`nmp.onnx`) © Spotify AB | Apache-2.0 | `app/models/basic_pitch/` (with `LICENSE-Apache-2.0.txt` and `NOTICE.txt`) |

## Also inside the desktop installers
The installers redistribute the packages in the table below, the Python runtime (PSF licence), the SCNet small weights
(`scnet_checkpoint_musdb18.ckpt`, see the model table), and:

| Component | Licence | Notes |
|---|---|---|
| **FFmpeg** (Mac: conda-forge LGPL build) | LGPL-2.1+ | a separate program the app runs; source at https://ffmpeg.org, build recipe at https://github.com/conda-forge/ffmpeg-feedstock |
| **FFmpeg** (Windows: the build shipped with imageio-ffmpeg) | GPL | a separate program the app runs; source and build details at https://github.com/imageio/imageio-binaries and https://ffmpeg.org |
| **pywebview** | BSD-3-Clause | the app window |
| **PyInstaller** bootloader | GPL-2.0 with an exception that allows distributing built apps | starts the app |
| **WebView2** bootstrapper (Windows installer) | Microsoft | runs only if WebView2 is missing |

## Python packages installed by `setup.bat` / `setup.command` (not redistributed here)
| Package | Licence | Used for |
|---|---|---|
| **Demucs** (Meta / Facebook Research) | MIT | fallback stem separation (`htdemucs`) |
| **audio-separator** (Nomad Karaoke) | MIT | runs the optional DrumSep and RoFormer models |
| **PyTorch** | BSD-3-Clause | neural network runtime |
| **librosa** | ISC | audio analysis |
| **FastAPI** / **Starlette** / **Pydantic** | MIT | local web server |
| **Uvicorn** | BSD-3-Clause | web server runner |
| **NumPy**, **SciPy** | BSD-3-Clause | numerics |
| **SoundFile** | BSD-3-Clause | WAV reading / writing (libsndfile, LGPL-2.1, is bundled in its wheels) |
| **ONNX Runtime** | MIT | runs Basic Pitch |
| **mido** | MIT | MIDI files |
| **imageio-ffmpeg** | BSD-2-Clause | supplies an `ffmpeg` binary (FFmpeg itself is LGPL/GPL, see ffmpeg.org/legal.html) |
| **pydub**, **einops**, **ml-collections**, **absl-py**, **rotary-embedding-torch**, **beartype**, **audioread**, **psutil**, **requests**, **PyYAML**, **tqdm**, **python-multipart** | MIT / BSD / Apache-2.0 | helpers |

## AI models downloaded on first use (not part of this repository)
| Model | Author | Licence | Downloaded from |
|---|---|---|---|
| SCNet `scnet_checkpoint_musdb18.ckpt` (42 MB) and `SCNet-large_starrytong_fixed.ckpt` (169 MB) | starrytong (SCNet), released by ZFTurbo | MIT repositories; see the release pages | `github.com/ZFTurbo/Music-Source-Separation-Training` releases `v.1.0.6` and `v1.0.9` |
| `htdemucs` (fallback only) | Meta / Facebook Research (Demucs) | MIT | `dl.fbaipublicfiles.com` (via torch hub) |
| `MDX23C-DrumSep-aufr33-jarredou.ckpt` (DrumSep, ~438 MB) | aufr33 and jarredou | see the model's release page | `github.com/nomadkaraoke/python-audio-separator` releases (`model-configs`), second choice `github.com/TRvlvr/model_repo` releases |
| `vocals_mel_band_roformer.ckpt` (~913 MB) | Kimberley Jensen (Mel-Band RoFormer, after Wang et al.) | see the model's release page | same GitHub hosts as above |

The user's own audio is processed on their own computer and is never uploaded anywhere. The only network traffic is these
one-time model downloads (and, on a Windows computer that lacks it, Microsoft's WebView2 installer).

## Design
The look of the app is original. Any third-party design reference material is deliberately **not** distributed with this repository.

## Browser version (`web/`)
`web/build.py` downloads these at pinned versions (checked against `web/vendor.lock.json`) and the built site serves them
itself. Each Python wheel is copied whole, so it carries its own licence files.

| Component | Licence | Source |
|---|---|---|
| Pyodide 314.0.8 (Python compiled to WebAssembly) | MPL-2.0 | github.com/pyodide/pyodide |
| CPython and its standard library (inside Pyodide) | PSF-2.0 | github.com/python/cpython |
| onnxruntime-web 1.31.1 | MIT, Copyright (c) Microsoft Corporation | github.com/microsoft/onnxruntime |
| librosa 1.1.0 | ISC, Copyright (c) 2013-2026 librosa development team | github.com/librosa/librosa |
| NumPy, SciPy (with OpenBLAS), joblib, lazy_loader, pooch, pycparser | BSD-3-Clause | their PyPI pages |
| decorator | BSD-2-Clause | github.com/micheles/decorator |
| SoundFile | BSD-3-Clause | github.com/bastibe/python-soundfile |
| libsndfile (inside SoundFile's wheel; with FLAC, Ogg, Vorbis, Opus: BSD) | LGPL-2.1-or-later | github.com/libsndfile/libsndfile |
| python-soxr and libsoxr | LGPL-2.1-or-later | github.com/dofuuz/python-soxr |
| LAME 3.100 compiled to WebAssembly (`vendor/lame/mp3.wasm`, a separate file; MP3 export) | LGPL-2.0-or-later (`vendor/lame/LGPL-2.0.txt`) | sourceforge.net/projects/lame/files/lame/3.100 |
| wasm-media-encoders 0.7.0 (the build of LAME and its JavaScript) | MIT, Copyright (c) arseneyr | github.com/arseneyr/wasm-media-encoders |
| mido, cffi, platformdirs | MIT | their PyPI pages |
| Basic Pitch ONNX model (`model/basic_pitch/`, with its LICENSE and NOTICE; optional "Better" notes) | Apache-2.0, Copyright Spotify AB | github.com/spotify/basic-pitch |
| msgpack | Apache-2.0 | github.com/msgpack/msgpack-python |
| packaging | Apache-2.0 or BSD-2-Clause | github.com/pypa/packaging |
| typing_extensions | PSF-2.0 | github.com/python/typing_extensions |
| SCNet small weights, converted to ONNX (`model/scnet.bin`) | released in MIT repositories (no separate weights licence) | ZFTurbo/Music-Source-Separation-Training, release `v.1.0.6` |
| SCNet large weights, converted to ONNX (`model/scnet_large.bin.*`; High quality) | released in MIT repositories (no separate weights licence) | ZFTurbo/Music-Source-Separation-Training, release `v1.0.9` |
| DrumSep weights (a Hybrid Demucs by inagoy), converted to ONNX (`model/drumsep.onnx.*`; AI drum split) | **no licence statement found** for these weights: ask the author before publishing a site that serves them | ZFTurbo's release `v1.0.5` (`model_drumsep.th`); github.com/inagoy/drumsep |
| Demucs (the model code the DrumSep export is made with; not served) | MIT, Copyright (c) Meta Platforms | github.com/facebookresearch/demucs |

The LGPL libraries are unmodified builds from the Pyodide release above, whose repository holds their build recipes, and
can be replaced by swapping the wheel in `vendor/pyodide/`.
The SCNet weights were trained on MUSDB18-HQ, a dataset offered for research use; check that suits you before publishing
a site that serves them.
In the browser version nothing is uploaded: the only network traffic is the site's own files.
