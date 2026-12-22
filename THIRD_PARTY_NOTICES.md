# Third-party notices

StemLab itself is the work of its owner. It builds on the open-source software and models below. Each keeps its own licence;
please check the upstream projects for the full texts.

## Included in this repository
| Component | Licence | Where |
|---|---|---|
| **SCNet** model code (condensed), © 2024 starrytong and © 2024 Roman Solovyev (ZFTurbo) | MIT | `app/scnet.py` (notice in the file) |
| **Basic Pitch** ONNX model (`nmp.onnx`) © Spotify AB | Apache-2.0 | `app/models/basic_pitch/` (with `LICENSE-Apache-2.0.txt` and `NOTICE.txt`) |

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
one-time model downloads.

## Design
The look of the app is original. Any third-party design reference material is deliberately **not** distributed with this repository.
