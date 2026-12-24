# Install and GPU

Back to the [README](../README.md).

## Install

Needs Python 3.11 or newer. From a clone of this repository:

```
pip install ".[cpu]"
```

Without a clone, pip can install straight from GitHub (needs git). Put the extras in the same brackets:

```
pip install "image-studio[cpu] @ git+https://github.com/roshancharlie/Image-Studio"
```

`pip install .` is enough for the edit and quality functions. Extras:

- `cpu`: onnxruntime, for everything that uses a model.
- `gpu`: onnxruntime-gpu with CUDA and cuDNN, for NVIDIA cards. Install `cpu` or `gpu`, never both.
- `video`: PyAV, for reading and writing video.

This also installs the `image-studio` command, see [Command line](command-line.md).

### NVIDIA GPU

```
pip uninstall -y onnxruntime
pip install ".[gpu]"
```

- Needs an NVIDIA driver for CUDA 13 (version 580 or newer; `nvidia-smi` shows it). CUDA and cuDNN come with the
  package as pip wheels, so nothing else has to be installed.
- The first line removes the CPU runtime if it is there: the two overwrite each other's files and the GPU then
  silently goes unused.
- Models then run on the GPU on their own. When a card is found but cannot be used, the first model call logs a warning
  that says why and how to fix it.
- All models share one GPU memory pool, kept until the program ends.
- On an RTX 5050 laptop card (8 GB, Windows 11) results matched the CPU's (pixels within 5 grey levels, the same boxes,
  labels and text) and repeat calls were faster: classify 30 to 40 times, moderate, erase, upscale and read_text 8 to 15
  times, remove_background (light) and detect (heavy) 3 to 4 times. detect_faces and same_person are tiny and gain
  little.
- Heavy background removal fills an 8 GB card: 2.3 s a photo, and up to 8 s once other models are loaded too (CPU:
  6 s). Its `half=True` option takes 0.34 s with the same masks; see
  [Remove a background](images.md#remove-a-background).

## Models and inputs

Models download on first use to `~/.cache/image-studio`, are checked against a fixed SHA-256, and work offline after
that.

Every function takes a path, encoded bytes, a PIL image, or a uint8 RGB numpy array. OpenCV arrays are BGR: flip them
first with `array[..., ::-1]`. Functions that return an image return a PIL image. All examples use
`import image_studio as ims`.

### Models that need a Hugging Face login

`match_face` uses a research-only model, so its download asks you to accept the terms first. Once per computer:

1. Sign in to Hugging Face and accept the terms on the [model page](https://huggingface.co/roshanmlds/image-studio).
2. Create a read token in your [token settings](https://huggingface.co/settings/tokens).
3. Run `hf auth login`, or set the token as the environment variable `HF_TOKEN`.

The token is sent to huggingface.co only, and only when a download asks for it. All other models need no account.

## Develop

```
pip install -e ".[cpu,dev]"
pre-commit install
pytest
```

The tests need no network and no model files. `pre-commit install` checks the layout and code with ruff before each
commit.
