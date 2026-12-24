"""Where each model comes from, how to download and load it once, and how to feed it an image."""

import ctypes
import hashlib
import importlib.metadata
import logging
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

CACHE = Path.home() / ".cache" / "image-studio"

_RELEASE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0"
_RF_DETR = "https://huggingface.co/PierreMarieCurie/rf-detr-onnx/resolve/94f91976449c187be38e649863e3dadecc312437"
_OPENCV_ZOO = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/26cc381e4d2594bb9f47a26eb8fd96c94a13660d/models"
)

_CLIP = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523"
_GROUNDING_DINO = (
    "https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX/resolve/ff690b0a8050566c290287545bd059350f3e9096"
)
_SIGLIP = (
    "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/"
    "dedd1e35000301332db9d8d769b3c0f9d5af72ad"
)
_PLKSR = "https://huggingface.co/darktable-org/upscale-realplksr-onnx/resolve/0bb636eeeed5fffd256571c3cc440d9fdf62467e"

# The checksum pins the exact file.
MODELS = {
    "isnet": {
        "url": f"{_RELEASE}/isnet-general-use.onnx",
        "sha256": "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
        "licence": "Apache-2.0",
    },
    "birefnet-lite": {
        "url": f"{_RELEASE}/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        "sha256": "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
        "licence": "MIT",
    },
    "birefnet-lite-fp16": {  # the same model as birefnet-lite, whose 32-bit file is in this repo too (same sha256)
        "url": "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/"
        "de15b22ba131738a16dff04aab8bdf8dc32e3ac1/onnx/model_fp16.onnx",
        "sha256": "d39b897ceb16ae654c1731f3dba0cf9b368d9cae74b5a57459b455cc8bfec402",
        "licence": "MIT",
    },
    "rf-detr-nano": {
        "url": f"{_RF_DETR}/rf-detr-nano.onnx",
        "sha256": "3fcbba0f68bad4939fdf1c38f432783b95691e2869af3be369780aa5be67abb2",
        "licence": "Apache-2.0",
    },
    "rf-detr-large": {
        "url": f"{_RF_DETR}/rf-detr-large-2026.onnx",
        "sha256": "a6ed7ddbec25bf448f72fe545b32c3c133ad6972fc4c106156b58522ffa83a9a",
        "licence": "Apache-2.0",
    },
    # Its larger versions gave hardly better outlines (IoU 0.82 instead of 0.81 on COCO) and take 2 to 3 times as long.
    "rf-detr-seg-nano": {
        "url": f"{_RF_DETR}/rf-detr-seg-nano.onnx",
        "sha256": "8d4ee9744d56cbdfe0de410bd248bbc95362c8709926c079e4ff44645f78df6e",
        "licence": "Apache-2.0",
    },
    # Grounding DINO tiny, 8-bit.
    "grounding-dino": {
        "url": f"{_GROUNDING_DINO}/onnx/model_int8.onnx",
        "sha256": "3bff430de583461ab3c1e8b99b19508f4fb238bf0fea0cde2c45f840a0082a26",
        "licence": "Apache-2.0",
    },
    "grounding-dino-words": {
        "url": f"{_GROUNDING_DINO}/vocab.txt",
        "sha256": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        "licence": "Apache-2.0",
    },
    # The 8-bit copy is half the size, but was up to 0.3 less sure about nude pictures.
    "nsfw": {
        "url": (
            "https://huggingface.co/doppeltilde/nsfw_image_detector-ONNX/resolve/"
            "ee48dc9aac238b7496f5e5f41a5a726022e249ed/onnx/model_fp16.onnx"
        ),
        "sha256": "6c6e08cca7d0d4202ee05fb5750d8912833f9504050eb0437edfc0ad0aa74b56",
        "licence": "MIT",  # of Freepik/nsfw_image_detector, which this file was converted from
    },
    "ppocr-det": {
        "url": (
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/"
            "28fe5895c24fd108c19eb3e8479f4ab385fbfc62/inference.onnx"
        ),
        "sha256": "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
        "licence": "Apache-2.0",
    },
    "ppocr-rec": {
        "url": (
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/"
            "b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.onnx"
        ),
        "sha256": "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
        "licence": "Apache-2.0",
    },
    "ppocr-det-medium": {
        "url": (
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx/resolve/"
            "61323801669c338b7891481ec7bac61ce31b576a/inference.onnx"
        ),
        "sha256": "eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1",
        "licence": "Apache-2.0",
    },
    "ppocr-rec-medium": {
        "url": (
            "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/"
            "50c7eacafc52fa7bcf4194e8cd08e46f8558504b/inference.onnx"
        ),
        "sha256": "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba",
        "licence": "Apache-2.0",
    },
    # No PP-OCRv6 model reads Devanagari; this is the newest that does.
    "ppocr-rec-devanagari": {
        "url": (
            "https://huggingface.co/PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_onnx/resolve/"
            "251aec19e36739540d35e2cc943f6aa7503b98e5/inference.onnx"
        ),
        "sha256": "cb789212ce96c69d3e74728ae4309d179281d68cb3945d0616b67cafab41c986",
        "licence": "Apache-2.0",
    },
    # Light classifier: OpenAI CLIP ViT-B/32 in two parts, 16-bit.
    "clip-image": {
        "url": f"{_CLIP}/onnx/vision_model_fp16.onnx",
        "sha256": "35c4e0fb0aeee527dcde1693520b214a34424a786babd530f35366bad5844efd",
        "licence": "MIT",
    },
    "clip-text": {
        "url": f"{_CLIP}/onnx/text_model_fp16.onnx",
        "sha256": "df587ffbf248bf20d44fa6e16adc5ebc27ead691860e5333dbdaab5fd6bf3f6e",
        "licence": "MIT",
    },
    "clip-merges": {
        "url": f"{_CLIP}/merges.txt",
        "sha256": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
        "licence": "MIT",
    },
    # Heavy classifier: Google SigLIP 2 base, 16-bit.
    "siglip-image": {
        "url": f"{_SIGLIP}/onnx/vision_model_fp16.onnx",
        "sha256": "a1959f7bd3993a607e48839f6d01e25b876fe76afda301b028b78eef68aabd95",
        "licence": "Apache-2.0",
    },
    "siglip-text": {
        "url": f"{_SIGLIP}/onnx/text_model_fp16.onnx",
        "sha256": "711da56ada0a4aa11c7dd3320df741081a3cae4f0ae1b5e5c6d5b294738d0eb0",
        "licence": "Apache-2.0",
    },
    "siglip-tokenizer": {
        "url": f"{_SIGLIP}/tokenizer.json",
        "sha256": "cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
        "licence": "Apache-2.0",
    },
    "plksr-x2": {
        "url": f"{_PLKSR}/onnx/model_x2.onnx",
        "sha256": "d7abb65092f3808d3aa255ffdab42b1d672883915d90adbdd321204168b9f293",
        "licence": "MIT",
    },
    "plksr-x4": {
        "url": f"{_PLKSR}/onnx/model_x4.onnx",
        "sha256": "8ce692652494e2e5c31e1f7c7ab61eb084e9a450cde727a374f5d6746cfe054b",
        "licence": "MIT",
    },
    "migan": {
        "url": "https://huggingface.co/andraniksargsyan/migan/resolve/406830d0fa60666da0071c342ad2fbc8f30c5c64/"
        "migan_pipeline_v2.onnx",
        "sha256": "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b",
        "licence": "MIT",
    },
    "lama": {
        "url": "https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx",
        "sha256": "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
        "licence": "Apache-2.0",
    },
    "adaface": {
        "url": "https://huggingface.co/roshanmlds/image-studio/resolve/"
        "acb4590c1818c7c76831081460de388ebcd8654c/adaface_ir50_webface4m.onnx",
        "sha256": "e7bdd024abf2e868d22a079cc75d753083ee8f829c7c452ed3823e7306a8bcba",
        "licence": "non-commercial research only",
    },
    "youtu-reid": {
        "url": f"{_OPENCV_ZOO}/person_reid_youtureid/person_reid_youtu_2021nov.onnx",
        "sha256": "0579683334d4b9440221606dcb461656dd0dc64143b18f48faedaced9b4f580d",
        "licence": "Apache-2.0",
    },
    "plates": {  # D-FINE nano, trained on Open Images photos; the 45 MB sibling found fewer plates outside that set
        "url": "https://huggingface.co/tinylens/license-plate-detector-small/resolve/"
        "1b6f82f3be16c1fa1214576807721202275357e7/onnx/model.onnx",
        "sha256": "c30c931be34b0ac05ef02595030b6a5a2877a8adecb7c062a703457e2145a2f0",
        "licence": "Apache-2.0",
    },
    "yunet": {
        "url": f"{_OPENCV_ZOO}/face_detection_yunet/face_detection_yunet_2026may.onnx",
        "sha256": "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
        "licence": "MIT",
    },
}


def fetch(name: str) -> Path:
    """Return the local model or tokenizer file, downloading it on first use."""
    model = MODELS[name]
    path = CACHE / f"{name}-{model['sha256'][:8]}{Path(urllib.parse.urlsplit(model['url']).path).suffix}"
    if path.exists():
        return path

    log.warning("Downloading %s to %s (first use only)", name, CACHE)
    limits = f"Warning: the licence of {name} is {model['licence']}." if "research" in model["licence"] else ""
    if limits:
        log.warning(limits)
    CACHE.mkdir(parents=True, exist_ok=True)
    # Work on a private file and rename it when verified, so nobody ever loads a partial model.
    handle, partial = tempfile.mkstemp(dir=CACHE, suffix=".tmp")
    os.close(handle)
    leftover = path.with_suffix(".part")
    if leftover.exists():
        os.replace(leftover, partial)
    try:
        with open(partial, "a+b") as file:
            _download(model["url"], file, limits)
            file.seek(0)
            digest = hashlib.file_digest(file, "sha256").hexdigest()
    except BaseException:
        os.replace(partial, leftover)  # the next call continues from here
        raise
    if digest != model["sha256"]:
        os.unlink(partial)
        raise OSError(f"The download of {name} is corrupt. Try again.")
    os.replace(partial, path)
    return path


def _download(url: str, file, limits: str = "") -> None:
    """Write `url` to `file`, resuming after dropped connections. Gives up after 5 tries without progress.

    `limits` is a warning about the licence, for the error when a login is needed.
    """
    stalled, token = 0, None
    while True:
        start = file.tell()
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"})
        if token:
            request.add_unredirected_header("Authorization", f"Bearer {token}")  # never sent on to the file server
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:  # the server ignored Range and is sending the whole file
                    file.seek(0)
                    file.truncate()
                total = file.tell() + response.length
                shutil.copyfileobj(response, file)
            if file.tell() == total:
                return
            error = OSError(f"connection closed at {file.tell()} of {total} bytes")
        except urllib.error.HTTPError as refused:
            if refused.code == 416 and start:  # nothing left to send: the file was already complete
                return
            # Hugging Face answers 401 for deleted models too; only this header says that a login would help.
            locked = refused.headers.get("X-Error-Code") == "GatedRepo"
            if not locked or urllib.parse.urlsplit(url).hostname != "huggingface.co":
                raise
            if token or not (token := _hugging_face_token()):
                page = url.split("/resolve/")[0]
                raise PermissionError(
                    f"This model needs a Hugging Face account. Accept its terms at {page}, create a read token at "
                    f"https://huggingface.co/settings/tokens, and set it as HF_TOKEN or run: hf auth login. {limits}"
                ) from None
            continue
        except (OSError, HTTPException) as caught:
            error = caught
        stalled = 0 if file.tell() > start else stalled + 1
        if stalled == 5:
            raise OSError(f"Could not download {url}: {error}") from error
        time.sleep(2**stalled)


def _hugging_face_token() -> str | None:
    """The user's token, from where Hugging Face's own tools keep it."""
    if token := os.environ.get("HF_TOKEN", "").strip():
        return token
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    try:
        return Path(home, "token").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


@lru_cache(maxsize=None)
def session(name: str, device: str = "auto"):
    """Load a model once per process: on the GPU when it can be used ("auto"), or on the CPU ("cpu")."""
    try:
        import onnxruntime
    except ImportError:
        raise ImportError(
            'Models need a runtime: pip install onnxruntime, or for an NVIDIA GPU "onnxruntime-gpu[cuda,cudnn]".'
        ) from None
    available = onnxruntime.get_available_providers()
    options = onnxruntime.SessionOptions()
    providers = ["CPUExecutionProvider"]
    if device != "cpu" and "CUDAExecutionProvider" in available and _share_gpu_memory(onnxruntime):
        providers.insert(0, "CUDAExecutionProvider")
        options.add_session_config_entry("session.use_env_allocators", "1")
    options.log_severity_level = 3  # errors only: some exported models warn about unused weights on every load
    options.enable_cpu_mem_arena = False  # BiRefNet lite: 6.6 GB peak instead of 12.5, and memory is given back
    # Idle threads of one model would slow the next: detect + detect_faces take 0.17 s instead of 0.9.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    net = onnxruntime.InferenceSession(fetch(name), options, providers=providers)
    if device != "cpu" and net.get_providers()[0] != "CUDAExecutionProvider":  # what it got, not what was built in
        _explain_unused_gpu("CUDAExecutionProvider" in available)
    return net


@lru_cache(maxsize=None)
def _share_gpu_memory(onnxruntime) -> bool:
    """Start CUDA with one memory pool for all models (each kept its own, and 8 GB ran out); False if CUDA fails."""
    onnxruntime.preload_dlls()  # the pip CUDA and cuDNN wheels are not on the DLL path; without it: CPU
    arena, default = onnxruntime.OrtAllocatorType.ORT_ARENA_ALLOCATOR, onnxruntime.OrtMemType.DEFAULT
    where = onnxruntime.OrtMemoryInfo("Cuda", arena, 0, default)
    try:
        onnxruntime.create_and_register_allocator_v2(
            "CUDAExecutionProvider",
            where,
            {},
            onnxruntime.OrtArenaCfg({"arena_extend_strategy": 1}),  # 1: exact sizes
        )
        return True
    except RuntimeError as error:
        log.error("CUDA could not start: %s", error)
        return False


@lru_cache(maxsize=None)
def _explain_unused_gpu(gpu_runtime: bool) -> None:
    """Say once, with the fix, why an NVIDIA card in this computer is not used."""
    if not _nvidia_gpu():
        return
    if _installed("onnxruntime") and _installed("onnxruntime-gpu"):
        why = "onnxruntime and onnxruntime-gpu are both installed and overwrite each other's files"
        fix = 'pip uninstall -y onnxruntime onnxruntime-gpu, then pip install "onnxruntime-gpu[cuda,cudnn]"'
    elif not gpu_runtime:
        why = "the CPU-only onnxruntime is installed"
        fix = 'pip uninstall -y onnxruntime, then pip install "onnxruntime-gpu[cuda,cudnn]"'
    else:
        why = "CUDA could not start (see the error above)"
        fix = 'update the NVIDIA driver, or pip install --force-reinstall "onnxruntime-gpu[cuda,cudnn]"'
    log.warning("An NVIDIA GPU was found but models run on the CPU: %s. To use the GPU: %s.", why, fix)


def _nvidia_gpu() -> bool:
    """Whether the NVIDIA driver reports a card. Asks the driver itself, so it works without CUDA installed."""
    driver = {"win32": "nvcuda.dll", "linux": "libcuda.so.1"}.get(sys.platform)
    if driver is None:
        return False
    try:
        cuda, count = ctypes.CDLL(driver), ctypes.c_int()
        return cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except (OSError, AttributeError):
        return False


def _installed(package: str) -> bool:
    try:
        importlib.metadata.version(package)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


# The average colour and spread of the photos a model was trained with.
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


def run(net, image: Image.Image, normalize: tuple = IMAGENET, size: tuple | None = None) -> list[np.ndarray]:
    """Resize an RGB image to the model's input size, normalize it by (mean, spread), and return the outputs.

    Give `size` (height, width) for models that do not state it.
    """
    model_input = net.get_inputs()[0]
    height, width = size or model_input.shape[2:]
    pixels = np.asarray(image.resize((width, height), Image.Resampling.BILINEAR), np.float32) / 255
    mean, spread = np.array(normalize, np.float32)
    return net.run(None, {model_input.name: ((pixels - mean) / spread).transpose(2, 0, 1)[None]})


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Turn raw model scores into probabilities."""
    return 1 / (1 + np.exp(-logits))


def softmax(logits: np.ndarray) -> np.ndarray:
    """Turn raw scores of classes that exclude each other into probabilities that add up to 1."""
    powers = np.exp(logits - logits.max())
    return powers / powers.sum()
