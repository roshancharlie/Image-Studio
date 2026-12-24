# Model licences

Back to the [README](../README.md).

The code is Apache 2.0. The models keep their own licences.

| Model | Used by | Licence |
|---|---|---|
| ISNet | `remove_background` (light) | Apache 2.0 |
| BiRefNet lite | `remove_background` (heavy) | MIT |
| BiRefNet lite 16-bit ([ONNX copy by onnx-community](https://huggingface.co/onnx-community/BiRefNet_lite-ONNX)) | `remove_background(half=True)` | MIT |
| RF-DETR Nano, Large | `detect` | Apache 2.0 |
| RF-DETR-Seg Nano ([ONNX copy](https://huggingface.co/PierreMarieCurie/rf-detr-onnx)) | `segment` | Apache 2.0 |
| Grounding DINO tiny ([ONNX copy by onnx-community](https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX)) | `find` | Apache 2.0 |
| YuNet | `detect_faces` | MIT |
| D-FINE nano for number plates ([by tinylens](https://huggingface.co/tinylens/license-plate-detector-small)) | `detect_plates` | Apache 2.0 |
| Freepik NSFW detector ([ONNX copy by doppeltilde](https://huggingface.co/doppeltilde/nsfw_image_detector-ONNX)) | `moderate` | MIT |
| CLIP ViT-B/32 ([ONNX copy by Xenova](https://huggingface.co/Xenova/clip-vit-base-patch32)) | `classify` (light), `find_duplicates` with `cropped=True` | MIT |
| SigLIP 2 base ([ONNX copy by onnx-community](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX)) | `classify` (heavy) | Apache 2.0 |
| PP-OCRv6 small detection and recognition, and its character list | `read_text` | Apache 2.0 |
| PP-OCRv6 medium detection and recognition | `read_text(quality="heavy")` | Apache 2.0 |
| PP-OCRv5 Devanagari recognition, and its character list | `read_text(script="devanagari")` | Apache 2.0 |
| [AdaFace](https://github.com/mk-minchul/AdaFace) IR50 WebFace4M ([our ONNX conversion](https://huggingface.co/roshanmlds/image-studio)) | `match_face` | [non-commercial research only](https://github.com/mk-minchul/AdaFace/blob/master/LICENSE) |
| Youtu ReID baseline (OpenCV Zoo) | `same_person` | Apache 2.0 |
| MI-GAN 512 Places2 pipeline | `erase` (light) | MIT |
| RealPLKSR x2, x4 ([ONNX copy by darktable](https://huggingface.co/darktable-org/upscale-realplksr-onnx)) | `upscale` | MIT |
| Big LaMa ([ONNX copy by Carve](https://huggingface.co/Carve/LaMa-ONNX)) | `erase` (heavy) | Apache 2.0 |

ISNet and BiRefNet were trained on data that includes sets licensed for non-commercial use only (DIS5K). BiRefNet's
author [considers commercial use of the weights
allowed](https://github.com/ZhengPeng7/BiRefNet#commercial-use-of-the-released-weights), and says that is not legal
advice. Check this for your own case before selling a product built on either model.

The AdaFace models (Kim, Jain and Liu, "AdaFace: Quality Adaptive Margin for Face Recognition", CVPR 2022) are free for
non-commercial research. Commercial use needs a licence from Michigan State University (msut@msu.edu). The training
data, WebFace4M, allows non-commercial research only as well. Our file is a conversion of theirs to ONNX. Youtu ReID is
labelled Apache 2.0 but was trained on Market-1501, DukeMTMC, CUHK03 and MSMT17, which are research sets; Duke withdrew
DukeMTMC in 2019 over the consent of the people filmed. Check both before using these functions in a product.

LaMa's code is Apache 2.0. Whether that also covers its weights, which were trained on Places2 (a dataset for research
and education), [has been asked but not answered](https://github.com/advimman/lama/issues/376). MI-GAN's authors
[confirmed that MIT covers their weights](https://github.com/Picsart-AI-Research/MI-GAN/issues/25).

The `video` extra installs PyAV. Its code is BSD, but its ready-made packages contain FFmpeg (LGPL) with x264 and x265,
which are GPL or paid ([details](https://github.com/PyAV-Org/PyAV/issues/2270)). `write_video` uses x264. Using them on your own server is not
distribution. If you ship a product with PyAV inside, follow the GPL for those parts, buy licences, or build PyAV
without them. This is not legal advice.
