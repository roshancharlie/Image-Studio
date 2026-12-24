# Changelog

## 0.1.0

The first release. Plain Python functions for photos and videos, built on NumPy, Pillow and ONNX Runtime. Models
download on first use and keep
[their own licences](https://github.com/roshancharlie/Image-Studio/blob/main/docs/licences.md): some are not free for
commercial use.

- **Images:** load and save with a file size limit, adjust, trim, watermark, remove backgrounds, erase objects, upscale
  2x or 4x, make ads.
- **Quality:** check a folder for blurry, dark, damaged and copied photos.
- **Detection and people:** detect and outline objects, find faces and number plates, find anything by its English name,
  blur, pixelate or black out, match faces (research only) and whole people, rate sexual content, classify images.
- **Text:** read printed text, also in Devanagari script.
- **Video:** hide faces in a video, make a wide video vertical, track objects, count line crossings and time in zones,
  draw heatmaps, estimate speed and area, check that the camera has not moved.
- **Training labels:** label a folder automatically, check, compare, draw and split labels, read and write COCO and YOLO
  files.
- **Command line:** `image-studio` for blur, check, convert, remove-background, erase, upscale and reframe.
- **GPU:** optional `gpu` extra for NVIDIA cards.

This replaces the earlier background removal script.
