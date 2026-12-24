# Images

All examples use `import image_studio as ims`.
See [what a function accepts](install.md#models-and-inputs). Back to the [README](../README.md).

## Load, edit and save

`ims.load(image)`
Returns an upright PIL image (EXIF rotation applied). Use Pillow's own methods for resize, crop and rotate.

```python
photo = ims.load("photo.jpg")
photo = photo.resize((800, 600)).rotate(90, expand=True)
```

HEIC photos, the usual iPhone format, cannot be opened: the error says so, also when the file has another extension.
Save them as JPEG first, or `pip install pillow-heif` and call `pillow_heif.register_heif_opener()` before `ims.load`.
That package's code is BSD-3-Clause, but its ready-made wheels are GPLv2. Do not use the older `pi-heif`: it is
discontinued with a known security hole. We have not tried either one here.

`ims.save(image, path, quality=85, max_bytes=None)`
Writes the image in the format of the file extension. GPS, camera details and comments are removed. Colours are
converted to sRGB. Transparent images get a white background when the format is JPEG.

```python
ims.save("photo.png", "photo.webp", quality=80)
```

`ims.encode(image, format, quality=85, max_bytes=None) -> bytes`
The same as `save`, but returns the bytes. `format` is "jpeg", "png", "webp", "avif" and so on.

```python
data = ims.encode("photo.jpg", "avif")
```

`max_bytes` keeps a file under an upload limit. JPEG, WebP and AVIF get the highest quality, up to `quality`, that
fits:

```python
ims.save("photo.jpg", "upload.jpg", max_bytes=200_000)
```

- The picture is never resized, and quality does not go below 10. If it is still too large you get a `ValueError`, and
  an existing file stays as it was. PNG and other formats are saved only if they fit as they are.
- On 70 photos of 0.3 megapixels, every file fitted in 50 KB. In 20 KB, 10 were refused in WebP, 3 in JPEG and none in
  AVIF.
- Size does not always grow with quality, so the result can be up to 2 quality steps below the best one that fits.
  In JPEG it is typically 3 and sometimes over 10: the search uses a quicker way to encode that gives larger files.
- It encodes up to 9 times. For 12 megapixels that took 0.6 s in JPEG, 9 s in AVIF and 16 s in WebP on a laptop.

JPEG files are progressive: the same pixels in about 6% fewer bytes. For 12 megapixels that takes about 0.3 s.

`ims.adjust(image, brightness=1, contrast=1, saturation=1, sharpness=1)`
1 keeps a property as it is, 0 removes it, 2 doubles it.

```python
ims.adjust("photo.jpg", brightness=1.1, saturation=0.8).save("out.jpg")
```

`ims.trim(image, tolerance=20) -> Image`
Cuts off a border of one colour, or a transparent one, down to what is inside it. `tolerance` is how far, of 255, the
border may differ from its colour. The picture comes back whole if its four corners differ by more than that, so a
border on some sides only stays. A transparent border goes in any case.

```python
ims.trim("scan.png").save("trimmed.png")
```

A lower `tolerance` keeps faint shadows and pale products, but can leave a few pixels of blur from JPEG. A photo of
something on a plain background is cut to that thing as well.

`ims.watermark(image, text=None, logo=None, position="bottom-right", opacity=0.5, size=0.3, font=None)`
Puts text or a logo on the image. Give exactly one of `text` and `logo`. `position` is "top-left", "top-right",
"center", "bottom-left" or "bottom-right". `size` is the largest share of the width and height the mark may take. The
built-in font has Latin letters only: pass a .ttf file as `font` for other scripts.

```python
ims.watermark("photo.jpg", text="(c) Me", opacity=0.5).save("marked.jpg")
ims.watermark("photo.jpg", logo="logo.png", position="top-left", size=0.2).save("marked.jpg")
```

Only `save` and `encode` promise a file without metadata. `load(...).save(...)` is plain Pillow and can keep some.
16-bit images become 8-bit, and only the first frame of an animation is used.

Very large pictures: `load` refuses more than 178,956,970 pixels before it reads them, with
`PIL.Image.DecompressionBombError` (not an `OSError`). That also refuses 200-megapixel phone photos. Above half that
many, Pillow only warns: a 100-megapixel photo opens, and took 770 MB of memory to load. These are Pillow's limits;
`PIL.Image.MAX_IMAGE_PIXELS` sets them. For uploads, [safe_upload.py](../examples/safe_upload.py) has a stricter one.

## Remove a background

`ims.remove_background(image, background=None, quality="light", device="auto", half=False)`
Cuts out the subject. Returns RGBA, or RGB on top of `background` (a colour name or tuple) when you give one. `quality`
is "light" (ISNet, 179 MB) or "heavy" (BiRefNet lite, 224 MB). Heavy has cleaner edges, is slower, and needs about 6 GB
of free memory.

```python
ims.remove_background("photo.jpg").save("cutout.png")
ims.remove_background("photo.jpg", background="white", quality="heavy").save("on-white.jpg")
ims.remove_background("photo.jpg", quality="heavy", half=True)  # on a GPU: same cutout, much faster
```

- Fully transparent pixels no longer hold the background's colours. Parts the model left partly visible can still be
  made out by brightening them, also on a plain colour, so do not rely on a cutout to hide a private background.
  Cutouts saved with versions from before 24 December 2026 hold the whole background: make them again.
- `device`: "auto" uses the GPU when it can, "cpu" never does. Use "cpu" to keep the GPU free for other work.
- `half=True` (heavy only) uses a 16-bit copy of the same model (115 MB). On an 8 GB RTX 5050 laptop card it took 0.34 s
  a photo instead of 2.3 s and used 1.7 GB less GPU memory. On 44 photos its masks matched the full model's (median
  overlap 99.94%, worst 99.24%). On the CPU it is no faster (6.5 s), so it only helps on a GPU.

To centre a product on white, 85% of a square picture:

```python
from PIL import Image, ImageOps

item = ims.trim(ims.remove_background("mug.jpg"))
item = ImageOps.contain(item, (850, 850))        # also enlarges a small one, which looks soft
photo = Image.new("RGB", (1000, 1000), "white")
photo.paste(item, ((1000 - item.width) // 2, (1000 - item.height) // 2), item)
photo.save("product.png")
```

The background is exactly (255, 255, 255). The cutout is 850 pixels on its longer side, but the product can look smaller:
`remove_background` sometimes leaves pale remains of the scene around it, and they count. So check the result.

## Erase objects

`ims.erase(image, mask, quality="light", grow=4) -> Image`
Removes what `mask` covers and fills the gap from its surroundings. `mask` is an image of the same size; every pixel
that is not black is removed. The mask is widened by `grow` pixels, because whatever is left of an object bleeds into
the fill. [`segment`](detection.md#detect-objects-and-faces) makes a mask from the outline of an object.
Each separate area is filled in its own crop, and pixels outside the mask do not change. `quality` is "light" (MI-GAN,
28 MB) or "heavy" (LaMa, 208 MB). Heavy leaves fewer marks. On a laptop CPU, removing a person from a 1920x1080 photo
takes about 0.6 s light and 2.3 s heavy.

```python
from PIL import Image, ImageDraw

photo = ims.load("street.jpg")
mask = Image.new("L", photo.size)
for box in ims.detect(photo, "person").boxes:
    ImageDraw.Draw(mask).rectangle(box.tolist(), fill=255)
ims.erase(photo, mask, quality="heavy").save("empty-street.jpg")
```

- Small and medium holes on backgrounds such as walls, sky, grass and roads fill well. A large hole across an object,
  such as half a car, comes back blurred: neither model can invent the missing half.
- Shadows and reflections are not part of a detected box; add them to the mask to remove them too.

## Upscale

`ims.upscale(image, scale=2) -> Image`
Makes an image 2 or 4 times larger with RealPLKSR (30 MB per scale), which draws fine detail where resizing would blur.
Large images are done in overlapping tiles that are blended, so no seams show.

```python
ims.upscale("small.jpg", scale=4).save("large.png")
```

- On crops of real photos shrunk to half size, x2 came back closer to the original than bicubic resizing (32.9 against
  31.1 dB PSNR). At x4 it is much sharper than bicubic, but invents texture: leaves and grass in a small, compressed
  photo can look painted.
- The model shifts colours a little, so `upscale` brings each area back to the colours of the photo. On photos shrunk by
  us this came closer to the original by 0.9 dB at x2 (8 photos) and 0.4 dB at x4 (12 photos), and by 0.5 and 0.3 dB on
  JPEGs of quality 60. It costs 2 to 4% of the finest detail, at most 8% in one photo.
- It is slow on a CPU: the image is processed in pieces of 512x512 pixels at x2 (about 10 s each on a laptop CPU) or
  256x256 at x4 (about 2 s each). A 640x480 photo takes about 20 s at x2 and 13 s at x4. The result is held in memory
  as 32-bit numbers, so x4 of a 12-megapixel photo needs about 3 GB.

## Make ads

`ims.make_ad(product, background="white", logo=None, text=None, sizes=ims.ads.SIZES, font=None, shadow=True) -> dict`
Lays out the real product, a logo and a text in each ad size, and returns `{name: RGB image}`. Nothing is redrawn: a
product photo without transparency is cut out with `remove_background`, a transparent one is used as it is. The default
sizes are square 1080x1080, portrait 1080x1350, story 1080x1920 and landscape 1200x628; pass your own as
`{"name": (width, height)}`.

```python
ads = ims.make_ad("bottle.jpg", "beach.jpg", logo="logo.png", text="SUMMER SALE\n50% OFF")
for name, ad in ads.items():
    ims.save(ad, f"ad-{name}.jpg")
```

- `background` is a colour ("white", "#1e3c78", (30, 60, 120)) or an image. An image is cropped to each size where it
  keeps the most of what `detect` and `detect_faces` find, or around its centre when they find nothing. On 150 COCO
  photos this kept the largest object whole in 73% of square crops (centre crop: 51%) and 52% of story crops (25%).
  Cropping towards edges and texture, as some tools do, did worse than the centre.
- The logo goes top left, the product in the middle with a soft shadow (`shadow=False` leaves it out). Each line of
  text is 8% of the height, or less when it is wide. Everything stays 5% of the shorter side away from the edges.
- On ads wider than 3:2, such as a 970x250 billboard or a 728x90 banner, the product takes the left 45% when that
  shows it larger, and the logo and text share the column beside it at up to the full height. A wide product such as
  a car on a 1200x628 ad stays stacked, because side by side would shrink it. Sizes down to 50 pixels work (320x50);
  text smaller than 10 pixels a line is refused.
- 9:16 sizes keep the logo, product and text out of the top 14%, the bottom 35% and 6% at each side, where Instagram
  and Facebook draw their buttons (Meta's Ads Guide for Stories and Reels).
- The text goes as low and as centred as it stays readable, in black or white, never over the product or the logo. It
  is readable when, behind each letter, under 10% of the pixels have less than 3:1 contrast with it. On 152 photos that
  rule never let through text that OCR could not read back. The usual rule, the contrast with the average colour, let
  through 3% unreadable. Where no place passes, the text gets a half-dark box behind it (at least 4:1 contrast).
- The logo gets a plate (light behind a dark logo, dark behind a light one) where, behind any letter-sized part of
  it, 10% of its pixels are close in colour to the background. On 150 photos that caught 23 of 28 logos OCR could not
  read, and left 82% of logos without a plate. Colour, not brightness, decides this: red and blue logos stayed readable
  where a brightness rule would have put a plate behind 85% of them.
- The built-in font covers Latin letters only: pass a .ttf file as `font` for other scripts. Hindi, Arabic and other
  scripts whose letters join need Pillow's text shaping (raqm). Where Pillow cannot load it, `make_ad` and `watermark`
  refuse such text instead of drawing the letters in the wrong order. On Windows, raqm needs `fribidi-0.dll`.

## Check quality

`ims.check_folder(folder) -> dict[str, list[str]]`
Lists the photos in a folder and its subfolders that may need a look, each with its problems. Photos without problems
are left out, and nothing is changed or deleted.

```python
for name, problems in ims.check_folder("photos").items():
    print(name, problems)                  # beach.jpg ['blurry', 'copy of beach-large.jpg']
```

| Problem | Meaning |
|---|---|
| `blurry` | `sharpness` below 30; not judged in dark or bright photos |
| `dark` | average brightness below 0.2 |
| `bright` | no dark parts at all: washed out |
| `narrow` | one side more than 3 times the other |
| `small`, `large` | over 10 times fewer or more pixels than the middle photo of the folder |
| `copy of ...` | looks the same as a photo with as many or more pixels |
| `unreadable: ...` | cannot be opened, with the reason |

- **It is a list to look at, not to delete.** Of 350 real photos it called 9 blurry; about 6 were. The others were
  sharp but plain, such as a sign. Night photos count as dark.
- On 180 photos that we changed on purpose it found all dark and washed-out ones and 9 of 10 blurry ones, but only about
  7 of 10 overexposed ones: those often keep some black, as product photos on white do.
- It checked 350 photos of mostly 1 megapixel in 13 to 35 s on a laptop CPU.

`ims.sharpness(image) -> float`
Higher is sharper. There is no universal limit: compare photos of the same kind, and pick a limit from your own. A plain
wall scores low even in perfect focus. Measured at 1024 pixels on the long side at most.

```python
ims.sharpness("photo.jpg")                 # 487.4
```

`ims.exposure(image) -> Exposure(brightness, dark, bright)`
All three are from 0 to 1: the average brightness, the share of nearly black pixels, and the share of nearly white
pixels. These are numbers, not a verdict: a night scene is dark on purpose.

```python
ims.exposure("photo.jpg")                  # Exposure(brightness=0.44, dark=0.0, bright=0.04)
```

`ims.find_duplicates(images, max_distance=6, turned=False, cropped=False) -> list[list[int]]`
Groups the positions of images that look the same, also after resizing, recompression and small colour changes.
`turned=True` also finds copies that are mirrored, upside down or on their side.
`max_distance` is how many of 64 fingerprint bits may differ.

```python
ims.find_duplicates(["a.jpg", "b.jpg", "c.jpg"])    # [[0, 1]]
```

`cropped=True` also finds photos that are cut out of a larger one, but not if they are mirrored or turned as well. Each
group then starts with the photo that holds the others, so that is the one to keep.

- On 175 photos and their crops it found 161 of the crops that kept 60% of the photo, 164 at 80% and 154 at 40%, and
  joined no two different photos. Without it, 0 to 5 were found.
- **For photos, not for screenshots or forms.** Windows of one program with little text in them were joined in up to 92
  of 135 pairs. Pages that differ in one number are joined too, and so are most copies with a very small change.
  Look at the groups before you delete anything.
- Crops of very plain pictures, such as a clear sky, are not found.
- It needs the CLIP model that `classify` uses, takes about 0.2 s a photo on a laptop CPU, and about 0.3 MB of memory
  for each one.
