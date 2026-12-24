"""Makes the two pictures in the README. The inputs are drawn here, so no photo licence is involved.

Run from the main folder of the repository: python docs/pictures/make_pictures.py
Downloads the remove_background and read_text models on first use.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import image_studio as ims

HERE = Path(__file__).parent


def font(size):
    return ImageFont.load_default(size)


def bottle():
    """A drawn bottle on a drawn table and wall."""
    noise = np.random.default_rng(0).normal(0, 5, (600, 600, 1))
    wall = np.linspace(225, 175, 600)[:, None, None] * np.array([1.0, 0.95, 0.88]) + noise
    photo = Image.fromarray(wall.clip(0, 255).astype(np.uint8))
    pen = ImageDraw.Draw(photo)
    pen.rectangle((0, 450, 600, 600), (139, 98, 66))
    for y in range(470, 600, 22):
        pen.line((0, y, 600, y + 6), (118, 80, 52), 3)
    pen.ellipse((190, 505, 420, 540), (95, 64, 42))
    pen.rounded_rectangle((215, 190, 385, 525), 45, (28, 110, 82))
    pen.rectangle((268, 105, 332, 215), (28, 110, 82))
    pen.rounded_rectangle((262, 75, 338, 120), 8, (214, 160, 40))
    pen.rectangle((215, 290, 385, 430), (244, 238, 224))
    pen.text((300, 335), "GREEN", (28, 90, 70), font(36), anchor="mm")
    pen.text((300, 385), "lime juice", (60, 60, 60), font(26), anchor="mm")
    pen.rounded_rectangle((232, 220, 248, 280), 8, (110, 180, 150))
    return photo


def receipt():
    """A drawn receipt, a little tilted on a dark desk."""
    paper = Image.new("RGBA", (400, 430), (250, 249, 244, 255))
    pen = ImageDraw.Draw(paper)
    pen.text((200, 40), "CORNER SHOP", (30, 30, 30), font(34), anchor="mm")
    pen.text((200, 82), "12 March  14:05", (60, 60, 60), font(22), anchor="mm")
    rows = [("Bread", "2.40"), ("Milk 1 L", "1.15"), ("Apples", "3.20"), ("Coffee beans", "8.90")]
    for y, (name, price) in zip(range(140, 340, 44), rows):
        pen.text((35, y), name, (30, 30, 30), font(26), anchor="lm")
        pen.text((365, y), price, (30, 30, 30), font(26), anchor="rm")
    pen.line((35, 312, 365, 312), (90, 90, 90), 2)
    pen.text((35, 345), "TOTAL", (30, 30, 30), font(32), anchor="lm")
    pen.text((365, 345), "15.65", (30, 30, 30), font(32), anchor="rm")
    pen.text((200, 400), "Thank you", (60, 60, 60), font(22), anchor="mm")
    turned = paper.rotate(2, Image.Resampling.BICUBIC, expand=True)
    desk = Image.new("RGB", (460, 500), (70, 76, 86))
    desk.paste(turned, ((460 - turned.width) // 2, (500 - turned.height) // 2), turned)
    return desk


def sheet(panels, width, height):
    """The panels side by side on white, each with its caption below."""
    page = Image.new("RGB", (width, height), "white")
    pen = ImageDraw.Draw(page)
    gap = (width - sum(picture.width for picture, _ in panels)) // (len(panels) + 1)
    x = gap
    for picture, caption in panels:
        page.paste(picture, (x, (height - 40 - picture.height) // 2))
        pen.text((x + picture.width / 2, height - 22), caption, (40, 40, 40), font(20), anchor="mm")
        x += picture.width + gap
    return page


def product_picture():
    photo = bottle()
    cut = ims.remove_background(photo)
    ads = ims.make_ad(cut, background="#f2c14e", text="FRESH LIME", sizes={"square": (600, 600), "story": (338, 600)})
    squares = Image.new("RGB", (24, 24), "white")
    ImageDraw.Draw(squares).rectangle((0, 0, 11, 11), (215, 215, 215))
    ImageDraw.Draw(squares).rectangle((12, 12, 23, 23), (215, 215, 215))
    board = Image.new("RGB", (600, 600))
    for x in range(0, 600, 24):
        for y in range(0, 600, 24):
            board.paste(squares, (x, y))
    board.paste(cut, (0, 0), cut)
    panels = [
        (photo.resize((300, 300)), "1. drawn input"),
        (board.resize((300, 300)), "2. remove_background"),
        (ads["square"].resize((300, 300)), "3. make_ad, square"),
        (ads["story"].resize((169, 300)), "story"),
    ]
    sheet(panels, 1180, 370).save(HERE / "product.jpg", quality=88)


def text_picture():
    photo = receipt()
    found = ims.read_text(photo)
    marked = photo.copy()
    pen = ImageDraw.Draw(marked)
    for box in found.boxes:
        pen.polygon([tuple(point) for point in box.tolist()], outline=(230, 40, 120), width=3)
    listing = Image.new("RGB", (420, 500), (245, 245, 245))
    ImageDraw.Draw(listing).multiline_text((24, 24), "\n".join(found.texts), (20, 20, 20), font(22), spacing=6)
    sheet([(marked, "read_text: lines found in a drawn receipt"), (listing, "found.texts")], 960, 560).save(
        HERE / "text.jpg", quality=88
    )


if __name__ == "__main__":
    product_picture()
    text_picture()
