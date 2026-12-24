"""Put photos into one PDF, a page each: python examples/photos_to_pdf.py album.pdf first.jpg second.png"""

import sys

import image_studio as ims

if len(sys.argv) < 3 or not sys.argv[1].lower().endswith(".pdf"):  # or a forgotten name would overwrite a photo
    sys.exit(__doc__)
target, *photos = sys.argv[1:]

pages = []
for photo in photos:
    page = ims.load(ims.encode(photo, "jpeg"))  # upright, and white where it was transparent
    page.thumbnail((2000, 2000))
    pages.append(page)

pages[0].save(target, save_all=True, append_images=pages[1:], resolution=200)  # 2000 pixels become 10 inches
print(f"Saved {target} with {len(pages)} pages")
