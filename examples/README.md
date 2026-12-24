# Examples

Short scripts to run on your own files and to change. Run them from the main folder of this repository, after
[installing the library](../README.md#install):

```
python examples/photos_to_pdf.py album.pdf first.jpg second.png
```

Without file names, each script says how to run it. An output file that already exists is replaced.

| Script | What it does | Install | Downloads once |
|---|---|---|---|
| [safe_upload.py](safe_upload.py) | Refuses files that are no photo, too large or sexual. Saves the rest under 1 MB, without GPS position or camera details | `".[cpu]"` | 173 MB |
| [hide_text.py](hide_text.py) | Blacks out lines with an e-mail address or a phone number | `".[cpu]"` | 32 MB |
| [clear_frames.py](clear_frames.py) | Saves the sharpest frame of every second of a video, except when nothing changed | `".[video]"` | nothing |
| [photos_to_pdf.py](photos_to_pdf.py) | Puts photos into one PDF, a page each | `.` | nothing |
| [count_people.py](count_people.py) | Lists who crosses the middle of a video, and maps where people were | `".[cpu,video]"` | 108 MB |
| [choose_min_score.py](choose_min_score.py) | Shows how many boxes are right and how many objects are found at each `min_score` | `".[cpu]"` | 108 MB |

## Before you rely on them

- **`hide_text.py` misses text, so look at every picture before you share it.** On 50 made-up plain screenshots with
  letters of 11 to 28 pixels it hid all 291 addresses and numbers. Of 157 written over photos, 50 stayed visible, and 2
  of 22 in letters of 8 pixels on a plain background. It also hides dates and order numbers.
- **`safe_upload.py` rates sexual content only**, not violence or hate, and
  [it makes mistakes](../docs/detection.md#moderate-sexual-content). Let a person check refused photos.
- **`count_people.py` needs a camera that stands still.** Someone hidden for long is counted as a new person.

More: [hide faces in a video](../docs/video.md#hide-faces-in-a-video),
[make a wide video vertical](../docs/video.md#make-a-wide-video-vertical),
[label photos for training](../docs/text-and-labels.md#label-images-for-training),
[search a folder by a description](../docs/detection.md#classify-images).
