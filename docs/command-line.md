# Command line

`image-studio` runs the most used functions on one photo, a whole folder or a video, without writing Python. Back to the
[README](../README.md). `image-studio COMMAND --help` lists the options.

```
image-studio blur photos safe --faces --plates
image-studio blur photos safe --objects person,car --style solid
image-studio blur crowds safe --objects person --sliced
image-studio blur photos safe --find "helmet,number plate"
image-studio blur video.mp4 safe.mp4 --faces
image-studio check photos
image-studio convert iphone-exports jpegs --to jpg --max-bytes 500000
image-studio remove-background photos cutouts
image-studio remove-background shoe.jpg shoe-white.jpg --background white --quality heavy
image-studio erase street.jpg empty.png --objects person
image-studio upscale small.jpg large.png --scale 4
image-studio reframe wide.mp4 tall.mp4 --size 1080x1920
```

- The input is a file or a folder. For a folder, the output is a folder too, with the same subfolders and names. Photos
  that must be transparent, and formats such as BMP and TIFF, are saved as PNG. `reframe` and `blur` also take one
  video.
- Originals are never replaced. Results that exist are skipped, so a stopped run can be started again; `--overwrite`
  replaces them. `reframe` stops with an error when its result exists. After changing an option, use
  `--overwrite` or a new folder, or you keep the old results.
- A photo that fails, such as a damaged one, is reported and the others go on. The exit code is 0 when all went well, 1
  when a photo failed or a file is missing, and 2 when an option is wrong.
- **`blur` misses some faces and plates.** It prints how many it hid in each photo and saves the photo also when that is
  0. Check the results before you publish them.
- **`blur` on a video** (.mp4, .mov, .mkv, .m4v, .avi, .webm, .3gp, .mts, .wmv or .mpg) takes the same options and saves
  .mp4, .mov or .mkv. **A face that is never found, such as a small or turned one, stays visible: watch the result
  before you publish it.** Each frame also hides what was found in the 5 frames before and after, and faces need less
  certainty than in photos; see [Hide faces in a video](video.md#hide-faces-in-a-video). The sound is kept, saved again
  as stereo AAC, so voices and names can still be heard. The file's other data, such as the GPS place, is not copied.
  The video is read twice; `--find` takes about 2.5 s per name and frame, so over an hour per name for a minute of
  video.
- Videos in a folder are left out: they are not hidden and not copied. Give each video by itself.
- `--sliced` finds small `--objects` in large photos, such as people far away. It is much slower and marks more wrong
  things. See [Detect](detection.md#detect-objects-and-faces).
- `--find` takes any English name, also outside the 80 classes. It takes about 2.5 s per name and photo, and goes by
  the main word, so check the results. See [Detect](detection.md#detect-objects-and-faces).
- `convert` saves a photo or a folder as jpg, png, webp or avif, into an output folder, also for one photo. The photo
  is turned upright and its GPS position, camera details and comments are removed. `--quality` is 1 to 100, normally 85;
  `--max-bytes` lowers it until the file fits and never resizes. PNG has no quality to lower, so there a photo over the
  limit fails. In JPEG, see-through parts become white. Only the first frame of an animation is kept. Two photos that
  would get one name, such as a.jpg and a.png, stop the run before it starts: rename one. HEIC photos cannot be read
  and are reported as failed.
- `check` lists photos that may need a look, such as blurry ones, copies and damaged files. It changes nothing, and the
  exit code is 0 also when it lists some. See [Check quality](images.md#check-quality).
- Needs the `cpu` or `gpu` extra, and `video` for videos. `check` and `convert` need neither. See [Install](install.md).
