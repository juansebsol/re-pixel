# Workflow checklist

The professional upscaling workflow RePixel aims for, described in our own words, and where each part stands
(2026-11-25). ✅ done · 🟡 partial · ⬜ not started.

| Area | Item | State |
|---|---|---|
| Workspace | Native window on the Craft framework: menus, the viewport with a view bar and an image list under it, a settings column with a navigator and pinned Export, Enhance in the viewport's corner, status bar, Preferences | ✅ |
| Workspace | Open images (dialog, drag and drop, folder) | ✅ PNG, JPEG, WebP, TIFF |
| Workspace | Queue with thumbnails and per-image status | ✅ hidden while no image is open and shown when images are opened; under a divider that sets its height (kept), hidden or shown by the arrow at the start of the view bar, scrolling when the images do not fit; a table: thumbnail and name, original size, scale, output size, model, faces, status (waiting, tile count, saving, done, saved, failed) and a remove button per row |
| Workspace | Image information (size, format, depth, colour model, file size, colour handling) | ✅ |
| Viewport | Zoom, pan, fit, actual pixels, large images beyond one texture | ✅ framework canvas |
| Viewport | Original / enhanced / split / side by side | ✅ split divider dragged or moved by keyboard; side by side panes pan and zoom together; Space held shows the original in place of any comparison |
| Viewport | Quick preview of a region before the whole image | ⬜ |
| Enhancement | Model choice through the shared AI picker | 🟡 every model its own shared-client tool, chosen in the panel, the engine and the CLI; not the shared picker widget |
| Enhancement | More models and presets (photo, art, text, low quality sources), face recovery, generative restoration | 🟡 General, Photo (4xBHI DAT2 real, a transformer, for fine natural texture; Real-ESRGAN x4plus as its faster version, chosen in Preferences), Web photo, Art (Real-ESRGAN Anime v3), Text (2x Text2HD) and Fine detail (Kandinsky ImageSR 2.0, generative); face restoration (GFPGAN v1.4); no model for very low-resolution sources yet (the best candidate needs DySample upsampling) |
| Enhancement | Pictures that were enlarged before: work at their real detail | ✅ Auto measures it and shrinks first (or ½, ⅓, ¼, as is), then chained model passes to the size asked for; Fine detail, which draws its own detail, takes the picture as it is with Auto |
| Enhancement | Strength controls (denoise, sharpen, compression repair) | ✅ Denoise (the General model blended with its weak-denoise weights), Sharpen (an unsharp mask), Compression repair (a 1× model before enlarging, blended by its strength); in the panel, the engine and the CLI; each image keeps its own |
| Enhancement | Dust, hairs and scratches removed from scans | ✅ FLUX.2 [klein] 4B draws the picture without them and only those places are kept; before enlarging, or alone at the picture's own size; in the panel, the engine and the CLI |
| Enhancement | Black and white pictures colorized | ✅ the same model draws the picture in color and only its colors are taken, with a strength; before enlarging, or alone at the picture's own size; in the panel, the engine and the CLI |
| Enhancement | Settings per image | ✅ each image keeps its model, size, detail, faces and adjustments; the panel edits the selected images' (several at once); Apply to All Images; Enhance All runs each with its own |
| Workspace | Several images selected at once | ✅ a check box on each row of the image list and one in its header for every image; Shift and Cmd/Ctrl clicks; "Enhance this image" / "Enhance N images" in the viewport's corner and "Export N images" at the panel's foot act on the selection |
| Enhancement | Enhance only part of a picture (crop) | ✅ a crop frame over the original (corner brackets and edge grips, move, draw a new one; arrow keys once focused, Enter applies, Escape cancels) with thirds guides, and a crop panel in place of the settings: shape cards that show the picture cut to each shape (Free, Original, Square, Portrait, Phone, Photo, Classic, Wide, Custom) with a turn button, the shape held while dragging; the crop size and what it enlarges to; its numbers in pixels; Cancel puts back the crop from before, Apply keeps it; each image keeps its own; the output size, the job and the comparison views follow it; `image.set_crop`, `image.fit_crop`, `repixel-cli upscale --crop` and `--crop-ratio` |
| Enhancement | Rotate and mirror a picture | ✅ Rotate left and right by quarter turns, Mirror (left and right) and Flip (top and bottom) in the crop panel; each image keeps its own; the crop, the thumbnails, the view and the comparisons turn with it; Cancel puts it back; the job turns the picture before cropping; `image.orient`, `repixel-cli upscale --rotate` and `--flip`; Straighten: a slider centred on level, −45° to 45° in tenths (finer by the angle field, to a hundredth), with buttons that tilt a tenth either way, drawn live while dragging over a level grid; the picture keeps its size, enlarged just enough to fill its frame; `image.straighten` and `--straighten` |
| Enhancement | Scale factors, custom width/height, output size readout | ✅ 1, 2, 4, 6 and 8×, or Custom width or height in pixels (in proportion); exact sizes in the engine and CLI |
| Enhancement | Native AI scale vs. conventional resampling kept apart | ✅ the model makes 4×, then the result is resampled to the size asked for |
| Processing | Seamless tiles | ✅ General: exact (tiled equals whole within 0/255); Web photo: runs whole up to 768 px, blended tiles beyond (no visible seam; not measured against whole) |
| Processing | Memory budget for very large results | 🟡 saved results are released past 4 GiB (oldest first); one very large result is still held whole |
| Processing | Progress and cancellation | ✅ per tile, in the panel, the status bar and the CLI |
| Processing | GPU acceleration | 🟡 the graphics card through Burn on Apple Silicon (General: about 4 µs per source pixel end to end on an M4; Web photo: about 17 µs), shown in the status bar; registered but not measured on Windows or Linux |
| Processing | Batch over the whole queue | ✅ Enhance All (window, `enhance.run_all`, CLI), Stop All, each result saved as it is made when asked |
| Export | Format, quality, destination, never overwrite the source | ✅ PNG or JPEG with quality, name suffix, beside each original or a chosen folder, sRGB profile, never overwrites; in the export window Export opens, Preferences and the CLI |
| Export | Keep the original's file dates | ✅ modified, and created on Windows and macOS; a check box in the export window, Preferences and the CLI; off by default |
| Export | Keep the photo's information (EXIF) | ✅ date taken, camera, lens, exposure, description, author, copyright; the place only when asked; same places as above; off by default. Captions and keywords in XMP or IPTC are not kept |
| Export | TIFF, 16-bit, keeping the original colour profile | ⬜ |
| Models | Download and setup from a catalogue | 🟡 General, Web photo and the face model (terms accepted first) download from their publishers, checked by size and SHA-256; a local file still installs; no catalogue of further models yet |
| Automation | CLI over the same engine | ✅ commands, run, inspect, models status and install, upscale |
| Automation | MCP with read/write roots | ⬜ |
| Release | Installers, cross-platform builds | ⬜ |
