# Automation

## CLI (available)

`repixel-cli` runs the desktop app's engine without a window. It never starts the interface.

```bash
repixel-cli commands                 # the command registry
repixel-cli --json commands
repixel-cli models status            # can AI upscaling run, and why not
repixel-cli inspect photo.jpg scan.tif  # size, format, depth, colour model, file size from the headers
repixel-cli --json run '{"command":"file.open_folder","args":{"path":"./photos"}}' '{"command":"image.list"}'
repixel-cli --json run '{"command":"enhance.set_scale","args":{"request":{"kind":"width","width":8192}}}' '{"command":"image.list"}'
repixel-cli models install realesr-general-x4v3.pth   # make a weights file the upscale model
repixel-cli upscale photo.jpg                          # 4×, written as photo-repixel.png beside it
repixel-cli upscale --width 6000 --format jpeg --quality 90 --out ./big *.png
repixel-cli upscale --keep-file-date photo.jpg         # the result gets the original's file dates, not today's
repixel-cli upscale --keep-photo-info photo.jpg        # the result keeps the photo's EXIF, without the place (--keep-location adds it)
repixel-cli upscale --model web-photo --detail auto photo.jpg   # the web-photo model, at the picture's real detail
repixel-cli models install 4xNomosWebPhoto_RealPLKSR.safetensors  # install the web-photo model (needs a graphics card)
repixel-cli models download general                   # download the General model from its publisher and install it
repixel-cli models download web-photo                 # the same for the web-photo model (needs a graphics card)
repixel-cli models terms faces                        # what the face model downloads, from where, on what terms
repixel-cli models download faces --accept-terms      # download and install it (refused without --accept-terms)
repixel-cli upscale --faces --face-strength 80 photo.jpg   # enlarge, then restore faces at 80%
repixel-cli upscale --sharpen 40 photo.jpg                 # enlarge, then sharpen by 40%
repixel-cli models download photo                         # the photo model (a transformer; fur, foliage, landscapes; needs a graphics card)
repixel-cli models download photo-faster                  # its faster version (Real-ESRGAN x4plus; about twice as fast, softer)
repixel-cli upscale --model photo --photo-version faster dog.jpg   # run Photo with the faster version
repixel-cli upscale --model photo dog.jpg                 # enlarge with it: the most detail, slower
repixel-cli models download art                           # the art model (drawings, anime, cartoons)
repixel-cli upscale --model art drawing.png               # enlarge with it
repixel-cli models download fine-detail                   # the fine-detail model (8.1 GB fetched, 4.2 GB kept; a Mac with 16 GB)
repixel-cli models download fine-detail-light             # its light version (4.2 GB fetched, 2.2 GB kept; a PC with 8 GB, a Mac with 16 GB)
repixel-cli upscale --model fine-detail --fine-detail-version light photo.jpg   # run Fine detail with the light version
repixel-cli models install-files general FILE FILE        # install a model from files downloaded in a browser (a failed download lists them)
repixel-cli models folder                                 # where models download and install to, and models used from another folder
repixel-cli models folder "/Volumes/Big/AI models"        # models go there from now on (shared with the other Craft apps)
repixel-cli models folder --default                       # back to the default folder
repixel-cli upscale --model fine-detail --creativity 2 photo.jpg   # draw new detail, gently; prints what it will take first
repixel-cli upscale --denoise 40 --repair-compression 70 photo.jpg   # keep more grain; repair JPEG first
repixel-cli upscale --dust only scan.png                # remove dust and scratches and change nothing else
repixel-cli upscale --colorize only old-photo.jpg       # colorize a black and white picture and change nothing else
repixel-cli upscale --crop 400,300,1280,720 photo.jpg   # enlarge only the 1280 × 720 part whose top-left is at 400, 300
repixel-cli upscale --crop-ratio 16:9 photo.jpg         # enlarge only the largest centred 16:9 part
repixel-cli upscale --rotate 90 --flip horizontal photo.jpg   # mirror, then turn a quarter clockwise, then enlarge
repixel-cli upscale --straighten -2.5 photo.jpg         # level a tilted horizon: 2.5° anticlockwise, same size
repixel-cli --json run '{"command":"file.open","args":{"paths":["photo.jpg"]}}' '{"command":"image.set_crop","args":{"region":{"x":400,"y":300,"width":1280,"height":720}}}' '{"command":"enhance.output_size"}'
repixel-cli --json run '{"command":"file.open","args":{"paths":["photo.jpg"]}}' '{"command":"image.fit_crop","args":{"ratio":{"width":1,"height":1}}}' '{"command":"image.list"}'
repixel-cli --json run '{"command":"file.open","args":{"paths":["photo.jpg"]}}' '{"command":"image.orient","args":{"by":{"turns":3}}}' '{"command":"enhance.output_size"}'
repixel-cli --json run '{"command":"file.open","args":{"paths":["photo.jpg"]}}' '{"command":"image.straighten","args":{"degrees":1.25}}' '{"command":"image.list"}'
repixel-cli --json run '{"command":"file.open","args":{"paths":["photo.jpg"]}}' '{"command":"enhance.run"}' '{"command":"export.run"}'
repixel-cli --json run '{"command":"file.open_folder","args":{"path":"./photos"}}' \
  '{"command":"enhance.run_all","args":{"save":{"spec":{"format":{"format":"jpeg","quality":90},"suffix":"-4x"},"folder":"./out"}}}'
```

- `run` executes engine commands in their JSON form, in order, in one session, stopping at the first failure. Every
  background job a command causes (`enhance.run`, `enhance.run_all`, `export.run`, and the saves an enhancement
  queues when it finishes) is waited for, with progress on standard error, and reported with its final state
  (`{"result":"jobs",…}`) before the next command runs; any that failed or stopped makes the exit code 1.
- `upscale` opens the files, then enhances and exports each in turn. An export never replaces a file: an existing
  name gets a number. Reports carry file names, never folders.
- `--json` prints one JSON object per command (`{"result": …}`, or `{"result":"error","message":…}`).
- `--ai-store FILE` uses an isolated shared AI store instead of the standard per-OS one.
- Exit codes: 0 success, 1 a command was refused or failed, 2 invalid arguments.

Images open in PNG, JPEG, WebP and TIFF (first page). `file.open` fails as a whole if any file cannot be
opened (exit code 1, the file named, never its path); `file.open_folder` opens the supported images directly in
the folder and lists the others as `skipped`. The `batch`, `devices` and `benchmark` subcommands of the roadmap are
added with the code that runs them.

Engine commands for enhancement settings:
- `enhance.set_model` (`{"model":"general"}`, `photo`, `web_photo`, `art`, `text` or `fine_detail`): which model
  enhancements use. `fine_detail` is a generative model that draws new detail at 1×, 2× or 4× (the smallest that
  reaches the size asked for, chained beyond 4×); the slowest by far, about 40 s a 1024-px tile on an M4, on a Mac
  with 16 GB. Results report the native `scale` it ran at and, for it, the `creativity`;
- `enhance.set_creativity` (`{"level":4}`, 0 to 8): how much new detail `fine_detail` draws, 0 closest to the picture
  (for text and faces). Until it is set, an image's `creativity` is `null` and each version runs at its own level: 4 for the
  full one, 6 for the light one. Other models ignore it;
- `enhance.estimate`: what enlarging the selected image would take: the model, its native `scale`, `passes` and
  `tiles`, and, where a tile's time is known, `seconds_per_tile` (`measured` in this session, or else a typical
  figure: the fine-detail model's on an M4), `setup_seconds` for preparing the model the first time it runs after
  the app starts, and the whole run's `seconds`. The estimate does not read the picture's pixels, so a picture whose
  real detail is measured (`auto`) is counted at the shrink that makes the most work (a shrink can add a pass and
  tiles); its run may make less. The fine-detail model takes such a picture as it is, so its estimate is the run's;
- `enhance.set_detail` (`{"detail":{"mode":"auto"}}`, `{"mode":"full"}`, or `{"mode":"shrink","factor":2}` with a
  factor of 2 to 4): whether the picture is shrunk to its real detail before the model runs. Auto measures it,
  except for the fine-detail model, which draws detail of its own and takes the picture as it is (a shrink would
  have it redraw its own drawing in a second pass); a shrink asked for applies to every model. Results report
  `detail` (the shrink used, 1 for none) and `passes` (model passes run);
- every `enhance.set_*` command changes the **selected image's** settings and those the next image opened starts
  with (only those with nothing selected); other images keep their own. `image.list` and `image.inspect` report each
  image's `settings`; `enhance.run_all` runs each image with its own;
- `enhance.apply_to_all`: every open image gets the selected image's settings;
- `image.select_many` (`{"ids":[1,3],"lead":3}`): selects several images; the lead is the one shown and edited.
  `image.select` selects one. Setting changes apply to every selected image; `image.list` reports `selection`;
- `enhance.run_selection` (`{"save":{…}}`, optional): enlarges every selected image with its own settings, again when
  it has a result, leaving images being enlarged to finish; `export.run_selection` (`{"spec":…,"folder":…}`) writes
  the result of every selected image that has one;
- `enhance.set_sharpen` (`{"amount":30}`, 0 to 100 percent): how much the enlarged picture is sharpened (an unsharp
  mask), before any faces are put back. 0 by default;
- `enhance.set_denoise` (`{"amount":50}`, 0 to 100 percent): the General model's denoise strength, its weights blended
  with its weak-denoise sibling's (100, the default, is the model as published; lower keeps grain). Needs the
  denoise weights, which `models.download` of `general` fetches; other models ignore it;
- `enhance.set_compression` (`{"amount":60}`, 0 to 100 percent): JPEG repair before enlarging, by the compression
  repair model at 1×, blended with the original by the amount. 0 (off) by default; with it on, runs are refused
  until the repair model can run;
- `enhance.set_dust` (`{"dust":"first"}`, `"only"` or `"off"`, the default): `first` removes dust, hairs and scratches
  before anything else runs; `only` removes them and changes nothing else, so the picture keeps its size and the model,
  size, faces and adjustments are not used. Refused at the run until its model can run. Results report `dust_pixels`
  (how many pixels changed), and `enhance.estimate` adds `dust` (`tiles`, and `seconds_per_tile` once measured);
- `enhance.set_colorize` (`{"colorize":"first"}`, `"only"` or `"off"`, the default): `first` colorizes a black and white
  picture before it is enlarged, after its dust is removed; `only` keeps its size, and the model, size, faces and
  adjustments are not used. When this or `enhance.set_dust` is `only` nothing is enlarged, and both run when both are
  on. The picture's light and alpha stay as they are; colors it has are replaced. It needs the dust model, and is refused
  at the run until that can run. The colors are a guess: results report `color_strength` (the strength used), so that a
  program can say so. `enhance.estimate` adds `colorize` (`seconds` once measured);
- `enhance.set_color_strength` (`{"amount":75}`, the default; 0 to 100 percent of what the model draws);
- `enhance.set_faces` (`{"faces":{"restore":true,"strength":80}}`, strength 0 to 100 percent): whether faces are
  restored after enlarging. Off by default. With it on, `enhance.run` and `enhance.run_all` are refused (with the
  reason) until the face model can run; results report `faces` (how many were restored);
- `enhance.set_scale`.

`repixel-cli upscale` takes the same as `--model general|photo|web-photo|art|text|fine-detail`, `--creativity 0-8` (by
default 4 with the full version of Fine detail and 6 with the light one), `--fine-detail-version full|light` (the one installed by default), `--detail auto|full|2|3|4` (Auto by default), `--faces` and `--face-strength 0-100` (80 by default), `--dust off|first|only`, `--colorize off|first|only` and
`--color-strength 0-100` (75 by default). Before each picture that `fine-detail` enlarges, or that is cleaned or colorized, it
prints the estimate.

Engine commands for enhancement:
- `enhance.run` (`id` optional, the selected image otherwise; `save` optional, `{"spec": …, "folder": …}`, writes
  the result as `export.run` would as soon as it is made);
- `enhance.run_all` (every image without a result, or all with `"again": true`; `save` as above);
- `job.cancel`, `job.cancel_all`, `job.list` (a running enhancement whose tiles' time is known, measured in the
  session or typical for `fine_detail`, carries `seconds_left`);
- `export.run` (`id`, `spec` and `folder` optional; refused with a reason when the result was released). A `spec` is
  `{"format":{"format":"png"},"suffix":"-repixel","keep_file_date":false,"photo_info":"none"}` here and wherever a
  result is saved; `format` and `suffix` go together, and the other two may be left out. With `keep_file_date` the file
  gets the original's modified date, and its created date on Windows and macOS (Linux lets no program set one).
  `photo_info` is `none`, `without_location` (the EXIF: when it was taken, camera, lens, exposure, description, author
  and copyright) or `with_location` (the GPS position too). What cannot be kept does not fail the export: the finished
  job says so in its `warnings`;
- `models.install` (a `.pth` is the General model, a RealPLKSR `.safetensors` the web-photo model, the published
  `GFPGANv1.4.pth` with `face_detection_yunet_2023mar.onnx` beside it the face model; the result says which), and
  `models.status`, which reports each model (`upscale`, `web_photo`, `faces`) and where it runs
  (`"devices": "Metal GPU"`);
- `models.recover_imports` (`{"model":"fine_detail"}`) removes abandoned temporary copies in the model's folder.
  The desktop runs it before opening the download dialog. Checking terms leaves these files alone.
  Recovery skips active copies and files already gone. It reports a missing drive immediately. If a copy cannot be
  removed, recovery checks the remaining copies before reporting the first error. Installation logs cleanup failures
  and checks the space left on the drive.
- `models.terms` (`{"model":"general"}`, `photo`, `photo_fast`, `web_photo`, `art`, `text`, `fine_detail`,
  `compression`, `dust` or `faces`): each file the download fetches, its size, site and terms, and whether the terms
  must be accepted (`{"result":"terms","files":[…],"bytes":…}`). For `fine_detail` and `dust` it adds `needs`: the free
  disk the install needs while it converts (`disk`), what is free (`disk_free`) on the disk of the models folder
  (`folder`), the memory it needs (`memory`)
  and this computer's (`memory_here`), why it cannot be installed here when it cannot (`refusal`, which the download
  is refused with), and a tile's typical time on an Apple M4 with the preparing its first run adds
  (`seconds_per_tile`, `setup_seconds`). For every model it gives `facts`, what the model is: `name`,
  `maker`, `parameters`, its `decoder` (`name`, `maker`, `parameters`), the `precision` RePixel keeps its weights in
  and the `published_precision` it converts them from, its `method`, `scales` and what its publisher says of its
  `training` data, each where known. The panel shows them in a window before the download (the facts on its Model
  details tab), and `repixel-cli models terms` prints them first;
- `models.set_photo_version` (`{"version":"detailed"}` or `"faster"`): which model Photo runs for every image, as
  Preferences' Photo model sets it; an image keeps Photo as its choice, and the version is fixed when an enhancement
  is queued;
- `models.set_fine_detail_version` (`{"version":"full"}` or `"light"`): which model Fine detail runs for every image; an image
  keeps Fine detail as its choice, and the version is fixed when an enhancement is queued. Installing a version chooses it.
  At start it is the full one where it is installed and the computer has the memory for it, or else the light one where that
  is installed; with neither, the one for the computer's memory. `models.terms` for `fine_detail` and `fine_detail_light` says
  in `needs` whether it is that one (`recommended`) and whether the computer has too little memory for it
  (`short_of_memory`);
- `models.status` (`dust` is for removing dust and for colorizing): `{"models":{"general":…,"photo":…,"photo_fast":…,"web_photo":…,"art":…,"text":…},"faces":…,"denoise":true|false,"compression":…,"dust":…}`,
  each an availability (`"status":"ready"` with the model and devices, or `"unavailable"` with the reason);
- `models.download` (the same models; the face model with `{"model":"faces","accept_terms":true}`):
  downloads a model from its publishers as a background job (`"kind":"download"`, named after the model, progress in
  KiB, no image), checks each file's size and SHA-256, converts and installs it. The face model's download is refused
  without `accept_terms`; the upscale models have no terms to accept. A download of a model already under way is
  returned instead of a second one. The job's `output` is the model's name when it is installed. Downloads go into
  the models folder (`models.folder`); a download is refused at once while a chosen folder is missing, and while the
  model is installed and in use from another folder, so it is never kept twice. When the files do not all arrive, the
  failed job carries a `problem`: the `reason` (`site_not_found`, `redirected`, `blocked`, `no_answer`, `not_trusted`,
  `proxy`, `interrupted` or `not_served`), the `site`, and the `files` still to come, each with its name, size, site and
  `address`;
- `models.install_files` (`{"model":"general","paths":["/Users/me/Downloads/realesr-general-x4v3.pth"]}`, with
  `accept_terms` for the face model): installs a model from files downloaded in a browser, as a job of the same kind
  and with the same checks as its download. A file is recognised by its size and SHA-256, whatever it is called, and
  copied into the models folder. When files are missing the job fails with a `problem` whose `reason` is `wrong_file` or
  `file_missing` and whose `files` are those still needed; the ones found are kept, so only the rest are given next.
  Refused while the same model is downloading;
- `models.folder`: where models download and install to:
  `{"result":"models_folder","folder":…,"default":…,"chosen":true|false,"missing":true|false,"elsewhere":[{"model":"Fine detail","folder":…,"bytes":…}]}`.
  `chosen` is false for the default folder (the one the shared AI layer suggests); `missing` says a chosen folder
  is not there now (its drive not connected), and downloads and installs wait for it; `elsewhere` lists the models
  RePixel runs from another folder, where they stay;
- `models.set_folder` (`{"path":"/Volumes/Big/AI models"}`, a full path): models download and install there from now
  on. The folder is made when it is not there and must take a file. The choice is kept in the shared AI store, so
  the other Craft apps and the launcher use the same folder. Models already installed are never moved, copied or
  deleted: they keep working from where they are. `models.reset_folder` goes back to the default folder. Both
  report what `models.folder` does, and both are refused while a download is running.

Their events are `job_changed`, `result_ready`, `result_released` and `models_changed`.

Background work runs one job at a time, saves before enlargements, so a batch saving each result never holds more
than one unsaved result per image in flight. A session keeps up to 4 GiB of results; past that it releases saved
results, oldest first (never the selected image's, never an unsaved one). A released result keeps its facts
(`result.saved_as`, `result.in_memory: false`); enhance the image again to compare or export it.

## MCP (not available)

`repixel-cli mcp --automation-read-root <dir> --automation-write-root <dir>` is planned for Phase 6 over
craft-mcp-server. It will refuse to start without both roots and refuse any path outside them after
canonicalisation, symlinks included. Registration with the shared `craft-ai-mcp` gateway is the launcher's job,
by the user's consent; RePixel will not write the launcher's app list itself.
