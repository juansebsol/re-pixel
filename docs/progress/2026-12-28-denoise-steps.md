# Keep denoise changes consistent across images

Candle and Burn now reuse blended weights only when the requested strength matches the cached strength. Moving from 100% to 99% and back restores the original output.

General checks both files’ tensor names, shapes and data types when either file changes. If the companion is malformed or incompatible, 100% still works. Lower strengths report an error until the companion is replaced or removed.

Both image and strip processing now reuse the overlap chosen when planning the pass. They still check for changed weights between tiles.
