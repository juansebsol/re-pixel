# Check all Fine detail files before offering a version

The desktop and CLI now check the transformer, decoder and configuration before reporting a Fine detail version as ready. If Full is incomplete and Light has all three files, RePixel defaults to Light. A missing shared decoder makes both versions unavailable.
