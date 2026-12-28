# Reload weights after a failed device switch

An invalid file on the second device could clear the tile limits while the first device still held the old model. RePixel now reuses a loaded model only when the connection, model and files match the cached limits. A regression test replaces the weights at the same path and compares the next tile with a fresh client's output.
