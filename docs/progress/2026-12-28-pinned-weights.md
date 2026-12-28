# Catch weight changes while planning a tile

Two sets of weights can share the same provider, connection and model IDs. RePixel checks the selected files before each tile and stops if the shared settings file changes during planning. This prevents a brief switch from mixing tiles from different models in one image.
