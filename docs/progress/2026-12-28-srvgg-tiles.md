# Size General and Art tiles from the imported network

The planner counts convolution layers to keep enough pixels around each tile. Candle also limits tiles by the widest layer and estimates memory from the loaded dimensions. RePixel checks that at least one device can fit the margins and a usable tile before installing the model.
