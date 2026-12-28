# Refresh weights between images for every upscaler

Text, Photo Fast and both Fine detail versions now check their loaded weights before submitting tiles, even when their tile sizes stay fixed. Fine detail also checks the decoder and configuration beside the transformer. If a file changes during an image, RePixel stops the run. The next image loads the replacement.
