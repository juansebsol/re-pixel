# Keep one upscaler throughout an image

The desktop and CLI refuse model installs and downloads while enhancements are pending. The upscaler checks its selected weights before each tile and after the final pass. If another process changes the file, the job stops without returning an image.

General and Art read the output width from the last convolution. A converted checkpoint stays in a temporary directory until its scale and tile size pass validation. Web Photo uses the same overlap rule at import, during readiness checks and when planning tiles.

On an M1, a synthetic image took three tiles under OpenGL and two under Vulkan. An attempted reinstall between tiles left the result unchanged. An external replacement stopped the run on both backends. A retry used the replacement throughout. The tests also covered the 79-, 80- and 81-pixel overlap boundaries and 2×, 4× and 8× General weights.
