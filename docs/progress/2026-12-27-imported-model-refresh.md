# Refresh installed upscalers and validate Web Photo imports

Reinstalling an upscaler releases its loaded network. Web Photo checks for a 4× model before replacing the installed copy. The header reader and loader now check the same required tensor names, shapes and data types.

On Linux, General and Art use the installed network’s feature width for GPU tiles. The GPU runner also checks the loaded network and uses the feature width in its memory estimate. CPU tile limits stay the same.

On an M1, the OpenGL and Vulkan tests changed the final bias in a synthetic 4× model and verified that the next tile changed in the same session. A rejected 2× import left the file and output unchanged. The tests also covered a missing bias and a 128-channel General model.
