# Verify the selected GPU and Photo Fast tile limit

The standard Burn tests now check for physical hardware when `REPIXEL_GPU_REQUIRED=1`. Photo Fast uses the same check, so a required Apple Vulkan test fails if startup falls back to OpenGL. The Compression repair test reads `1xDeJPG_realplksr_otf/1xDeJPG_realplksr_otf.safetensors` under the model cache.

Photo Fast uses the same pixel limit for tile planning, memory estimates and direct requests. On the M1, a synthetic Photo Fast model rejected a 363 × 363 tile with Apple Vulkan enabled. The default route rejected a 385 × 385 tile. Both processed a 32 × 32 tile. The buffer calculation has a separate test for one byte below, at and one byte above 512 MiB.
