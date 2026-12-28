# Share Apple Vulkan across GPU models

On ARM64 Linux, `REPIXEL_APPLE_VULKAN=1` now selects the same Apple GPU for the hardware check, standard Burn models and diffusion models. Compression repair previously used OpenGL on the M1 even when Fine detail used Vulkan. A 736 × 669 test tile needs a 240 MiB buffer, above the 128 MiB OpenGL limit.

Photo Fast now sizes tiles to fit the selected Vulkan storage buffer limit. Default device selection and saved CPU choices stay unchanged.

On a 16 GB M1, the installed Compression repair and GFPGAN weights produced nonuniform output at the expected size on generated inputs. Fine detail scored 48.07 dB against the publisher’s reference crop. Synthetic SRVGG, Fine detail Light and Klein tests passed on Vulkan, along with the memory reuse and Photo Fast buffer checks. Some model files and independent references were unavailable. All six `cargo xtask ci` steps passed.
