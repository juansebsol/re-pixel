# Fine detail regression tests

The VAE and Klein unit tests now fail if a required Apple Vulkan run falls back to another device. A separate test checks the packed row size at the overflow boundary without allocating a tensor.
