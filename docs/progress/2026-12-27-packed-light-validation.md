# Check packed Light models on shared GPUs

The configuration check rejects widths that would overflow the modulation table or Light’s joined projections. The shared GPU tests compare packed Full and Light tiles with their resident results, then truncate each file to check that the runner reads it again. Hardware tests that explicitly request Apple Vulkan now fail if setup falls back to a different device.
