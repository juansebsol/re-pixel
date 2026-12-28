# Stop an enhancement when its device changes

RePixel checks the selected connection, provider, model and files before each tile and after the last pass. Switching between CPU and GPU while using the same weights now stops the job. Run the image again to use the new device throughout.
