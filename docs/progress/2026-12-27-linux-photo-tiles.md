# Check Photo, General and Art tiles against the Linux GPU buffer

Photo now checks both the 4× output features and the attention windows after padding. General and Art apply the GPU limit when the selected engine is Burn. CPU routes retain their previous tile size.

Web Photo status and enhancement now share the same header check. On Linux the tile cache also checks the device, inode and change time, so replacing a file while keeping its size and modification time refreshes the limit.
