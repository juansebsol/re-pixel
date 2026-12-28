# Reject invalid General and Art weights

General and Art reject NaN and infinity in active convolution weights, biases and PReLU slopes during import and loading. RePixel checks the primary file again when its metadata changes. A damaged replacement blocks inference until the file is repaired.
