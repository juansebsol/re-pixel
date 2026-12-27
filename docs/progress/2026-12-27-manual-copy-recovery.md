# Protect manually selected model files

Each import uses a unique temporary file. Failed replacements and cancellations discard the copy. On drives that support file locking, a retry can reclaim interrupted copies before checking free space. RePixel leaves older `.chosen` files alone because they could be original downloads.
