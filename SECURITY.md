# Security

This experimental alpha is intended for use on a trusted workstation. The server binds to loopback and has no authentication or user isolation. Anyone with access can submit or cancel GPU work, access images, read prompts and change shared gallery data. Do not expose it directly to the internet.

Keep model and output directories private. Treat weights, verification receipts, imported layouts and reference images as trusted inputs. Checkpoint hashes verify the pinned files. They do not establish licensing rights. Back up the entire output tree while the server is stopped. Removing an image in Studio retains the original render on disk.

Report sensitive issues privately to the maintainer using GitHub private vulnerability reporting if available. Otherwise open an issue asking for a private contact channel without including exploit details, logs, credentials or private images.
