---
name: normalize
description: Remove blank lines and collapse whitespace in a UTF-8 text file.
---

# Normalize records

Check that the source artifact is UTF-8 text no larger than 1 MiB. Review `normalize/command.yml`.
The step writes one cleaned non-empty record per line. Check the published `cleaned` ID.
On decoding or size errors, ask for a suitable file before starting a new run.
