---
name: build-candidate
description: >-
  Build an engine or native library for the verified device, profile and shape range.
---

# Build on the target

Use the selected graph, dependencies, shape profiles, precision policy, target image and
device identity. Check toolchain versions, available memory and required plugin registrations.
Review generated source and dependencies before approval.

1. Build for the actual deployment target and profile. Keep outputs and caches separate
   by device, architecture, runtime, graph, flags and plugin hashes. Use a compatible cache
   only after validating its identity.
2. Capture the compiler command, versions, warnings, fallback layers, bindings and build
   costs. Publish the engine or library and a build report under declared relative paths.
3. Load the built artifact in an approved job on the target. Check required registrations,
   input bindings and supported shape limits. Continue with `verify/SKILL.md`.
4. For a missing dependency, unsupported operation or failed build, report the exact blocker.
   Never deploy an unchecked binary or silently switch target or runtime.
