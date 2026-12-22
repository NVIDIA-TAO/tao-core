---
name: optimize-kernel
metadata: {khai-guide: true}
description: >-
  Replace a measured expensive operation with a checked kernel or runtime plugin.
---

# Test a kernel replacement

Use the profiled graph region, original implementation and matching reference tensors.
Confirm the exact operator semantics, supported layouts, strides, shapes, precision,
accumulation rules, alignment and hardware features. Skip a mismatched pattern.

1. Define the interface, registration name, version and fallback behavior. Review the
   source or generate a minimal candidate for the target. Preserve the original path.
2. Follow `build-candidate/SKILL.md` for native code. In a separately approved job, load the
   exact published library, confirm registration and check that the graph selects it.
3. Test boundaries, odd dimensions, supported shape extremes and representative values
   against the reference on that device. Reject invalid accesses, non-finite outputs,
   mismatches or unverified dispatch. Keep compiler diagnostics and failing cases.
4. Record the source and library IDs, flags, versions and measured kernel times. Require
   full-model verification and end-to-end benchmarking before claiming improvement.
