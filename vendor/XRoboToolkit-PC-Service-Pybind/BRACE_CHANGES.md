# BRACE XR binding snapshot

Source: [Axellwppr/XRoboToolkit-PC-Service-Pybind](https://github.com/Axellwppr/XRoboToolkit-PC-Service-Pybind), local HEAD `a7ae949849ef335f0fa7bbef1e741c5b35e2124e`, plus the local `bindings/py_bindings.cpp` patch. MIT license retained in `LICENSE`.

The local patch preserves callback registration/clearing, frame snapshots and device filtering used by the PICO bridge. This subset includes build files, C++ bindings and headers. Native SDK binaries, built wheels and host-specific build directories are excluded. Set `PXREA_SDK_LIBRARY` to a compatible native SDK library when building.

The release uses this source as imported; build configuration embeds the native library beside the extension and resolves it with a relative runtime path. See `docs/pico.md` for setup and validation boundaries.

Trailing whitespace in the imported sources was normalized for the release.
