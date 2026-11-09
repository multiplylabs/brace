#!/usr/bin/env python
"""List the serials (devIDs) of the PICO headsets currently connected to the XRoboToolkit PC service.

Pass the printed serial to scripts/teleop_pico.sh --device_serial <serial> to select a headset.

    python list_teleop_devices.py            # watch for ~5 s, print serials
    python list_teleop_devices.py --seconds 10

Requires the devID-aware xrobotoolkit_sdk binding (get_connected_device_ids); rebuild it from
XRoboToolkit-PC-Service-Pybind if the import check below fails.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import xrobotoolkit_sdk as xrt


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=5.0, help="How long to watch for devices.")
    args = p.parse_args()

    if not hasattr(xrt, "get_connected_device_ids"):
        raise SystemExit(
            "Installed xrobotoolkit_sdk has no get_connected_device_ids -- it is the old single-headset "
            "binding. Rebuild the devID-aware binding: cd XRoboToolkit-PC-Service-Pybind && python setup.py install"
        )

    xrt.init()
    print(f"Watching for connected headsets for {args.seconds:.0f}s (put both PICOs on / streaming)...")
    seen: set[str] = set()
    t_end = time.time() + args.seconds
    try:
        while time.time() < t_end:
            for dev in xrt.get_connected_device_ids():
                if dev and dev not in seen:
                    seen.add(dev)
                    print(f"  found headset serial: {dev}")
            time.sleep(0.2)
    finally:
        if hasattr(xrt, "clear_frame_callback"):
            xrt.clear_frame_callback()

    print()
    if not seen:
        print("No headsets found. Check the XRoboToolkit PC service is running and both PICOs are connected.")
        return 1
    serials = sorted(seen)
    print(f"{len(serials)} headset(s):")
    for i, s in enumerate(serials):
        print(f"  DEVICE_SERIAL_{chr(ord('A') + i)}={s}")
    return 0


if __name__ == "__main__":
    rc = main()
    # Deinit the SDK cleanly (avoids leaving a stale client session on the PC service, and avoids the
    # noisy static-teardown abort), then hard-exit.
    try:
        xrt.clear_frame_callback()
    except Exception:
        pass
    try:
        xrt.close()
    except Exception:
        pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
