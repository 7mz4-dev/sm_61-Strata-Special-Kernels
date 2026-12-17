#!/usr/bin/env python3
"""Headless NVML clock-offset tool for GTX 1080 Ti (sm_61). No X11 / nvidia-settings needed.

Usage (root required):
    nvidia-oc-sm61.py --gpu 0 --mem-offset 1000 --core-offset 100

Applies the memory and graphics (GPC) clock V/F offsets through NVML, then reads
them back with nvmlDeviceGet{Mem,Gpc}ClkVfOffset and exits non-zero on any error
or mismatch.
"""
import argparse
import ctypes
import sys


def nvml_check(lib, rc, what):
    if rc != 0:
        lib.nvmlErrorString.restype = ctypes.c_char_p
        msg = lib.nvmlErrorString(rc).decode(errors="replace")
        raise RuntimeError(f"{what} failed: {msg} (code {rc})")


def main():
    ap = argparse.ArgumentParser(description="Apply NVML clock V/F offsets headlessly.")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index (default 0)")
    ap.add_argument("--mem-offset", type=int, default=1000, help="memory clock offset in MHz (default 1000)")
    ap.add_argument("--core-offset", type=int, default=100, help="core clock offset in MHz (default 100)")
    args = ap.parse_args()

    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError as e:
        print(f"error: cannot load libnvidia-ml.so.1: {e}", file=sys.stderr)
        return 1

    try:
        nvml_check(lib, lib.nvmlInit_v2(), "nvmlInit")
        try:
            dev = ctypes.c_void_p()
            nvml_check(lib, lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(args.gpu), ctypes.byref(dev)),
                       f"GetHandleByIndex({args.gpu})")
            nvml_check(lib, lib.nvmlDeviceSetMemClkVfOffset(dev, ctypes.c_int(args.mem_offset)), "SetMemClkVfOffset")
            nvml_check(lib, lib.nvmlDeviceSetGpcClkVfOffset(dev, ctypes.c_int(args.core_offset)), "SetGpcClkVfOffset")

            mem, core = ctypes.c_int(), ctypes.c_int()
            nvml_check(lib, lib.nvmlDeviceGetMemClkVfOffset(dev, ctypes.byref(mem)), "GetMemClkVfOffset")
            nvml_check(lib, lib.nvmlDeviceGetGpcClkVfOffset(dev, ctypes.byref(core)), "GetGpcClkVfOffset")
            print(f"GPU {args.gpu}: mem offset {mem.value} MHz, core offset {core.value} MHz")
            if mem.value != args.mem_offset or core.value != args.core_offset:
                print(f"error: readback mismatch (wanted mem={args.mem_offset}, core={args.core_offset})",
                      file=sys.stderr)
                return 2
        finally:
            lib.nvmlShutdown()
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
