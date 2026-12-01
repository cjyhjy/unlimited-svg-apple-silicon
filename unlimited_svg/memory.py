"""macOS process physical footprint, including memory charged to GPU allocations."""

import ctypes
import os
import sys


def lifetime_footprint():
    if sys.platform != "darwin":
        return None

    # sys/resource.h rusage_info_v4: 16-byte UUID, 35 uint64 counters.
    class Usage(ctypes.Structure):
        _fields_ = [
            ("uuid", ctypes.c_uint8 * 16),
            ("before_peak", ctypes.c_uint64 * 28),
            ("lifetime_max_phys_footprint", ctypes.c_uint64),
            ("remaining", ctypes.c_uint64 * 6),
        ]

    info = Usage()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
        raise OSError("proc_pid_rusage failed")
    return info.lifetime_max_phys_footprint
