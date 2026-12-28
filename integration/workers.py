"""Number of simulator worker processes that fit in memory (Python 3.8, Windows or Linux).

Every worker loads TensorFlow and TUM's VSE networks and commits about 1 GB. 28 workers once fitted on this PC; with
other programs open they no longer do, and Windows then fails to load TensorFlow in some workers ("The paging file is
too small for this operation to complete"), which kills the whole run. `--jobs 0` (the default of the race scripts)
asks this module: as many workers as the free commit memory allows, at most `cap` and the number of CPUs.
"""
import os

GB_PER_WORKER = 1.1     # measured: about 0.97 GB committed per evaluate_pit_network.py worker
RESERVE_GB = 2.0        # left free for the parent process and everything else


def free_commit_gb() -> float:
    """Memory that new processes can still commit: RAM plus page file left (Windows), or available RAM."""
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.ullAvailPageFile / 2 ** 30
    with open("/proc/meminfo") as stream:
        info = {line.split(":")[0]: int(line.split()[1]) for line in stream}
    return info.get("MemAvailable", info["MemFree"]) / 2 ** 20


def worker_count(requested: int, cap: int = 28) -> int:
    """`requested` workers if > 0 (the caller's choice), otherwise as many as fit in memory (at least 1)."""
    if requested > 0:
        return requested
    fits = int((free_commit_gb() - RESERVE_GB) / GB_PER_WORKER)
    return max(1, min(cap, os.cpu_count() or 1, fits))
