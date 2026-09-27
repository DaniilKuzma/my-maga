"""Soft time and memory budgets for long runs (PLAN.md, З15; --time-budget, --max-memory).

Budgets are checked before each new record, so a run stops only between records: the current record
is finished and checkpointed, and a budget can be exceeded by at most one record. A stopped run is
continued with --resume; budgets do not change results and are not part of the run fingerprint.
"""
import ctypes
import os
import time


def current_memory_mb():
    """Current resident memory of this process in MB (Windows working set, Linux VmRSS); None if unknown."""
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return counters.WorkingSetSize / 2**20
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


class Budget:
    def __init__(self, seconds=None, megabytes=None, clock=time.monotonic, memory=current_memory_mb):
        if seconds is not None and seconds <= 0:
            raise ValueError("--time-budget must be positive")
        if megabytes is not None and megabytes <= 0:
            raise ValueError("--max-memory must be positive")
        self.seconds, self.megabytes, self.clock, self.memory = seconds, megabytes, clock, memory
        self.start = clock()

    def exceeded(self):
        """Why the run must stop now, or None."""
        elapsed = self.clock() - self.start
        if self.seconds is not None and elapsed >= self.seconds:
            return {"reason": "time_budget", "limit_seconds": self.seconds, "elapsed_seconds": round(elapsed, 2)}
        if self.megabytes is not None:
            used = self.memory()
            if used is not None and used >= self.megabytes:
                return {"reason": "memory_limit", "limit_mb": self.megabytes, "memory_mb": round(used, 1),
                        "elapsed_seconds": round(elapsed, 2)}
        return None
