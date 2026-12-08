"""
Lightweight hardware & process telemetry sampler for local LLM benchmarks.

Captures during each prompt run (~0.5s cadence, zero external dependencies):
- System-wide CPU % (baseline, min, max, avg) via Win32 ``GetSystemTimes`` (or ``/proc/stat``)
- Ollama runner + parent process CPU % (min, max, avg) and process I/O bytes
- System physical RAM usage (baseline, min, max, avg, peak GB, delta MB)
- Physical SSD background read/write bytes and peak/avg MB/s via ``IOCTL_DISK_PERFORMANCE``
  (or ``/proc/diskstats`` on Linux)
- Adaptive compute memory classification (dGPU VRAM vs CPU System RAM)
"""

from __future__ import annotations

import asyncio
import ctypes
import ctypes.wintypes as wt
import os
import platform
import re
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

TickCallback = Callable[[Dict[str, Any]], Awaitable[None] | None]

_DGPU_PATTERNS = re.compile(
    r"nvidia|geforce|rtx|gtx|quadro|tesla|radeon\s*(?:rx|pro|vii|instinct)|arc\s*(?:a\d|b\d|pro)",
    re.IGNORECASE,
)
_IGPU_PATTERNS = re.compile(
    r"intel.*(?:iris|uhd|hd\s*graphics)|microsoft\s+basic|radeon\(tm\)\s+graphics",
    re.IGNORECASE,
)


def classify_gpus(gpus: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Classify detected GPUs into discrete (dGPU) vs integrated (iGPU)."""
    dgpu_names: List[str] = []
    igpu_names: List[str] = []
    dgpu_vram_bytes = 0

    for gpu in gpus or []:
        name = str(gpu.get("name") or "").strip()
        if not name:
            continue
        is_igpu = bool(_IGPU_PATTERNS.search(name))
        is_dgpu = bool(_DGPU_PATTERNS.search(name)) and not is_igpu

        if is_dgpu:
            dgpu_names.append(name)
            vram_bytes = gpu.get("adapter_ram_bytes")
            if not vram_bytes and gpu.get("vram"):
                vram_bytes = _parse_vram_string(str(gpu["vram"]))
            if isinstance(vram_bytes, (int, float)) and vram_bytes > 0:
                dgpu_vram_bytes = max(dgpu_vram_bytes, int(vram_bytes))
        else:
            igpu_names.append(name)

    return {
        "has_dgpu": len(dgpu_names) > 0,
        "dgpu_names": dgpu_names,
        "igpu_names": igpu_names,
        "dgpu_vram_total_bytes": dgpu_vram_bytes if dgpu_vram_bytes > 0 else None,
        "dgpu_vram_total_gb": round(dgpu_vram_bytes / (1024 ** 3), 2) if dgpu_vram_bytes > 0 else None,
    }


def _parse_vram_string(vram_str: str) -> Optional[int]:
    m = re.search(r"([\d.]+)\s*(MiB|MB|GiB|GB)", vram_str, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("gib", "gb"):
        return int(val * (1024 ** 3))
    return int(val * (1024 ** 2))


# ---------------------------------------------------------------------------
# Win32 / Linux low-level counters
# ---------------------------------------------------------------------------

if platform.system() == "Windows":
    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wt.DWORD), ("dwHighDateTime", wt.DWORD)]

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wt.DWORD),
            ("cntUsage", wt.DWORD),
            ("th32ProcessID", wt.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wt.DWORD),
            ("cntThreads", wt.DWORD),
            ("th32ParentProcessID", wt.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wt.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _DISK_PERFORMANCE(ctypes.Structure):
        _fields_ = [
            ("BytesRead", ctypes.c_int64),
            ("BytesWritten", ctypes.c_int64),
            ("ReadTime", ctypes.c_int64),
            ("WriteTime", ctypes.c_int64),
            ("IdleTime", ctypes.c_int64),
            ("ReadCount", wt.DWORD),
            ("WriteCount", wt.DWORD),
            ("QueueDepth", wt.DWORD),
            ("SplitCount", wt.DWORD),
            ("QueryTime", ctypes.c_int64),
            ("StorageDeviceNumber", wt.DWORD),
            ("StorageManagerName", ctypes.c_wchar * 8),
        ]

    def _ft_to_int(ft: _FILETIME) -> int:
        return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


def read_system_cpu_times() -> Optional[Tuple[int, int]]:
    """Return cumulative ``(busy_ticks, total_ticks)`` for system-wide CPU."""
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
            if ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
            ):
                idle_t = _ft_to_int(idle)
                # Win32 kernel time includes idle time
                total_t = _ft_to_int(kernel) + _ft_to_int(user)
                busy_t = max(0, total_t - idle_t)
                return busy_t, total_t
        except Exception:
            return None
    elif sys_name == "Linux":
        try:
            first_line = Path("/proc/stat").read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            parts = [int(p) for p in first_line.split()[1:] if p.isdigit()]
            if len(parts) >= 4:
                idle_t = parts[3] + (parts[4] if len(parts) > 4 else 0)
                total_t = sum(parts)
                return max(0, total_t - idle_t), total_t
        except Exception:
            return None
    return None


def read_system_memory() -> Dict[str, Any]:
    """Return current physical RAM totals and usage percentage."""
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total = int(stat.ullTotalPhys)
                avail = int(stat.ullAvailPhys)
                used = max(0, total - avail)
                used_pct = round((used / total) * 100.0, 2) if total > 0 else 0.0
                return {
                    "total_bytes": total,
                    "available_bytes": avail,
                    "used_bytes": used,
                    "used_percent": used_pct,
                    "total_gb": round(total / (1024 ** 3), 2),
                    "used_gb": round(used / (1024 ** 3), 2),
                    "available_gb": round(avail / (1024 ** 3), 2),
                }
        except Exception:
            return {}
    elif sys_name == "Linux":
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
            vals: Dict[str, int] = {}
            for line in meminfo.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                parts = v.strip().split()
                if parts and parts[0].isdigit():
                    vals[k.strip()] = int(parts[0]) * 1024
            total = vals.get("MemTotal", 0)
            avail = vals.get("MemAvailable", vals.get("MemFree", 0))
            if total > 0:
                used = max(0, total - avail)
                return {
                    "total_bytes": total,
                    "available_bytes": avail,
                    "used_bytes": used,
                    "used_percent": round((used / total) * 100.0, 2),
                    "total_gb": round(total / (1024 ** 3), 2),
                    "used_gb": round(used / (1024 ** 3), 2),
                    "available_gb": round(avail / (1024 ** 3), 2),
                }
        except Exception:
            return {}
    return {}


def read_physical_disk_io() -> Optional[Tuple[int, int]]:
    """Return cumulative ``(read_bytes, write_bytes)`` across physical disks."""
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            k32 = ctypes.windll.kernel32
            INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
            FILE_SHARE_READ = 1
            FILE_SHARE_WRITE = 2
            OPEN_EXISTING = 3
            IOCTL_DISK_PERFORMANCE = 0x00070020

            total_read = 0
            total_write = 0
            seen_devices = set()
            found = False

            for idx in range(8):
                h = k32.CreateFileW(
                    f"\\\\.\\PhysicalDrive{idx}",
                    0,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    None,
                    OPEN_EXISTING,
                    0,
                    None,
                )
                if h == INVALID_HANDLE_VALUE or h == -1 or not h:
                    continue
                try:
                    dp = _DISK_PERFORMANCE()
                    returned = wt.DWORD(0)
                    ok = k32.DeviceIoControl(
                        h,
                        IOCTL_DISK_PERFORMANCE,
                        None,
                        0,
                        ctypes.byref(dp),
                        ctypes.sizeof(dp),
                        ctypes.byref(returned),
                        None,
                    )
                    if ok:
                        dev_key = (int(dp.StorageDeviceNumber), idx)
                        if dev_key not in seen_devices:
                            seen_devices.add(dev_key)
                            total_read += max(0, int(dp.BytesRead))
                            total_write += max(0, int(dp.BytesWritten))
                            found = True
                finally:
                    k32.CloseHandle(h)

            return (total_read, total_write) if found else None
        except Exception:
            return None
    elif sys_name == "Linux":
        try:
            disk_re = re.compile(r"^(?:sd[a-z]+|vd[a-z]+|hd[a-z]+|nvme\d+n\d+)$")
            total_read = 0
            total_write = 0
            found = False
            for line in Path("/proc/diskstats").read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 10 and disk_re.match(parts[2]):
                    total_read += int(parts[5]) * 512
                    total_write += int(parts[9]) * 512
                    found = True
            return (total_read, total_write) if found else None
        except Exception:
            return None
    return None


def read_ollama_process_stats() -> Dict[int, Dict[str, int]]:
    """
    Return ``{pid: {'cpu_ticks': int, 'read_bytes': int, 'write_bytes': int}}``
    for all Ollama processes and their child runner processes.
    """
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            k32 = ctypes.windll.kernel32
            TH32CS_SNAPPROCESS = 0x00000002
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

            snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
            if snap == INVALID_HANDLE_VALUE or snap == -1 or not snap:
                return {}

            entries: List[Tuple[int, int, str]] = []
            try:
                pe = _PROCESSENTRY32W()
                pe.dwSize = ctypes.sizeof(pe)
                ok = k32.Process32FirstW(snap, ctypes.byref(pe))
                while ok:
                    entries.append((int(pe.th32ProcessID), int(pe.th32ParentProcessID), pe.szExeFile))
                    ok = k32.Process32NextW(snap, ctypes.byref(pe))
            finally:
                k32.CloseHandle(snap)

            target_pids = {pid for pid, _, exe in entries if "ollama" in exe.lower()}
            # Include transitive children (e.g. runner binaries spawned by ollama.exe)
            changed = True
            while changed:
                changed = False
                for pid, ppid, _ in entries:
                    if ppid in target_pids and pid not in target_pids:
                        target_pids.add(pid)
                        changed = True

            stats: Dict[int, Dict[str, int]] = {}
            for pid in target_pids:
                h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
                if not h:
                    continue
                try:
                    c, e, kt, ut = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
                    io = _IO_COUNTERS()
                    tm_ok = k32.GetProcessTimes(
                        h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut)
                    )
                    io_ok = k32.GetProcessIoCounters(h, ctypes.byref(io))
                    cpu_ticks = (_ft_to_int(kt) + _ft_to_int(ut)) if tm_ok else 0
                    read_b = int(io.ReadTransferCount) if io_ok else 0
                    write_b = int(io.WriteTransferCount) if io_ok else 0
                    stats[pid] = {
                        "cpu_ticks": cpu_ticks,
                        "read_bytes": read_b,
                        "write_bytes": write_b,
                    }
                finally:
                    k32.CloseHandle(h)
            return stats
        except Exception:
            return {}
    elif sys_name == "Linux":
        stats = {}
        try:
            proc_root = Path("/proc")
            entries: List[Tuple[int, int, str]] = []
            for p in proc_root.iterdir():
                if not p.name.isdigit():
                    continue
                pid = int(p.name)
                try:
                    comm = (p / "comm").read_text(encoding="utf-8", errors="ignore").strip()
                    stat_txt = (p / "stat").read_text(encoding="utf-8", errors="ignore")
                    rparen = stat_txt.rfind(")")
                    after = stat_txt[rparen + 2 :].split()
                    ppid = int(after[1]) if len(after) > 1 else 0
                    entries.append((pid, ppid, comm))
                except Exception:
                    continue

            target_pids = {pid for pid, _, comm in entries if "ollama" in comm.lower()}
            changed = True
            while changed:
                changed = False
                for pid, ppid, _ in entries:
                    if ppid in target_pids and pid not in target_pids:
                        target_pids.add(pid)
                        changed = True

            for pid in target_pids:
                try:
                    p = proc_root / str(pid)
                    stat_txt = (p / "stat").read_text(encoding="utf-8", errors="ignore")
                    rparen = stat_txt.rfind(")")
                    after = stat_txt[rparen + 2 :].split()
                    cpu_ticks = int(after[11]) + int(after[12])
                    read_b = 0
                    write_b = 0
                    io_path = p / "io"
                    if io_path.exists():
                        for line in io_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                            if line.startswith("read_bytes:"):
                                read_b = int(line.split(":", 1)[1].strip())
                            elif line.startswith("write_bytes:"):
                                write_b = int(line.split(":", 1)[1].strip())
                    stats[pid] = {
                        "cpu_ticks": cpu_ticks,
                        "read_bytes": read_b,
                        "write_bytes": write_b,
                    }
                except Exception:
                    continue
        except Exception:
            pass
        return stats
    return {}


# ---------------------------------------------------------------------------
# Run Telemetry Monitor
# ---------------------------------------------------------------------------


def _summarize_series(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"min": None, "max": None, "avg": None, "sample_count": 0}
    return {
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "avg": round(sum(values) / len(values), 2),
        "sample_count": len(values),
    }


class RunTelemetryMonitor:
    """Samples system & Ollama CPU %, RAM, and physical SSD / process I/O during a run."""

    def __init__(
        self,
        sample_interval: float = 0.5,
        tick_callback: Optional[TickCallback] = None,
    ) -> None:
        self.sample_interval = max(0.1, float(sample_interval))
        self.tick_callback = tick_callback

        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

        self._start_time: float = 0.0
        self._last_sample_time: float = 0.0

        self._sys_cpu_prev: Optional[Tuple[int, int]] = None
        self._proc_prev: Dict[int, Dict[str, int]] = {}
        self._disk_prev: Optional[Tuple[int, int]] = None

        self.baseline_cpu_pct: Optional[float] = None
        self.baseline_ram: Dict[str, Any] = {}

        self.sys_cpu_samples: List[float] = []
        self.ollama_cpu_samples: List[float] = []
        self.ram_pct_samples: List[float] = []
        self.ram_used_bytes_samples: List[int] = []

        self.ssd_read_bytes: int = 0
        self.ssd_write_bytes: int = 0
        self.ssd_read_rates_mb_s: List[float] = []
        self.ssd_write_rates_mb_s: List[float] = []
        self.ssd_supported: bool = False

        self.ollama_io_read_bytes: int = 0
        self.ollama_io_write_bytes: int = 0
        self.ollama_io_supported: bool = False

    async def start(self) -> None:
        """Capture baseline counters and begin background polling."""
        cpu_0 = read_system_cpu_times()
        self.baseline_ram = read_system_memory()
        if self.baseline_ram.get("used_percent") is not None:
            self.ram_pct_samples.append(float(self.baseline_ram["used_percent"]))
            self.ram_used_bytes_samples.append(int(self.baseline_ram["used_bytes"]))

        # Short 100ms baseline window so baseline_cpu_pct reflects pre-run idle load
        if cpu_0 is not None:
            await asyncio.sleep(0.1)
            cpu_1 = read_system_cpu_times()
            if cpu_1 is not None:
                d_busy = max(0, cpu_1[0] - cpu_0[0])
                d_total = max(0, cpu_1[1] - cpu_0[1])
                if d_total > 0:
                    self.baseline_cpu_pct = round(min(100.0, (d_busy / d_total) * 100.0), 2)
                self._sys_cpu_prev = cpu_1
            else:
                self._sys_cpu_prev = cpu_0

        self._proc_prev = read_ollama_process_stats()
        self.ollama_io_supported = len(self._proc_prev) > 0
        self._disk_prev = read_physical_disk_io()
        self.ssd_supported = self._disk_prev is not None

        self._start_time = time.monotonic()
        self._last_sample_time = self._start_time
        self._stop_event.clear()
        self._task = asyncio.create_task(self._poll_loop())

    async def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.sample_interval)
                break
            except asyncio.TimeoutError:
                await self._sample_once()

    async def _sample_once(self) -> None:
        now = time.monotonic()
        dt = max(0.01, now - self._last_sample_time)
        self._last_sample_time = now

        # 1. System CPU & Ollama Process CPU
        sys_cpu_curr = read_system_cpu_times()
        d_sys_total = 0
        latest_sys_cpu: Optional[float] = None
        if sys_cpu_curr is not None and self._sys_cpu_prev is not None:
            d_busy = max(0, sys_cpu_curr[0] - self._sys_cpu_prev[0])
            d_sys_total = max(0, sys_cpu_curr[1] - self._sys_cpu_prev[1])
            if d_sys_total > 0:
                latest_sys_cpu = round(min(100.0, (d_busy / d_sys_total) * 100.0), 2)
                self.sys_cpu_samples.append(latest_sys_cpu)
        if sys_cpu_curr is not None:
            self._sys_cpu_prev = sys_cpu_curr

        proc_curr = read_ollama_process_stats()
        if proc_curr:
            self.ollama_io_supported = True
        d_ollama_cpu = 0
        for pid, vals in proc_curr.items():
            prev = self._proc_prev.get(pid)
            if prev is None:
                # Newly spawned Ollama runner child during this run: count its lifetime work
                d_ollama_cpu += max(0, vals["cpu_ticks"])
                self.ollama_io_read_bytes += max(0, vals["read_bytes"])
                self.ollama_io_write_bytes += max(0, vals["write_bytes"])
            else:
                d_ollama_cpu += max(0, vals["cpu_ticks"] - prev["cpu_ticks"])
                self.ollama_io_read_bytes += max(0, vals["read_bytes"] - prev["read_bytes"])
                self.ollama_io_write_bytes += max(0, vals["write_bytes"] - prev["write_bytes"])
        self._proc_prev = proc_curr

        latest_ollama_cpu: Optional[float] = None
        if d_sys_total > 0 and self.ollama_io_supported:
            latest_ollama_cpu = round(min(100.0, (d_ollama_cpu / d_sys_total) * 100.0), 2)
            self.ollama_cpu_samples.append(latest_ollama_cpu)

        # 2. System RAM
        mem = read_system_memory()
        latest_ram_pct: Optional[float] = None
        latest_ram_gb: Optional[float] = None
        if mem.get("used_percent") is not None:
            latest_ram_pct = float(mem["used_percent"])
            latest_ram_gb = float(mem["used_gb"])
            self.ram_pct_samples.append(latest_ram_pct)
            self.ram_used_bytes_samples.append(int(mem["used_bytes"]))

        # 3. Physical SSD I/O
        disk_curr = read_physical_disk_io()
        latest_read_mb_s = 0.0
        latest_write_mb_s = 0.0
        if disk_curr is not None and self._disk_prev is not None:
            self.ssd_supported = True
            d_r = max(0, disk_curr[0] - self._disk_prev[0])
            d_w = max(0, disk_curr[1] - self._disk_prev[1])
            self.ssd_read_bytes += d_r
            self.ssd_write_bytes += d_w
            latest_read_mb_s = round(d_r / (dt * 1024 * 1024), 2)
            latest_write_mb_s = round(d_w / (dt * 1024 * 1024), 2)
            self.ssd_read_rates_mb_s.append(latest_read_mb_s)
            self.ssd_write_rates_mb_s.append(latest_write_mb_s)
        if disk_curr is not None:
            self._disk_prev = disk_curr

        if self.tick_callback is not None:
            payload = {
                "cpu_system_pct": latest_sys_cpu,
                "cpu_ollama_pct": latest_ollama_cpu,
                "ram_used_pct": latest_ram_pct,
                "ram_used_gb": latest_ram_gb,
                "ram_total_gb": mem.get("total_gb") or self.baseline_ram.get("total_gb"),
                "ssd_read_mb": round(self.ssd_read_bytes / (1024 ** 2), 2),
                "ssd_write_mb": round(self.ssd_write_bytes / (1024 ** 2), 2),
                "ssd_read_mb_s": latest_read_mb_s,
                "ssd_write_mb_s": latest_write_mb_s,
            }
            res = self.tick_callback(payload)
            if asyncio.iscoroutine(res):
                await res

    async def stop(self) -> Dict[str, Any]:
        """Stop polling, capture final delta sample, and return aggregated telemetry."""
        self._stop_event.set()
        if self._task is not None:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        if not self.sys_cpu_samples:
            # Windows GetSystemTimes advances in ~15.6ms ticks; ensure sub-tick runs still yield >=1 sample
            await asyncio.sleep(0.025)

        await self._sample_once()
        if not self.sys_cpu_samples and self.baseline_cpu_pct is not None:
            self.sys_cpu_samples.append(self.baseline_cpu_pct)

        duration_s = max(0.01, time.monotonic() - self._start_time)

        cpu_sys = {"baseline": self.baseline_cpu_pct, **_summarize_series(self.sys_cpu_samples)}
        cpu_ollama = _summarize_series(self.ollama_cpu_samples)

        ram_total_bytes = self.baseline_ram.get("total_bytes")
        ram_base_used = self.baseline_ram.get("used_bytes")
        ram_peak_used = max(self.ram_used_bytes_samples) if self.ram_used_bytes_samples else ram_base_used
        ram_delta_mb = (
            round((ram_peak_used - ram_base_used) / (1024 ** 2), 2)
            if ram_peak_used is not None and ram_base_used is not None
            else None
        )
        ram_pct_stats = _summarize_series(self.ram_pct_samples)

        system_ram = {
            "total_bytes": ram_total_bytes,
            "total_gb": self.baseline_ram.get("total_gb"),
            "baseline_available_bytes": self.baseline_ram.get("available_bytes"),
            "baseline_available_gb": self.baseline_ram.get("available_gb"),
            "baseline_used_bytes": ram_base_used,
            "baseline_used_gb": self.baseline_ram.get("used_gb"),
            "baseline_used_pct": self.baseline_ram.get("used_percent"),
            "min_used_pct": ram_pct_stats["min"],
            "max_used_pct": ram_pct_stats["max"],
            "avg_used_pct": ram_pct_stats["avg"],
            "peak_used_bytes": ram_peak_used,
            "peak_used_gb": round(ram_peak_used / (1024 ** 3), 2) if ram_peak_used is not None else None,
            "delta_mb": ram_delta_mb,
            "sample_count": ram_pct_stats["sample_count"],
        }

        disk_io_physical = {
            "supported": self.ssd_supported,
            "read_bytes": self.ssd_read_bytes if self.ssd_supported else None,
            "write_bytes": self.ssd_write_bytes if self.ssd_supported else None,
            "read_mb": round(self.ssd_read_bytes / (1024 ** 2), 2) if self.ssd_supported else None,
            "write_mb": round(self.ssd_write_bytes / (1024 ** 2), 2) if self.ssd_supported else None,
            "avg_read_mb_s": round((self.ssd_read_bytes / (1024 ** 2)) / duration_s, 2) if self.ssd_supported else None,
            "avg_write_mb_s": round((self.ssd_write_bytes / (1024 ** 2)) / duration_s, 2) if self.ssd_supported else None,
            "peak_read_mb_s": round(max(self.ssd_read_rates_mb_s), 2) if self.ssd_read_rates_mb_s else (0.0 if self.ssd_supported else None),
            "peak_write_mb_s": round(max(self.ssd_write_rates_mb_s), 2) if self.ssd_write_rates_mb_s else (0.0 if self.ssd_supported else None),
        }

        ollama_process_io = {
            "supported": self.ollama_io_supported,
            "read_bytes": self.ollama_io_read_bytes if self.ollama_io_supported else None,
            "write_bytes": self.ollama_io_write_bytes if self.ollama_io_supported else None,
            "read_mb": round(self.ollama_io_read_bytes / (1024 ** 2), 2) if self.ollama_io_supported else None,
            "write_mb": round(self.ollama_io_write_bytes / (1024 ** 2), 2) if self.ollama_io_supported else None,
        }

        return {
            "sample_interval_seconds": self.sample_interval,
            "duration_seconds": round(duration_s, 2),
            "cpu_system_pct": cpu_sys,
            "cpu_ollama_pct": cpu_ollama,
            "system_ram": system_ram,
            "disk_io_physical": disk_io_physical,
            "ollama_process_io": ollama_process_io,
        }


# ---------------------------------------------------------------------------
# Adaptive Compute Memory Accounting (dGPU VRAM vs CPU System RAM)
# ---------------------------------------------------------------------------


def build_compute_memory_summary(
    environment: Optional[Dict[str, Any]],
    residency_ps: Optional[Dict[str, Any]],
    telemetry: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Build adaptive compute-memory summary:
    - Uses GPU VRAM as primary pool when ``size_vram_bytes > 0`` (with RAM spillover if hybrid).
    - Uses System RAM as primary pool when computing on CPU (``size_vram_bytes == 0``).
    """
    env = environment or {}
    ps = residency_ps or {}
    tel = telemetry or {}
    sys_ram = tel.get("system_ram") or {}

    gpu_info = env.get("gpu_classification") or classify_gpus(env.get("gpus"))
    dgpu_vram_total = gpu_info.get("dgpu_vram_total_bytes")

    model_size_bytes = int(ps.get("size_bytes") or 0)
    vram_bytes = int(ps.get("size_vram_bytes") or 0)
    ram_offload_bytes = int(ps.get("ram_offload_bytes") or 0)
    if ps and model_size_bytes > 0 and vram_bytes == 0 and ram_offload_bytes == 0:
        ram_offload_bytes = model_size_bytes

    total_ram_bytes = env.get("ram_total_bytes") or sys_ram.get("total_bytes")
    avail_ram_bytes = sys_ram.get("baseline_available_bytes")
    sys_ram_peak_pct = sys_ram.get("max_used_pct")
    sys_ram_delta_mb = sys_ram.get("delta_mb")

    if vram_bytes > 0:
        mode = "hybrid_vram_ram" if ram_offload_bytes > 0 else "gpu_vram"
        primary_pool = "vram"
        vram_gb = round(vram_bytes / (1024 ** 3), 2)
        vram_pct_of_gpu = (
            round((vram_bytes / dgpu_vram_total) * 100.0, 1)
            if dgpu_vram_total and dgpu_vram_total > 0
            else None
        )
        vram_pct_of_model = ps.get("vram_percent")
        primary_pct = vram_pct_of_gpu if vram_pct_of_gpu is not None else vram_pct_of_model

        if mode == "gpu_vram":
            label = (
                f"{vram_gb:.2f} GB ({vram_pct_of_gpu}% VRAM)"
                if vram_pct_of_gpu is not None
                else f"{vram_gb:.2f} GB ({vram_pct_of_model}% VRAM)"
            )
        else:
            ram_gb = round(ram_offload_bytes / (1024 ** 3), 2)
            label = f"{vram_gb:.2f}G VRAM + {ram_gb:.2f}G RAM"

        return {
            "mode": mode,
            "primary_pool": primary_pool,
            "has_dgpu": gpu_info.get("has_dgpu", True),
            "model_footprint_bytes": model_size_bytes,
            "model_footprint_gb": round(model_size_bytes / (1024 ** 3), 2) if model_size_bytes else None,
            "model_vram_bytes": vram_bytes,
            "model_vram_gb": vram_gb,
            "model_ram_bytes": ram_offload_bytes,
            "model_ram_gb": round(ram_offload_bytes / (1024 ** 3), 2) if ram_offload_bytes else 0.0,
            "dgpu_vram_total_bytes": dgpu_vram_total,
            "vram_percent_of_model": vram_pct_of_model,
            "vram_percent_of_gpu": vram_pct_of_gpu,
            "model_ram_pct_of_total": (
                round((ram_offload_bytes / total_ram_bytes) * 100.0, 2)
                if total_ram_bytes and ram_offload_bytes > 0
                else 0.0
            ),
            "model_ram_pct_of_avail": (
                round((ram_offload_bytes / avail_ram_bytes) * 100.0, 2)
                if avail_ram_bytes and ram_offload_bytes > 0
                else 0.0
            ),
            "primary_used_percent": primary_pct,
            "system_ram_peak_pct": sys_ram_peak_pct,
            "system_ram_delta_mb": sys_ram_delta_mb,
            "display_label": label,
        }

    # CPU compute path: treat System RAM as the primary capacity pool
    model_ram_bytes = ram_offload_bytes or model_size_bytes
    model_ram_gb = round(model_ram_bytes / (1024 ** 3), 2) if model_ram_bytes else None
    model_ram_pct_total = (
        round((model_ram_bytes / total_ram_bytes) * 100.0, 2)
        if total_ram_bytes and model_ram_bytes > 0
        else None
    )
    model_ram_pct_avail = (
        round((model_ram_bytes / avail_ram_bytes) * 100.0, 2)
        if avail_ram_bytes and model_ram_bytes > 0
        else None
    )

    if model_ram_gb is not None and model_ram_pct_total is not None:
        label = f"{model_ram_gb:.2f} GB ({model_ram_pct_total}% RAM)"
    elif sys_ram_peak_pct is not None:
        label = f"Peak {sys_ram_peak_pct}% RAM"
    else:
        label = "-"

    return {
        "mode": "cpu_ram",
        "primary_pool": "system_ram",
        "has_dgpu": gpu_info.get("has_dgpu", False),
        "model_footprint_bytes": model_size_bytes or model_ram_bytes,
        "model_footprint_gb": model_ram_gb,
        "model_vram_bytes": 0,
        "model_vram_gb": 0.0,
        "model_ram_bytes": model_ram_bytes,
        "model_ram_gb": model_ram_gb,
        "dgpu_vram_total_bytes": dgpu_vram_total,
        "vram_percent_of_model": 0.0,
        "vram_percent_of_gpu": 0.0 if dgpu_vram_total else None,
        "model_ram_pct_of_total": model_ram_pct_total,
        "model_ram_pct_of_avail": model_ram_pct_avail,
        "primary_used_percent": model_ram_pct_total if model_ram_pct_total is not None else sys_ram_peak_pct,
        "system_ram_peak_pct": sys_ram_peak_pct,
        "system_ram_delta_mb": sys_ram_delta_mb,
        "display_label": label,
    }
