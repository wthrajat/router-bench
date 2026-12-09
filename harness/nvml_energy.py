"""Read GPU identity, power and the cumulative energy counter through NVML (ctypes only).

No extra packages, so the runtime's pinned environment stays as shipped.
"""

import ctypes
import threading
import time

_NVML = None


class NvmlError(RuntimeError):
    pass


def _lib():
    global _NVML
    if _NVML is None:
        library = ctypes.CDLL("libnvidia-ml.so.1")
        library.nvmlErrorString.restype = ctypes.c_char_p
        _check(library.nvmlInit_v2(), "nvmlInit_v2", library)
        _NVML = library
    return _NVML


def _check(code, call, library=None):
    if code != 0:
        library = library or _NVML
        message = library.nvmlErrorString(code) if library else b""
        raise NvmlError(f"{call} failed with code {code}: {(message or b'').decode(errors='replace')}")


def _handle(index=0):
    handle = ctypes.c_void_p()
    _check(_lib().nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)), "GetHandleByIndex")
    return handle


def _text(function, handle, size=96):
    buffer = ctypes.create_string_buffer(size)
    _check(function(handle, buffer, size), function.__name__)
    return buffer.value.decode()


def identity(index=0) -> dict:
    library = _lib()
    handle = _handle(index)
    driver = ctypes.create_string_buffer(96)
    _check(library.nvmlSystemGetDriverVersion(driver, 96), "GetDriverVersion")
    limit = ctypes.c_uint()
    _check(library.nvmlDeviceGetEnforcedPowerLimit(handle, ctypes.byref(limit)), "GetEnforcedPowerLimit")
    return {"name": _text(library.nvmlDeviceGetName, handle), "uuid": _text(library.nvmlDeviceGetUUID, handle),
            "driver": driver.value.decode(), "power_limit_w": limit.value / 1000}


def energy_mj(index=0) -> int:
    """Cumulative energy since the driver loaded, in millijoules."""
    value = ctypes.c_ulonglong()
    _check(_lib().nvmlDeviceGetTotalEnergyConsumption(_handle(index), ctypes.byref(value)),
           "GetTotalEnergyConsumption")
    return value.value


def power_mw(index=0) -> int:
    value = ctypes.c_uint()
    _check(_lib().nvmlDeviceGetPowerUsage(_handle(index), ctypes.byref(value)), "GetPowerUsage")
    return value.value


class PowerSampler:
    """Fallback when the energy counter is missing: integrate sampled power over time."""

    def __init__(self, interval_s=0.05, index=0):
        self.interval_s, self.index = interval_s, index
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.samples.append((time.monotonic(), power_mw(self.index)))
            time.sleep(self.interval_s)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def joules(self) -> float:
        total = 0.0
        for (t0, p0), (t1, p1) in zip(self.samples, self.samples[1:]):
            total += (p0 + p1) / 2 / 1000 * (t1 - t0)
        return total


def probe() -> dict:
    """What this machine supports: identity, a power reading and the energy counter."""
    report = {}
    try:
        report["identity"] = identity()
        report["power_w"] = power_mw() / 1000
    except (OSError, NvmlError) as error:
        report["nvml_error"] = str(error)
        return report
    try:
        first = energy_mj()
        time.sleep(1.0)
        report["energy_counter_supported"] = True
        report["idle_energy_mj_per_s"] = energy_mj() - first
    except NvmlError as error:
        report["energy_counter_supported"] = False
        report["energy_counter_error"] = str(error)
    return report
