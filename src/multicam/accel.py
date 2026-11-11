"""Hardware discovery and resource budgeting for an ordinary laptop/desktop.

The toolkit targets machines such as a ThinkPad T14 (Intel Core Ultra 125U/
135U): a hybrid CPU (a few performance cores plus efficient and low-power
cores), an integrated Intel GPU with a hardware video decoder, and sometimes an
NPU. Nothing here uses CUDA or a discrete GPU.

Devices:
  cpu  - ONNX Runtime (or OpenVINO) on the CPU.
  gpu  - the Intel integrated GPU through OpenVINO.
  npu  - the Intel NPU through OpenVINO (static shapes only).
  auto - integrated GPU if OpenVINO sees one, else CPU.
"""

import ctypes
import os
import sys
import threading

import cv2

ALLOWED_DEVICES = ("auto", "cpu", "gpu", "npu")

_LOCK = threading.Lock()
_OV_CORE = None
_OV_DEVICES = None
_TOPOLOGY = None


def normalize_device(value):
    """Map any user/config value onto an allowed device name (never CUDA)."""
    value = str(value or "auto").strip().lower()
    if value in ("igpu", "intel_gpu", "gpu.0"):
        value = "gpu"
    return value if value in ALLOWED_DEVICES else "auto"


# ---------------------------------------------------------------- CPU topology
def _windows_core_classes():
    """Return {core_key: efficiency_class} from GetSystemCpuSetInformation."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    length = ctypes.c_ulong(0)
    kernel32.GetSystemCpuSetInformation(None, 0, ctypes.byref(length), None, 0)
    if not length.value:
        return {}
    buffer = (ctypes.c_ubyte * length.value)()
    if not kernel32.GetSystemCpuSetInformation(buffer, length, ctypes.byref(length), None, 0):
        return {}
    raw = bytes(buffer)
    cores = {}
    offset = 0
    while offset + 19 <= len(raw):
        size = int.from_bytes(raw[offset:offset + 4], "little")
        if size <= 0:
            break
        info_type = int.from_bytes(raw[offset + 4:offset + 8], "little")
        if info_type == 0:  # CpuSetInformation
            group = int.from_bytes(raw[offset + 12:offset + 14], "little")
            core_index = raw[offset + 15]
            efficiency = raw[offset + 18]
            cores[(group, core_index)] = efficiency
        offset += size
    return cores


def cpu_topology():
    """Physical/logical cores and, on hybrid CPUs, the performance-core count.

    ``performance_cores`` is the number of cores in the highest efficiency
    class (Intel P-cores). ``efficient_cores`` is everything else. On non-hybrid
    machines every core counts as a performance core.
    """
    global _TOPOLOGY
    with _LOCK:
        if _TOPOLOGY is not None:
            return dict(_TOPOLOGY)
        try:
            import psutil
            physical = int(psutil.cpu_count(logical=False) or 0)
            logical = int(psutil.cpu_count(logical=True) or 0)
        except Exception:
            physical, logical = 0, 0
        logical = logical or (os.cpu_count() or 4)
        physical = physical or max(1, logical // 2)
        performance, efficient = physical, 0
        if sys.platform == "win32":
            try:
                classes = _windows_core_classes()
                if classes:
                    top = max(classes.values())
                    performance = sum(1 for c in classes.values() if c == top)
                    efficient = len(classes) - performance
                    physical = len(classes)
            except Exception:
                pass
        _TOPOLOGY = {"physical": physical, "logical": logical,
                     "performance_cores": performance, "efficient_cores": efficient,
                     "hybrid": efficient > 0}
        return dict(_TOPOLOGY)


def physical_cpu_cores():
    """Physical core count (all classes)."""
    return cpu_topology()["physical"]


def compute_core_budget():
    """Cores worth scheduling heavy math on.

    Low-power/efficient cores are slower but still useful; count each efficient
    core as half a performance core. Always leaves room for the coordinator.
    """
    topo = cpu_topology()
    return max(1, int(topo["performance_cores"] + topo["efficient_cores"] * 0.5))


def configure_opencv_threads(threads):
    """Cap OpenCV's own thread pool (default = every logical CPU).

    Many worker threads each running cv2.resize with a 14-thread pool is the
    single biggest oversubscription source on a laptop CPU.
    """
    try:
        cv2.setNumThreads(max(1, int(threads)))
    except Exception:
        pass


# ---------------------------------------------------------------- OpenVINO
def openvino_core():
    """Shared OpenVINO Core, or None when OpenVINO is not installed."""
    global _OV_CORE, _OV_DEVICES
    with _LOCK:
        if _OV_DEVICES is not None:
            return _OV_CORE
        try:
            import openvino as ov
            _OV_CORE = ov.Core()
            _OV_DEVICES = list(_OV_CORE.available_devices)
        except Exception:
            _OV_CORE, _OV_DEVICES = None, []
        return _OV_CORE


def openvino_devices():
    """Device names OpenVINO can see (e.g. ['CPU', 'GPU', 'NPU'])."""
    openvino_core()
    return list(_OV_DEVICES or [])


def resolve_device(requested):
    """Turn a requested device into (runtime, device) actually usable here.

    Returns ("openvino", "GPU"|"NPU"|"CPU") or ("onnxruntime", "CPU").
    """
    requested = normalize_device(requested)
    devices = openvino_devices()
    if requested == "cpu":
        return ("onnxruntime", "CPU")
    if requested == "npu":
        if "NPU" in devices:
            return ("openvino", "NPU")
        requested = "auto"
    if requested in ("gpu", "auto"):
        gpu = next((d for d in devices if d.startswith("GPU")), None)
        if gpu:
            return ("openvino", gpu)
    return ("onnxruntime", "CPU")


def hardware_summary():
    """Plain description of the machine for manifests and the UI."""
    topo = cpu_topology()
    names = {}
    core = openvino_core()
    for device in openvino_devices():
        try:
            names[device] = core.get_property(device, "FULL_DEVICE_NAME")
        except Exception:
            names[device] = device
    return {"cpu": topo, "openvino_devices": names}
