"""Sample utilization for the whole GPU using NVIDIA's Windows library."""

from contextlib import contextmanager
import ctypes
from threading import Event, Thread


@contextmanager
def sample_utilization(samples):
    """Append utilization readings every half second when the driver exposes them."""
    class Utilization(ctypes.Structure):
        _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]

    try:
        nvml = ctypes.CDLL('nvml.dll')
        handle = ctypes.c_void_p()
        if nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)):
            raise RuntimeError('NVML device unavailable')
    except (OSError, RuntimeError):
        yield
        return
    finished = Event()

    def poll():
        reading = Utilization()
        while not finished.wait(0.5):
            if nvml.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(reading)) == 0:
                samples.append(reading.gpu)

    worker = Thread(target=poll, daemon=True)
    worker.start()
    try:
        yield
    finally:
        finished.set()
        worker.join()
        nvml.nvmlShutdown()


