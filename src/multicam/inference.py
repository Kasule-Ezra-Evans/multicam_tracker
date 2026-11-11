"""One model-runner interface over ONNX Runtime (CPU) and OpenVINO (iGPU/NPU/CPU).

Every learned model (detector, Re-ID, plate detector) runs through
``ModelRunner``. It picks the runtime from the requested device, is safe to call
from several threads at once, and hides the shape rules of each runtime:

* ONNX Runtime: a model exported with a fixed batch (e.g. OSNet ``[16,3,256,128]``)
  is re-declared with a symbolic batch in memory, so 3 crops cost 3 crops, not
  16. The file on disk is never modified.
* OpenVINO GPU/NPU: static shapes run fastest, so one compiled model is kept per
  input shape (a handful per run: one per camera resolution / batch bucket).
"""

import threading
from pathlib import Path

import numpy as np

from .accel import resolve_device, openvino_core
from .onnx_backend import make_session

OV_CACHE_DIR = Path(__file__).resolve().parents[2] / "models" / ".ov_cache"


def _declared_shape(path):
    """Input shape as stored in the ONNX file (ints or None for symbolic dims)."""
    try:
        import onnx
        model = onnx.load(str(path), load_external_data=False)
        dims = model.graph.input[0].type.tensor_type.shape.dim
        return [d.dim_value if d.HasField("dim_value") else None for d in dims]
    except Exception:
        return None


def _dynamic_batch_bytes(path):
    """Serialized copy of an ONNX model with a symbolic batch dimension, or None."""
    try:
        import onnx
        model = onnx.load(str(path))
        for tensor in list(model.graph.input) + list(model.graph.output):
            dims = tensor.type.tensor_type.shape.dim
            if dims:
                dims[0].ClearField("dim_value")
                dims[0].dim_param = "batch"
        return model.SerializeToString()
    except Exception:
        return None


class ModelRunner:
    """Run one ONNX model on the best available local device.

    Parameters
    ----------
    path: ONNX file.
    device: auto | cpu | gpu | npu.
    threads: CPU intra-op threads (ONNX Runtime / OpenVINO CPU).
    flexible_batch: allow any batch size (re-declare a fixed ONNX batch).
    precision: GPU inference precision hint, "f16" (fast) or "f32".
    concurrency: expected number of simultaneous callers (OpenVINO streams).
    """

    def __init__(self, path, device="auto", threads=0, flexible_batch=False,
                 precision="f16", concurrency=1):
        self.path = Path(path)
        self.threads = int(threads or 0)
        self.precision = precision if precision in ("f16", "f32") else "f16"
        self.concurrency = max(1, int(concurrency))
        self.is_ir = self.path.suffix.lower() == ".xml"  # OpenVINO IR (.xml + .bin)
        self.declared = None if self.is_ir else _declared_shape(self.path)
        self.runtime, self.device = resolve_device(device)
        self._lock = threading.Lock()
        self._local = threading.local()
        self._compiled = {}
        self._flexible = bool(flexible_batch)
        self.fixed_batch = None
        if self.is_ir and self.runtime == "onnxruntime":
            # IR models only run on OpenVINO; its CPU plugin is the CPU path.
            if openvino_core() is None:
                raise ImportError(f"{self.path.name} needs OpenVINO: pip install openvino")
            self.runtime, self.device = "openvino", "CPU"
        if self.runtime == "openvino":
            try:
                self._init_openvino()
            except Exception:
                if self.device == "CPU":
                    raise
                # Driver/compiler problem on the accelerator: use the CPU.
                self._compiled = {}
                if self.is_ir:
                    self.device = "CPU"
                    self._init_openvino()
                else:
                    self.runtime, self.device = "onnxruntime", "CPU"
        if self.runtime == "onnxruntime":
            self._init_onnxruntime(flexible_batch)

    # ------------------------------------------------------------ setup
    def _init_onnxruntime(self, flexible_batch):
        source = self.path
        batch = self.declared[0] if self.declared else None
        if flexible_batch and isinstance(batch, int) and batch > 0:
            data = _dynamic_batch_bytes(self.path)
            if data is not None:
                source = data
                self.declared = [None] + list(self.declared[1:])
            else:
                self.fixed_batch = batch
        elif isinstance(batch, int) and batch > 0:
            self.fixed_batch = batch
        self.session = make_session(source, self.threads)
        self.input_name = self.session.get_inputs()[0].name
        if self.declared is None:
            shape = self.session.get_inputs()[0].shape
            self.declared = [d if isinstance(d, int) else None for d in shape]

    def _init_openvino(self):
        core = openvino_core()
        self._core = core
        try:
            OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(OV_CACHE_DIR)})
        except Exception:
            pass
        self._model = core.read_model(str(self.path))
        if self.declared is None:
            shape = self._model.inputs[0].partial_shape
            self.declared = [d.get_length() if d.is_static else None for d in shape]
        # LATENCY, not THROUGHPUT: measured on an Intel Core Ultra 125U iGPU,
        # the THROUGHPUT hint with synchronous calls from 2-4 threads took
        # ~1 s per call (vs 7-28 ms with LATENCY, ~140 frames/s from 2 threads).
        config = {"PERFORMANCE_HINT": "LATENCY"}
        if self.device.startswith("GPU"):
            config["INFERENCE_PRECISION_HINT"] = self.precision
        if self.device == "CPU" and self.threads > 0:
            config["INFERENCE_NUM_THREADS"] = self.threads
        self._ov_config = config
        # Compile once now for the declared shape when it is the shape that
        # will actually be used, so driver problems surface here (and trigger
        # the CPU fallback). Flexible-batch models are compiled lazily.
        if not self._flexible and all(isinstance(d, int) and d > 0 for d in self.declared):
            self._compiled_for(tuple(self.declared))

    def _compiled_for(self, shape):
        compiled = self._compiled.get(shape)
        if compiled is not None:
            return compiled
        with self._lock:
            compiled = self._compiled.get(shape)
            if compiled is None:
                model = self._model.clone() if hasattr(self._model, "clone") else self._core.read_model(str(self.path))
                model.reshape({model.inputs[0].any_name: list(shape)})
                compiled = self._core.compile_model(model, self.device, self._ov_config)
                self._compiled[shape] = compiled
        return compiled

    # ------------------------------------------------------------ info
    @property
    def spatial_dynamic(self):
        """True when height/width are symbolic (any input size accepted)."""
        return self.declared is not None and len(self.declared) >= 4 and \
            (self.declared[2] is None or self.declared[3] is None)

    def input_hw(self, default=640):
        """(height, width) the model declares, falling back to ``default``."""
        if not self.declared or len(self.declared) < 4:
            return default, default
        height = self.declared[2] if self.declared[2] else default
        width = self.declared[3] if self.declared[3] else default
        return int(height), int(width)

    @property
    def preferred_batch(self):
        """Chunk size callers should use when they have many inputs."""
        if self.fixed_batch:
            return self.fixed_batch
        return 8 if self.runtime == "openvino" else 32

    @property
    def description(self):
        return f"{self.runtime}:{self.device}"

    # ------------------------------------------------------------ run
    def run(self, tensor):
        """Run the model on one NCHW float32 tensor; returns the first output."""
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        if self.runtime == "onnxruntime":
            return self.session.run(None, {self.input_name: tensor})[0]
        shape = tuple(int(v) for v in tensor.shape)
        requests = getattr(self._local, "requests", None)
        if requests is None:
            requests = self._local.requests = {}
        request = requests.get(shape)
        if request is None:
            request = requests[shape] = self._compiled_for(shape).create_infer_request()
        result = request.infer({0: tensor})
        return np.array(next(iter(result.values())), copy=True)

    def run_batched(self, tensors):
        """Run a stack of N samples in chunks of ``preferred_batch``.

        OpenVINO gets fixed-size chunks (the last one padded) so only one or two
        static shapes are ever compiled; ONNX Runtime gets exact sizes unless the
        model insists on a fixed batch.
        """
        count = len(tensors)
        if count == 0:
            return None
        chunk = self.preferred_batch
        pad_to_chunk = self.fixed_batch is not None or self.runtime == "openvino"
        outputs = []
        for start in range(0, count, chunk):
            part = tensors[start:start + chunk]
            real = len(part)
            if pad_to_chunk and real < chunk:
                # One static shape on OpenVINO: compiling a GPU kernel set per
                # batch size costs seconds and memory; padding 3 -> 8 crops on
                # the iGPU costs a few milliseconds.
                filler = np.repeat(part[-1:], chunk - real, axis=0)
                part = np.concatenate([part, filler], axis=0)
            out = self.run(part)
            outputs.append(out[:real])
        return np.concatenate(outputs, axis=0)
