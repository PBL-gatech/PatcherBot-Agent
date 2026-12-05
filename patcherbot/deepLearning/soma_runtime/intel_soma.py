"""Optional isolated Intel GPU OpenVINO original160 FP32 encoder."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from rescue_ort import CHECKPOINT_SHA, ONNX_SHA


STAGE = Path('D:/Neuron_Detection_Experiments/soma_openvino_20261205')
WHEEL_SHA = 'ec1c369503565b4c4f004152210631a407c92b0b01003dae8f5e887858c8f15c'


def make_infer(graph, stage=STAGE):
    from fast_soma import infer_fast
    import torch

    graph = Path(graph)
    receipt = json.loads(graph.with_name('original160_export.json').read_bytes())
    if (sha256(graph.read_bytes()).hexdigest() != ONNX_SHA or receipt['onnx_sha256'] != ONNX_SHA or
            receipt['source_sha256'] != CHECKPOINT_SHA or receipt['grid'] != 160):
        raise ValueError('Unexpected soma ONNX fingerprint or shape')
    stage = Path(stage).resolve(strict=True)
    wheels = list(stage.glob('openvino-2025.3.0-19807-cp310-cp310-win_amd64.whl'))
    if len(wheels) != 1 or sha256(wheels[0].read_bytes()).hexdigest() != WHEEL_SHA:
        raise ValueError('Isolated OpenVINO wheel failed fingerprint verification')
    packages = stage/'packages'
    # Validate the code and native runtime that will actually be imported.
    with ZipFile(wheels[0]) as archive:
        for name in archive.namelist():
            if name.startswith('openvino/') and name.lower().endswith(('.dll', '.pyd', '.py')):
                if sha256((packages/name).read_bytes()).digest() != sha256(archive.read(name)).digest():
                    raise ValueError(f'Installed Intel runtime differs from verified wheel: {name}')
    sys.path.insert(0, str(packages))
    os.environ['OV_TELEMETRY_LEVEL'] = '0'
    import openvino as ov

    if not Path(ov.__file__).resolve().is_relative_to(packages.resolve()):
        raise RuntimeError('Unexpected OpenVINO installation')
    core = ov.Core()
    device = 'GPU.0'
    name = core.get_property(device, 'FULL_DEVICE_NAME')
    if 'Intel' not in name or '770' not in name or 'iGPU' not in name:
        raise RuntimeError(f'Expected Intel UHD 770 integrated GPU, got {name}')
    core.set_property({'CACHE_DIR': str(stage/'cache')})
    model = core.compile_model(str(graph), device,
                               {'INFERENCE_PRECISION_HINT': 'f32', 'PERFORMANCE_HINT': 'LATENCY', 'NUM_STREAMS': '1'})
    devices = model.get_property('EXECUTION_DEVICES')
    precision = model.get_property('INFERENCE_PRECISION_HINT')
    if list(devices) != [device] or (precision != ov.Type.f32 and str(precision).lower() not in ('f32', 'float32')):
        raise RuntimeError(f'Unexpected compute placement or precision: {devices}, {precision}')
    array = np.empty((1, 4, 160, 160), np.float32)
    request = model.create_infer_request()
    request.set_input_tensor(ov.Tensor(array, shared_memory=True))
    logits = request.get_output_tensor().data
    if tuple(logits.shape) != (1, 1, 160, 160) or logits.dtype != np.float32:
        raise ValueError('Unexpected Intel model output')

    def probability(planes):
        np.divide(planes, np.float32(255.), out=array[0], dtype=np.float32)
        request.infer()
        return torch.from_numpy(logits[0, 0]).sigmoid().numpy()

    net = SimpleNamespace(_soma_probability=probability)
    return (lambda gray, box: infer_fast(net, gray, box)), dict(
        device=name, execution_devices=devices, precision=str(precision), openvino_version=ov.__version__,
        wheel_sha256=WHEEL_SHA, onnx_sha256=ONNX_SHA)
