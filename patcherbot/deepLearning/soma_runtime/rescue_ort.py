"""Pinned original160 FP32 CPU session used only inside an opt-in isolated worker."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ONNX_SHA='34ae480446d8a0a04c3012c61026f7cfde7254caea57733f635cc253b706c48e'
CHECKPOINT_SHA='89090a33f8329157c9f8f1f0c88c6113f974fb4c91edfcaaf18a5717b26bfd14'


def cpu_infer(path,threads):
    import json
    import onnxruntime as ort
    import torch
    from fast_soma import infer_fast
    path=Path(path)
    meta=json.loads(path.with_name('original160_export.json').read_bytes())
    if (sha256(path.read_bytes()).hexdigest()!=ONNX_SHA or meta['onnx_sha256']!=ONNX_SHA or
        meta['source_sha256']!=CHECKPOINT_SHA or meta['grid']!=160):
        raise ValueError('Unexpected original160 FP32 rescue graph or checkpoint')
    so=ort.SessionOptions()
    so.intra_op_num_threads=threads
    so.inter_op_num_threads=1
    so.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry('session.intra_op.allow_spinning','0')
    so.add_session_config_entry('session.inter_op.allow_spinning','0')
    session=ort.InferenceSession(str(path),sess_options=so,providers=['CPUExecutionProvider'])
    if session.get_providers()!=['CPUExecutionProvider'] or session.get_inputs()[0].shape!=[1,4,160,160]:
        raise ValueError('Unexpected rescue provider or tensor shape')
    array=np.empty((1,4,160,160),np.float32)
    def probability(planes):
        np.divide(planes,np.float32(255.),out=array[0],dtype=np.float32)
        logits=session.run(['logits'],{'image':array})[0]
        return torch.from_numpy(logits[0,0]).sigmoid().numpy()
    net=SimpleNamespace(_soma_probability=probability)
    def infer(gray,box):
        return infer_fast(net,gray,box)
    return infer


def torch_channels_last(path,threads):
    import torch
    from fast_soma import infer_fast
    torch.set_num_threads(threads)
    model=torch.jit.load(str(path),map_location='cpu').eval().to(memory_format=torch.channels_last)
    def probability(planes):
        tensor=torch.from_numpy(planes[None]).to(dtype=torch.float32,memory_format=torch.channels_last)
        return model(tensor.div_(255.)).sigmoid()[0,0].numpy()
    net=SimpleNamespace(_soma_probability=probability)
    return lambda gray,box:infer_fast(net,gray,box)
