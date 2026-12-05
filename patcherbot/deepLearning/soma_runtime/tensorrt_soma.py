"""Isolated TensorRT execution for a verified native soma graph, with no driver or package installation."""
from functools import lru_cache
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import sys

import torch


STAGING=Path('D:/Neuron_Detection_Experiments/soma_tensorrt_20261205')
DLL_HANDLES=[]
SELECTED={'original160':('f5ea5a45aec0aa2579beb0551a57aef8ddd3df118fd4350491bad3428c437ca0',160),
          'adapted128':('2e7d91182565ad95d8274a5df2b9131c7e7857d6ea8a41897b611e5c2769f69a',128)}


@lru_cache(maxsize=1)
def bindings(packages):
    packages=Path(packages).resolve()
    dll=next(packages.rglob('nvinfer_10.dll'),None)
    if dll is None:raise RuntimeError(f'Missing isolated TensorRT 10 library in {packages}')
    for directory in (dll.parent,Path(torch.__file__).parent/'lib'):
        DLL_HANDLES.append(os.add_dll_directory(str(directory)))
    sys.path.insert(0,str(packages))
    failures=[]
    try:
        for name in ('tensorrt_bindings','tensorrt','tensorrt_cu12_bindings'):
            try:
                module=importlib.import_module(name)
            except (ImportError,OSError) as exc:
                failures.append(str(exc))
                continue
            if (hasattr(module,'Builder') and str(module.__version__).startswith('10.7.')
                    and Path(module.__file__).resolve().is_relative_to(packages)):
                return module
    finally:
        sys.path.remove(str(packages))
    raise RuntimeError(f'Could not load staged TensorRT 10.7 bindings: {failures}')


class TensorRTLogits(torch.nn.Module):
    """One fixed engine context and fixed device pointers per captured native CUDA graph."""
    def __init__(self,engine_path,model,precision='fp32',device='cuda:0'):
        super().__init__()
        plan=Path(engine_path);meta=json.loads(plan.with_suffix('.json').read_bytes())
        fingerprint,size=SELECTED[model];serialized=plan.read_bytes()
        if (sha256(serialized).hexdigest()!=meta['engine_sha256'] or meta['checkpoint_sha256']!=fingerprint or
                meta['model']!=model or meta['size']!=size or meta['precision']!=precision):
            raise ValueError('Incompatible TensorRT engine manifest')
        self.device=torch.device(device)
        trt=bindings(plan.parent.parent/'packages')
        if str(trt.__version__)!=meta['tensorrt'] or list(torch.cuda.get_device_capability(self.device))!=meta['sm']:
            raise ValueError('TensorRT version or device capability differs from the engine build')
        self.logger=trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger,'')
        self.runtime=trt.Runtime(self.logger)
        self.engine=self.runtime.deserialize_cuda_engine(serialized)
        if self.engine is None:raise RuntimeError('Could not load TensorRT plan')
        self.context=self.engine.create_execution_context()
        if self.context is None:raise RuntimeError('Could not create TensorRT execution context')
        self.marker=torch.nn.Parameter(torch.empty(0,device=self.device),requires_grad=False)
        self.inputs=torch.empty((1,4,size,size),device=self.device)
        self.output=torch.empty((1,1,size,size),device=self.device)
        for name,tensor in [('input',self.inputs),('output',self.output)]:
            if (tuple(self.engine.get_tensor_shape(name))!=tuple(tensor.shape) or
                    self.engine.get_tensor_dtype(name)!=trt.float32 or not self.context.set_tensor_address(name,tensor.data_ptr())):
                raise ValueError(f'Incorrect static binding for {name}')
        self.eval()

    def forward(self,inputs):
        self.inputs.copy_(inputs)
        if not self.context.execute_async_v3(torch.cuda.current_stream(self.device).cuda_stream):
            raise RuntimeError('TensorRT enqueue failed')
        return self.output


def prepare_tensorrt(model,precision='fp32',root=STAGING,device='cuda:0',sparse=False,replay_priority=None):
    plan=Path(root)/'engines'/f'{model}_{precision}.engine'
    with torch.cuda.device(device):
        net=TensorRTLogits(plan,model,precision,device)
        if model=='original160' and not sparse:
            if __package__:from .gpu_soma import prepare_native_cuda
            else:from gpu_soma import prepare_native_cuda
            return prepare_native_cuda(net)
        if __package__:from .subfield_soma import NativeSubfieldSoma
        else:from subfield_soma import NativeSubfieldSoma
        return NativeSubfieldSoma(net,1280,SELECTED[model][1],device=device,sparse=sparse,replay_priority=replay_priority)
