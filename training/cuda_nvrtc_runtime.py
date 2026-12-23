"""Minimal checked NVRTC/driver bridge using the CUDA runtime bundled with Torch.
No compiler installation, fast-math, implicit host copies, or hidden sync.
"""
import ctypes as C
import os
from pathlib import Path
import torch

class Runtime:
    def __init__(self):
        torch.cuda.init()
        self.context_anchor=torch.empty(1,device='cuda')
        torch.cuda.current_stream()
        lib=Path(torch.__file__).resolve().parent/'lib'
        self.dll_dir=os.add_dll_directory(str(lib))
        self.nv=C.CDLL(str(lib/'nvrtc64_120_0.dll'))
        self.driver=C.WinDLL('nvcuda.dll')
        self.nv.nvrtcCreateProgram.argtypes=[C.POINTER(C.c_void_p),C.c_char_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p]
        self.nv.nvrtcCompileProgram.argtypes=[C.c_void_p,C.c_int,C.POINTER(C.c_char_p)]
        for name in ['nvrtcGetProgramLogSize','nvrtcGetPTXSize']:
            getattr(self.nv,name).argtypes=[C.c_void_p,C.POINTER(C.c_size_t)]
        for name in ['nvrtcGetProgramLog','nvrtcGetPTX']:
            getattr(self.nv,name).argtypes=[C.c_void_p,C.c_void_p]
        self.nv.nvrtcDestroyProgram.argtypes=[C.POINTER(C.c_void_p)]
        self.driver.cuModuleLoadData.argtypes=[C.POINTER(C.c_void_p),C.c_void_p]
        self.driver.cuModuleGetFunction.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]
        self.driver.cuLaunchKernel.argtypes=[C.c_void_p]+[C.c_uint]*7+[C.c_void_p,C.c_void_p,C.c_void_p]
        self.modules=[];self.functions={}

    @staticmethod
    def check(code,context):
        if code:raise RuntimeError(f'{context} returned CUDA/NVRTC error{code}')

    def compile(self,source):
        program=C.c_void_p()
        self.check(self.nv.nvrtcCreateProgram(C.byref(program),source.encode(),b'kernel.cu',0,None,None),'create')
        major,minor=torch.cuda.get_device_capability()
        options=[f'--gpu-architecture=compute_{major}{minor}'.encode(),b'--std=c++14',b'--fmad=false']
        opts=(C.c_char_p*len(options))(*options)
        try:
            status=self.nv.nvrtcCompileProgram(program,len(options),opts)
            n=C.c_size_t();self.check(self.nv.nvrtcGetProgramLogSize(program,C.byref(n)),'log size')
            log=C.create_string_buffer(n.value);self.check(self.nv.nvrtcGetProgramLog(program,log),'get log')
            if status:raise RuntimeError(log.value.decode(errors='replace'))
            self.check(self.nv.nvrtcGetPTXSize(program,C.byref(n)),'PTX size')
            ptx=C.create_string_buffer(n.value);self.check(self.nv.nvrtcGetPTX(program,ptx),'get PTX')
            module=C.c_void_p();self.check(self.driver.cuModuleLoadData(C.byref(module),ptx),'module load')
            self.modules.append(module)
            return module,log.value.decode(errors='replace'),bytes(ptx)
        finally:self.check(self.nv.nvrtcDestroyProgram(C.byref(program)),'destroy program')

    def launch(self,module,name,arguments,threads,block=128):
        key=(module.value,name)
        if key not in self.functions:
            function=C.c_void_p();self.check(self.driver.cuModuleGetFunction(C.byref(function),module,name.encode()),'get function')
            self.functions[key]=function
        values=[C.c_void_p(v.data_ptr()) if isinstance(v,torch.Tensor) else v for v in arguments]
        assert all(isinstance(v,(C.c_void_p,C.c_int,C.c_longlong,C.c_double)) for v in values)
        ptrs=(C.c_void_p*len(values))(*[C.cast(C.byref(v),C.c_void_p) for v in values])
        stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.functions[key],(threads+block-1)//block,1,1,block,1,1,0,stream,ptrs,None),'launch')

if __name__=='__main__':
    import json,hashlib
    r=Runtime();module,log,ptx=r.compile('extern "C" __global__ void probe(const long long* x,long long* y){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<257)y[i]=(x[i]*-32767LL)>>14;}')
    x=torch.arange(-128,129,device='cuda',dtype=torch.int64);y=torch.empty_like(x)
    r.launch(module,'probe',[x,y],257)
    torch.cuda.synchronize()
    assert torch.equal(y.cpu(),(x.cpu()*-32767)>>14)
    out={'status':'NVRTC_DRIVER_INTEGER_KERNEL_PARITY_PASS','torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),
         'cases':257,'negative_arithmetic_shift':True,'ptx_sha256':hashlib.sha256(ptx).hexdigest(),
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'compile_log':log,
         'scope':'Infrastructure check only; no EEG training speed or algorithm parity claim'}
    (Path(__file__).parent/'cuda_nvrtc_preflight.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out))
