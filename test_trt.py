import pycuda.autoinit
import tensorrt as trt
import numpy as np
import pycuda.driver as cuda

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

with open("resnet50.plan", "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
    engine = runtime.deserialize_cuda_engine(f.read())

context = engine.create_execution_context()
input_data = np.random.random_sample((1,3,224,224)).astype(np.float32)
d_input = cuda.mem_alloc(input_data.nbytes)
d_output = cuda.mem_alloc(1000*4)
cuda.memcpy_htod(d_input, input_data)
context.execute_v2([int(d_input), int(d_output)])
output_data = np.empty(1000, dtype=np.float32)
cuda.memcpy_dtoh(output_data, d_output)

print("✅ TensorRT inference ran successfully")
