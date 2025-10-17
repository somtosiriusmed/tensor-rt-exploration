import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt
import numpy as np

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# Load engine
with open("resnet50.plan", "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
    engine = runtime.deserialize_cuda_engine(f.read())

# Create execution context
context = engine.create_execution_context()

# Allocate device memory
input_shape = (1, 3, 224, 224)
input_data = np.random.random_sample(input_shape).astype(np.float32)

d_input = cuda.mem_alloc(input_data.nbytes)
d_output = cuda.mem_alloc(1000 * 4)  # 1000 classes, float32

cuda.memcpy_htod(d_input, input_data)

# Run inference
context.execute_v2([int(d_input), int(d_output)])

# Copy output back to host
output_data = np.empty(1000, dtype=np.float32)
cuda.memcpy_dtoh(output_data, d_output)

print("✅ Inference output (first 10 values):", output_data[:10])
