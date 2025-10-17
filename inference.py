import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# Load the engine
with open("resnet50.plan", "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
    engine = runtime.deserialize_cuda_engine(f.read())

# Create context
context = engine.create_execution_context()

# Prepare input
input_shape = (1, 3, 224, 224)
input_data = np.random.random_sample(input_shape).astype(np.float32)

# Allocate GPU memory
d_input = cuda.mem_alloc(input_data.nbytes)
d_output = cuda.mem_alloc(1000 * 4)  # resnet50 outputs 1000 classes

cuda.memcpy_htod(d_input, input_data)

# Run inference
context.execute_v2([int(d_input), int(d_output)])

# Copy output back
output_data = np.empty(1000, dtype=np.float32)
cuda.memcpy_dtoh(output_data, d_output)

print("✅ Inference output:", output_data[:10])
