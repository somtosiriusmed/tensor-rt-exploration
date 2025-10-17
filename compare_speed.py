import torch
import torch.nn as nn
import time
import numpy as np
import onnx
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

# -----------------------------
# 1. Define and Export PyTorch Model
# -----------------------------
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 16 * 16, 512)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.pool(self.relu2(self.conv2(self.relu1(self.conv1(x)))))
        x = x.view(x.size(0), -1)
        x = self.relu3(self.fc1(x))
        return self.fc2(x)

model = MyModel().eval()
dummy_input = torch.randn(1, 3, 32, 32)
torch.onnx.export(model, dummy_input, "model.onnx", input_names=["input"], output_names=["output"], opset_version=13)

# -----------------------------
# 2. Build TensorRT Engine
# -----------------------------
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, TRT_LOGGER)

with open("model.onnx", "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise RuntimeError("Failed to parse ONNX model")

config = builder.create_builder_config()
config.max_workspace_size = 1 << 30
engine = builder.build_engine(network, config)
context = engine.create_execution_context()

# -----------------------------
# 3. Allocate Buffers
# -----------------------------
input_data = np.random.randn(1, 3, 32, 32).astype(np.float32)
output_data = np.empty((1, 10), dtype=np.float32)

d_input = cuda.mem_alloc(input_data.nbytes)
d_output = cuda.mem_alloc(output_data.nbytes)

# -----------------------------
# 4. Benchmark PyTorch
# -----------------------------
num_iter = 100
start = time.time()
with torch.no_grad():
    for _ in range(num_iter):
        _ = model(torch.randn(1, 3, 32, 32))
end = time.time()
pytorch_fps = num_iter / (end - start)
print(f"⚡ PyTorch FPS: {pytorch_fps:.2f}")

# -----------------------------
# 5. Benchmark TensorRT
# -----------------------------
start = time.time()
for _ in range(num_iter):
    cuda.memcpy_htod(d_input, input_data)
    context.execute_v2([int(d_input), int(d_output)])
    cuda.memcpy_dtoh(output_data, d_output)
end = time.time()
trt_fps = num_iter / (end - start)
print(f"🚀 TensorRT FPS: {trt_fps:.2f}")
print(f"🔄 Speedup: {trt_fps / pytorch_fps:.2f}x")
