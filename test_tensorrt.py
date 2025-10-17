import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
print("TensorRT version:", trt.__version__)
print("Logger created:", logger)
