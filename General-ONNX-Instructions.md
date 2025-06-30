# Introduction

While the main readme covers how to use ArtCNN via either mpv or VapourSynth, some might want to use the provided ONNX models elsewhere. This page aims to cover the main use-cases regarding how to use and combine the ArtCNN models.

# ONNX Runtime

ONNX Runtime, often called "ORT", is an inference engine that centralises different execution providers. An execution provider can be added to the project to target a different kind of hardware or a different platform. Popular choices include Nvidia's TensorRT, AMD's MIGraphX and Microsoft's DirectML.

Since DirectML works on any GPU that supports DirectX 12, all examples below will default to it.

> [!IMPORTANT]
> DirectML is only supported on Windows 10/11. You'll need to switch to a different execution provider to run the examples below on a different platform.

# Luma Doubling

Luma doubling is the main use-case of the base ArtCNN models. The main difference between a RGB model and a Luma model is that the latter only expects a single input channel, and only outputs a single input channel as well. The code below shows how this can be done:

```python
import onnxruntime as ort
import numpy as np
import cv2
from pathlib import Path

# Load your ONNX model using DirectML
models_dir = Path("E:/Code/artcnn/ONNX")
model = "ArtCNN_R16F96.onnx"
model = models_dir / model
session = ort.InferenceSession(model, providers=["DmlExecutionProvider"])

# Get model input details
input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
input_type = session.get_inputs()[0].type
print("Input name:", input_name)
print("Input shape:", input_shape)
print("Input type:", input_type)

# Load input
input = cv2.imread("./input.png", cv2.IMREAD_COLOR) # Loading "input.png" as forced BGR
input = cv2.cvtColor(input, cv2.COLOR_BGR2GRAY, 0) # Converting from BGR to Grayscale
input = np.array(input).astype(np.float32) / 255.0 # Casting to Float and scaling between [0.0, 1.0]
input = np.clip(input, 0.0, 1.0) # Clipping to ensure range is within [0.0, 1.0]
input = np.expand_dims(input, axis=0) # Adding Channel dimension
input = np.expand_dims(input, axis=0) # Adding Batch dimension

# Run inference
pred = session.run(None, {input_name: input})
print("Output:", pred)

# Save output
pred = np.squeeze(pred) # Remove unnecessary dimensions
pred = pred * 255.0 # Scale back to [0.0, 255.0]
pred = np.squeeze((np.around(pred)).astype(np.uint8)) # Round and cast to uint8
cv2.imwrite(f"./{Path(model).stem}.png", pred) # Write PNG in the same directory
```

# Chroma Doubling

ArtCNN offers chroma models that can be used to reconstruct chroma coming from 4:2:0 subsampling. Here, we must: 
1. Upscale chroma with bilinear to match luma in spatial resolution.
2. Feed the resulting YCbCr image to the model.

> [!IMPORTANT]
> The external scaling step is necessary so the model doesn't have to take chroma location into account. You're expected to fix chroma location with the scaling step, before feeding the image to the model.
> Additionally, the models are trained with Rec. 709 YCbCr images.