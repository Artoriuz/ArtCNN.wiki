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

```python
import onnxruntime as ort
import numpy as np
import cv2
from pathlib import Path

def rgb2ycbcr_bt709(image):
    """
    Convert RGB image to YCbCr following BT.709 standard.

    Args:
    Image (numpy.ndarray): RGB image with channels last.

    Returns:
    Image (numpy.ndarray): YCbCr image with channels last.
    """
    y  = np.dot(image, np.array([0.2126, 0.7152, 0.0722]))
    cb = np.dot(image, np.array([-0.114572, -0.385428, 0.5])) + 0.5
    cr = np.dot(image, np.array([0.5, -0.454153, -0.045847])) + 0.5

    ycbcr_image = np.stack((y, cb, cr), axis=-1, dtype=np.float32)
    ycbcr_image = np.clip(ycbcr_image, 0.0, 1.0)

    return ycbcr_image

def ycbcr2rgb_bt709(image):
    """
    Convert YCbCr image to RGB following BT.709 standard.

    Args:
    Image (numpy.ndarray): YCbCr image with channels last.

    Returns:
    Image (numpy.ndarray): RGB image with channels last.
    """
    image[:, :, 1] = image[:, :, 1] - 0.5
    image[:, :, 2] = image[:, :, 2] - 0.5

    r  = np.dot(image, np.array([1.0, 0.0, 1.5748]))
    g = np.dot(image, np.array([1.0, -0.1873, -0.4681]))
    b = np.dot(image, np.array([1.0, 1.8556, 0.0]))

    rgb_image = np.stack((r, g, b), axis=-1, dtype=np.float32)
    rgb_image = np.clip(rgb_image, 0.0, 1.0)

    return rgb_image

# Load your ONNX model using DirectML
models_dir = Path("E:/Code/artcnn/ONNX")
model = "ArtCNN_R16F96_Chroma.onnx"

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
input = cv2.imread("./reference.png", cv2.IMREAD_COLOR) # Here, we'll load the reference image instead and subsample it
input = cv2.cvtColor(input, cv2.COLOR_BGR2RGB, 0) # Simply channel shuffling to convert from BGR to RGB
input = input.astype(np.float32) / 255.0 # Scaling to [0.0, 1.0]
input = np.clip(input, 0.0, 1.0) # Limiting to [0.0, 1.0] just to make sure
input = rgb2ycbcr_bt709(input) # Converting from RGB to YCbCr
(input_y, input_cb, input_cr) = cv2.split(input) # Splitting into independent arrays
input[:,:,0] = input_y # Luma remains the same, this line is redundant
input_cb = cv2.resize(input_cb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_LINEAR_EXACT) # Downscaling Cb
input_cb = cv2.resize(input_cb, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR_EXACT) # Upscaling Cb back
input[:,:,1] = input_cb # Replacing Cb
input_cr = cv2.resize(input_cr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_LINEAR_EXACT) # Downscaling Cr
input_cr = cv2.resize(input_cr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR_EXACT) # Upscaling Cb back
input[:,:,2] = input_cr # Replacing Cr
input = np.expand_dims(input, axis=0) # Adding batch dimension
input = np.transpose(input, (0, 3, 1, 2)) # Converting from NHWC to NCHW

# Run inference
pred = session.run(None, {input_name: input})
print("Output:", pred)

# Save output
pred = np.squeeze(pred) # Remove unnecessary dimensions
pred = np.transpose(pred, (1, 2, 0)) # Converting from CHW to HWC
pred = np.concatenate((np.expand_dims(input_y, axis=-1), np.squeeze(pred)), axis=-1, dtype=np.float32) # Concatenating input luma back into the image
pred = ycbcr2rgb_bt709(pred) # Converting from YCbCr to RGB
pred = pred * 255.0 # Scaling to [0.0, 255.0]
pred = np.around(pred).astype(np.uint8) # Rounding and casting to uint8
pred = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR, 0) # Converting to BGR before writing
cv2.imwrite(f"./{Path(model).stem}.png", pred) # Writing output
```

# RGB Doubling
There are 2 distinct ways of doubling RGB images with ArtCNN:
1. Putting each channel through the Luma model individually and then merging the result.
2. Converting to YCbCr, doubling Luma with the Luma model, and then using this 4:2:0 intermediate as the input to the Chroma model.

> [!IMPORTANT]
> Using the Luma model on each channel separately tends to create images that score better on distortion metrics. However, doing this comes with channel mismatch artifacts that are perceived as colour bleeding. It's advised to use the Luma->Chroma method to get consistent results.

## RGB doubling using the Luma model on each RGB channel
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
input = cv2.imread("./downscaled.png", cv2.IMREAD_COLOR)
input = np.array(input).astype(np.float32) / 255.0
input = np.clip(input, 0.0, 1.0)

(input_b, input_g, input_r) = cv2.split(input)

input_b = np.expand_dims(input_b, axis=0)
input_b = np.expand_dims(input_b, axis=0)
input_g = np.expand_dims(input_g, axis=0)
input_g = np.expand_dims(input_g, axis=0)
input_r = np.expand_dims(input_r, axis=0)
input_r = np.expand_dims(input_r, axis=0)

# Run inference
pred_b = session.run(None, {input_name: input_b})
print("Output:", pred_b)
pred_g = session.run(None, {input_name: input_g})
print("Output:", pred_g)
pred_r = session.run(None, {input_name: input_r})
print("Output:", pred_r)

# Save output
pred_b = np.array(pred_b)
pred_g = np.array(pred_g)
pred_r = np.array(pred_r)
pred_bgr = np.stack((pred_b, pred_g, pred_r), axis=-1)
pred_bgr = np.squeeze(pred_bgr)

pred_bgr = pred_bgr * 255.0
pred_bgr = np.around(pred_bgr).astype(np.uint8)
cv2.imwrite(f"./{Path(model).stem}_RGB.png", pred_bgr)
```

## RGB doubling using the Luma and Chroma models
```python
import onnxruntime as ort
import numpy as np
import cv2
from pathlib import Path

def rgb2ycbcr_bt709(image):
    """
    Convert RGB image to YCbCr following BT.709 standard.

    Args:
    Image (numpy.ndarray): RGB image with channels last.

    Returns:
    Image (numpy.ndarray): YCbCr image with channels last.
    """
    y  = np.dot(image, np.array([0.2126, 0.7152, 0.0722]))
    cb = np.dot(image, np.array([-0.114572, -0.385428, 0.5])) + 0.5
    cr = np.dot(image, np.array([0.5, -0.454153, -0.045847])) + 0.5

    ycbcr_image = np.stack((y, cb, cr), axis=-1, dtype=np.float32)
    ycbcr_image = np.clip(ycbcr_image, 0.0, 1.0)

    return ycbcr_image

def ycbcr2rgb_bt709(image):
    """
    Convert YCbCr image to RGB following BT.709 standard.

    Args:
    Image (numpy.ndarray): YCbCr image with channels last.

    Returns:
    Image (numpy.ndarray): RGB image with channels last.
    """
    image[:, :, 1] = image[:, :, 1] - 0.5
    image[:, :, 2] = image[:, :, 2] - 0.5

    r  = np.dot(image, np.array([1.0, 0.0, 1.5748]))
    g = np.dot(image, np.array([1.0, -0.1873, -0.4681]))
    b = np.dot(image, np.array([1.0, 1.8556, 0.0]))

    rgb_image = np.stack((r, g, b), axis=-1, dtype=np.float32)
    rgb_image = np.clip(rgb_image, 0.0, 1.0)

    return rgb_image

# Load your ONNX model using DirectML
models_dir = Path("E:/Code/artcnn/ONNX")
model_y = "ArtCNN_R16F96.onnx"
model_cbcr = "ArtCNN_R16F96_Chroma.onnx"

model = models_dir / model_y
session = ort.InferenceSession(model, providers=["DmlExecutionProvider"])

# Get model input details
input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
input_type = session.get_inputs()[0].type

print("Input name:", input_name)
print("Input shape:", input_shape)
print("Input type:", input_type)

# Load input
input = cv2.imread("./downscaled.png", cv2.IMREAD_COLOR)
input = cv2.cvtColor(input, cv2.COLOR_BGR2RGB, 0)
input = np.array(input).astype(np.float32) / 255.0
input = np.clip(input, 0.0, 1.0)
input = rgb2ycbcr_bt709(input)
(input_y, input_cb, input_cr) = cv2.split(input)
input_y = np.expand_dims(input_y, axis=0)
input_y = np.expand_dims(input_y, axis=0)

# Run inference
pred_y = session.run(None, {input_name: input_y})

# Print output
print("Output:", pred_y)

model = models_dir / model_cbcr
session = ort.InferenceSession(model, providers=["DmlExecutionProvider"])

# Get model input details
input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
input_type = session.get_inputs()[0].type

print("Input name:", input_name)
print("Input shape:", input_shape)
print("Input type:", input_type)

input_cb = cv2.resize(input_cb, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR_EXACT)
input_cr = cv2.resize(input_cr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR_EXACT)
input_cb = np.expand_dims(input_cb, axis=0)
input_cr = np.expand_dims(input_cr, axis=0)
input_y = np.expand_dims(np.squeeze(pred_y), axis=0)
input_cbcr = np.concatenate((input_y, input_cb, input_cr), axis=0)
input_cbcr = np.expand_dims(input_cbcr, axis=0)

print(input_cbcr.shape)

# Run inference
pred_cbcr = session.run(None, {input_name: input_cbcr})

# Print output
print("Output:", pred_cbcr)

# Save output
pred_cbcr = np.squeeze(pred_cbcr)
pred_cbcr = np.transpose(pred_cbcr, (1, 2, 0))
pred = np.concatenate((np.expand_dims(np.squeeze(np.array(pred_y)), axis=-1), np.squeeze(pred_cbcr)), axis=-1, dtype=np.float32)
pred = ycbcr2rgb_bt709(pred)
pred = pred * 255.0
pred = np.around(pred).astype(np.uint8)
pred = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR, 0)
cv2.imwrite(f"./{Path(model).stem}_YCbCr.png", pred)
```