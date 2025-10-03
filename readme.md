# Triton ONNX Model Deployment

This guide helps you prepare your ONNX model for Triton Inference Server, build a Docker image, and run it. It also supports optional installation of `onnxruntime-gpu==1.18.1`.

---

## Step 1: Prepare the Triton Model Repository

Place your `model.onnx`, `input.json`, and `output.json` in the same folder as the script. Then run:

```bash
python prepare_triton_model.py
```

This will create a Triton-compatible folder structure:

```
triton_model_repository/
└── my_model/
    ├── config.pbtxt
    └── 1/
        └── model.onnx
```

---

## Step 2: Build the Docker Image

Build the image with Triton base (version configurable via `TRITON_VERSION` in the Dockerfile).

### Without ONNX Runtime GPU:

```bash
docker build -t my_triton_model .
```

### With ONNX Runtime GPU (optional):

```bash
docker build --build-arg INSTALL_ONNXRUNTIME=true -t my_triton_model_onnx .
```

---

## Step 3: Run the Docker Container

Run Triton Inference Server with GPU support and expose the default ports:

```bash
docker run --gpus all -p 8000:8000 -p 8001:8001 -p 8002:8002 my_triton_model
```

* `8000` — HTTP/REST API
* `8001` — gRPC API
* `8002` — Metrics

---

## Step 4: Verify the Server

After running the container, you can check the Triton server status:

```bash
curl -v localhost:8000/v2/health/ready
```

A response of `200 OK` means the server is ready to serve models.

---

## Notes

* Ensure your `input.json` and `output.json` files follow Triton input/output JSON format. Example input:

```json
{
  "inputs": [
    {
      "name": "input",
      "shape": [1,3,224,224],
      "datatype": "FP32",
      "data": [[[ ... ]]]
    }
  ]
}
```

Example output:

```json
{
  "outputs": [
    {
      "name": "output",
      "shape": [1,1000],
      "datatype": "FP32"
    }
  ]
}
```

* `config.pbtxt` will be automatically generated based on these files.
* Triton version is configurable via the `TRITON_VERSION` ARG in the Dockerfile.
* The folder structure is crucial for Triton to load the model correctly.

---

## Optional: Run Inference from Python (inference_checker.py, requirements.txt)

You can use Triton’s Python client to test your model:

```python
import tritonclient.http as httpclient
import numpy as np

client = httpclient.InferenceServerClient(url="localhost:8000")

inputs = [httpclient.InferInput("input", [1,3,224,224], "FP32")]
inputs[0].set_data_from_numpy(np.random.rand(1,3,224,224).astype(np.float32))

outputs = [httpclient.InferRequestedOutput("output")]

results = client.infer(model_name="my_model", inputs=inputs, outputs=outputs)
print(results.as_numpy("output"))
```

This allows you to verify that your model is working correctly.
