import tritonclient.http as httpclient
import numpy as np

client = httpclient.InferenceServerClient(url="localhost:8000")

inputs = [httpclient.InferInput("input", [1,3,224,224], "FP32")]
inputs[0].set_data_from_numpy(np.random.rand(1,3,224,224).astype(np.float32))

outputs = [httpclient.InferRequestedOutput("output")]

results = client.infer(model_name="my_model", inputs=inputs, outputs=outputs)
print(results.as_numpy("output"))