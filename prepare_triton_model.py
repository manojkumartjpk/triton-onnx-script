import os
import json
import shutil

# -------------------------------
# Config (you can change these)
# -------------------------------
MODEL_NAME = "my_model"
MODEL_DIR = "triton_model_repository"
MAX_BATCH_SIZE = 8
INSTANCE_COUNT = 1
PREFERRED_BATCH_SIZES = [1, 2, 4, 8]

# -------------------------------
# Create Triton folder structure
# -------------------------------
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)
model_version_dir = os.path.join(MODEL_DIR, MODEL_NAME, "1")
os.makedirs(model_version_dir, exist_ok=True)

# Copy the ONNX model
shutil.copy("model.onnx", model_version_dir)

# -------------------------------
# Read input.json and output.json
# -------------------------------
def parse_json(file_path, key="inputs"):
    with open(file_path) as f:
        data = json.load(f)
    items = []
    for item in data.get(key, []):
        dtype_map = {"FP32": "TYPE_FP32", "FP16": "TYPE_FP16", "INT32": "TYPE_INT32", "INT64": "TYPE_INT64"}
        dtype = dtype_map.get(item["datatype"], "TYPE_FP32")
        # Remove batch dimension if max_batch_size > 0
        shape = item["shape"][1:] if MAX_BATCH_SIZE > 0 else item["shape"]
        items.append({
            "name": item["name"],
            "dtype": dtype,
            "shape": shape
        })
    return items

inputs = parse_json("input.json", "inputs")
outputs = parse_json("output.json", "outputs")  # make sure output.json uses {"outputs": [...]}

# -------------------------------
# Generate config.pbtxt
# -------------------------------
config_lines = []
config_lines.append(f'name: "{MODEL_NAME}"')
config_lines.append('platform: "onnxruntime_onnx"')
config_lines.append(f"max_batch_size: {MAX_BATCH_SIZE}")

# Inputs
config_lines.append("input [")
for inp in inputs:
    config_lines.append("  {")
    config_lines.append(f'    name: "{inp["name"]}"')
    config_lines.append(f'    data_type: {inp["dtype"]}')
    config_lines.append(f'    dims: {inp["shape"]}')
    config_lines.append("  }")
config_lines.append("]")

# Outputs
config_lines.append("output [")
for out in outputs:
    config_lines.append("  {")
    config_lines.append(f'    name: "{out["name"]}"')
    config_lines.append(f'    data_type: {out["dtype"]}')
    config_lines.append(f'    dims: {out["shape"]}')
    config_lines.append("  }")
config_lines.append("]")

# Dynamic batching
config_lines.append("dynamic_batching {")
config_lines.append(f"  preferred_batch_size: {PREFERRED_BATCH_SIZES}")
config_lines.append("}")

# Instance group
config_lines.append(f"instance_group [ {{ count: {INSTANCE_COUNT} }}]")

# Write config.pbtxt
config_path = os.path.join(MODEL_DIR, MODEL_NAME, "config.pbtxt")
with open(config_path, "w") as f:
    f.write("\n".join(config_lines))

print(f"Triton model repository created at {MODEL_DIR}/{MODEL_NAME}")
print(f"Model version directory: {model_version_dir}")
print(f"config.pbtxt generated at {config_path}")
