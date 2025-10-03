# Use Triton base image
ARG TRITON_VERSION=12.1.1
FROM nvcr.io/nvidia/tritonserver:${TRITON_VERSION}-py3

# Optional ONNX Runtime installation
ARG INSTALL_ONNXRUNTIME=false
RUN if [ "$INSTALL_ONNXRUNTIME" = "true" ]; then \
        pip install onnxruntime-gpu==1.18.1; \
    fi

# Copy model repository
COPY triton_model_repository /models

# Set Triton environment variables
ENV MODEL_REPOSITORY=/models

# Expose default Triton ports
EXPOSE 8000 8001 8002

# Run Triton
ENTRYPOINT ["tritonserver", "--model-repository=/models", "--strict-model-config=false"]
