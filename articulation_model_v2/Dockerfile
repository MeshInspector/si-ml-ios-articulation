FROM public.ecr.aws/lambda/python:3.12
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODEL_ASSETS_ROOT=/var/task/articulation_model_v2/model_assets \
    LOG_LEVEL=INFO
COPY requirements.txt requirements-torch.txt /tmp/build/
RUN python -m pip install --no-cache-dir -r /tmp/build/requirements.txt && \
    python -m pip install --no-cache-dir -r /tmp/build/requirements-torch.txt && \
    python -m pip check && \
    python -c "import cv2, importlib.metadata as m, numpy, PIL, torch, torchvision; assert torch.__version__ == '2.8.0+cpu'; assert torchvision.__version__ == '0.23.0+cpu'; assert torch.version.cuda is None; assert numpy.__version__ == '2.2.6'; assert PIL.__version__ == '12.1.1'; assert cv2.__version__ == '4.12.0'; assert m.version('opencv-python-headless') == '4.12.0.88'; assert m.version('jsonschema') == '4.25.1'"
COPY __init__.py _defaults.py schemas.py lambda_handler.py service.py ${LAMBDA_TASK_ROOT}/articulation_model_v2/
COPY runtime/ ${LAMBDA_TASK_ROOT}/articulation_model_v2/runtime/
COPY model_assets/ ${LAMBDA_TASK_ROOT}/articulation_model_v2/model_assets/
RUN python -c "from articulation_model_v2.runtime.model_loader import get_runtime; import torch; r=get_runtime(); assert torch.version.cuda is None; assert next(r.model.parameters()).device.type == 'cpu'"
CMD ["articulation_model_v2.lambda_handler.handler"]
