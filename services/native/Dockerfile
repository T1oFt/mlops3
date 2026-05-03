FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    LANGUAGE=en_US:en

RUN apt-get update \
    && apt-get install -y --no-install-recommends locales \
    && rm -rf /var/lib/apt/lists/* \
    && sed -i '/en_US.UTF-8/s/^# //g' /etc/locale.gen \
    && locale-gen

COPY services/native/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /tmp/requirements.txt

COPY model_artifacts.py /app/model_artifacts.py
COPY deployment_config.py /app/deployment_config.py
COPY model_inference.py /app/model_inference.py
COPY services/__init__.py /app/services/__init__.py
COPY services/native /app/services/native

EXPOSE 3000

CMD ["bentoml", "serve", "services.native.service:NativeGateway", "--host", "0.0.0.0", "--port", "3000"]
