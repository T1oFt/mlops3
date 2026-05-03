# Cyberbullying Models

This project is split into four parts:

- `conversion/` for exporting supported models to ONNX
- `services/onnx/` for BentoML inference over ONNX models
- `services/native/` for BentoML inference over native pickle / transformers models
- `loadtest/` for Locust-based load testing, client metrics, and reports
- `loadtest_kafka/` for Kafka-backed load testing, client metrics, and reports

The goal is to compare:

- dependency footprint
- build time
- runtime behavior
- native vs ONNX inference

## Supported Models

- `lr`
  - native pickle
  - ONNX
- `bert`
  - native Hugging Face / transformers
  - ONNX
  - ONNX optimized (`bert_o2`)
  - ONNX quantized (`bert_int8`)

For BERT, the API supports two output modes:

- `binary` by default
- `raw` for original multiclass output

Binary post-processing collapses all cyberbullying classes into `1` and keeps `not_cyberbullying` as `0`.
The active BERT output mode is controlled by the service deployment config.

## Directory Layout

- `conversion/convert_models.py` - conversion entrypoint
- `conversion/requirements.txt` - dependencies needed only for conversion
- `services/onnx/service.py` - BentoML API for ONNX inference
- `services/onnx/requirements.txt` - dependencies for ONNX serving
- `services/native/service.py` - BentoML API for native inference
- `services/native/requirements.txt` - dependencies for native serving
- `loadtest/locustfile.py` - Locust сценарии и client metrics
- `loadtest/run_matrix.py` - прогон всей матрицы сценариев и генерация отчёта
- `loadtest/report.py` - сбор markdown/json отчёта
- `loadtest_kafka/locustfile.py` - Kafka-backed Locust сценарии и client metrics
- `loadtest_kafka/run_matrix.py` - Kafka-backed прогон матрицы сценариев и генерация отчёта

## Conversion

Convert all supported models:

```bash
python3 conversion/convert_models.py --family all
```

Convert only BERT:

```bash
python3 conversion/convert_models.py --family bert
```

This exports three ONNX variants:

- `onnx_models/bert`
- `onnx_models/bert_o2`
- `onnx_models/bert_int8`

Conversion requirements are isolated in:

- `conversion/requirements.txt`

## Deployment Config

Two separate deployment configs are used:

- `services/onnx/deployment.yaml`
- `services/native/deployment.yaml`

Edit them to control which models and formats are loaded by each service.

## Docker Compose

Run both APIs:

```bash
docker compose up --build
```

Ports:

- ONNX service: `http://localhost:3000`
- Native service: `http://localhost:3001`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3002`

Run load testing in the `loadtest` profile:

```bash
docker compose --profile loadtest up --build loadtest
```

The load test container writes scenario outputs to `loadtest/results/` and exports client metrics on `http://localhost:9101/metrics`.

## API

Both services expose the same routes:

- `POST /predict`
- `POST /models`

### Request Shape

```json
{
  "model": "bert",
  "samples": ["you are terrible"]
}
```

### `/models`

```bash
curl -X POST http://localhost:3000/models
curl -X POST http://localhost:3001/models
```

## BentoML Local Serve

If you want to run a single service without Docker:

```bash
MODEL_DEPLOYMENT_CONFIG=services/onnx/deployment.yaml bentoml serve services.onnx.service:OnnxGateway --host 0.0.0.0 --port 3000
```

or for native:

```bash
MODEL_DEPLOYMENT_CONFIG=services/native/deployment.yaml bentoml serve services.native.service:NativeGateway --host 0.0.0.0 --port 3000
```

## Request Matrix

### ONNX service

- `lr + onnx`
- `bert + onnx`
- `bert_o2 + onnx`
- `bert_int8 + onnx`

Example:

```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bert",
    "samples": ["you are disgusting"]
  }'
```

Use the `bert_output_default` field in `services/onnx/deployment.yaml` to switch between `binary` and `raw`.

The ONNX load test matrix also includes a dedicated comparison scenario for:

- `bert`
- `bert_o2`
- `bert_int8`

This comparison scenario runs both `1 sample/request` and `100 samples/request` so you can compare latency and throughput on the same input shape.

### Native service

- `lr + pickle`
- `bert + transformers`

Example:

```bash
curl -X POST http://localhost:3001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bert",
    "samples": ["you are disgusting"]
  }'
```

Use the `bert_output_default` field in `services/native/deployment.yaml` to switch between `binary` and `raw`.

## Notes

- The ONNX service only loads ONNX model formats.
- The native service only loads pickle / transformers formats.
- The Dockerfiles install and generate `en_US.UTF-8` to avoid the ONNX Runtime locale error on startup.
- Both services expose BentoML default metrics at `/metrics`.
- Custom inference metrics are exported as `mlops3_inference_requests_total` and `mlops3_inference_duration_seconds`.
- Sample throughput is exported as `mlops3_processed_samples_total` and counts how many items from `samples` were processed.
- Grafana shows the exact sample count over a 5 minute window via `increase(mlops3_processed_samples_total[5m])`.
- Grafana is pre-provisioned with Prometheus as a datasource and a starter dashboard in `observability/grafana/dashboards/mlops3.json`.
- Load test client metrics are exported as `mlops3_loadtest_requests_total`, `mlops3_loadtest_samples_total`, and `mlops3_loadtest_request_duration_seconds`.
- The load test report is generated as `loadtest/results/<timestamp>/report.md` plus a JSON summary next to it.

## Load Testing

The load test matrix covers:

- 1 model, 1 sample/request
- 2 models together, 1 sample/request
- 1 model, 100 samples/request
- 2 models together, 100 samples/request

For the ONNX service that means:

- `lr`
- `bert`
- `bert_o2`
- `bert_int8`
- `lr + bert`

For the native service that means:

- `lr`
- `bert`
- `lr + bert`

The default load test runner executes the full matrix for the selected target.

Examples:

```bash
# Run the whole ONNX matrix locally
python3 -m loadtest.run_matrix --target onnx --output-dir loadtest/results/onnx

# Run the whole native matrix locally
python3 -m loadtest.run_matrix --target native --output-dir loadtest/results/native

# Run both matrices locally
python3 -m loadtest.run_matrix --target all --output-dir loadtest/results/all
```

Each scenario writes:

- Locust HTML report
- Locust CSV stats
- JSON summary for the consolidated markdown report

## Kafka-Backed Variant

The Kafka-backed version stays separate from the direct HTTP version.
It uses Kafka as the data source for load-test payloads and keeps the existing HTTP services unchanged.

It adds:

- `apache/kafka` in KRaft mode, without ZooKeeper
- Kafka UI for browsing topics and records
- `loadtest_kafka/` as the Kafka-backed test runner

Start the Kafka stack together with the existing services:

```bash
docker compose -f docker-compose.yaml -f docker-compose.kafka.yaml --profile kafka up --build
```

Useful URLs:

- Kafka UI: `http://localhost:8080`
- Kafka broker: `localhost:9092`

Kafka-backed load testing examples:

```bash
# Run the Kafka-backed ONNX matrix locally
python3 -m loadtest_kafka.run_matrix --target onnx --output-dir loadtest_kafka/results/onnx

# Run the Kafka-backed native matrix locally
python3 -m loadtest_kafka.run_matrix --target native --output-dir loadtest_kafka/results/native

# Run both Kafka-backed matrices locally
python3 -m loadtest_kafka.run_matrix --target all --output-dir loadtest_kafka/results/all
```

Kafka-backed client metrics are exported on the Kafka load-test container and can be scraped by Prometheus at `loadtest-kafka:9102/metrics` when the Kafka compose file is enabled.
