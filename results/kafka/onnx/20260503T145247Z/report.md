# Load Test Report

| Scenario | Service | Models | Samples/Request | Requests | Failures | Fail Ratio | Processed Samples | Avg Latency, ms | p95, ms | Max, ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| onnx_bert_100samples | onnx | bert | 100 | 248 | 0 | 0.0000 | 24800 | 1067.29 | 1500 | 1818.58 |
| onnx_bert_1samples | onnx | bert | 1 | 1983 | 0 | 0.0000 | 1983 | 22.88 | 56 | 266.88 |
| onnx_lr_100samples | onnx | lr | 100 | 2224 | 0 | 0.0000 | 222400 | 7.60 | 22 | 150.85 |
| onnx_lr_1samples | onnx | lr | 1 | 2271 | 0 | 0.0000 | 2271 | 4.31 | 6 | 95.53 |
| onnx_lr_bert_100samples | onnx | lr, bert | 100 | 422 | 0 | 0.0000 | 42200 | 572.83 | 1000 | 1481.64 |
| onnx_lr_bert_1samples | onnx | lr, bert | 1 | 2136 | 0 | 0.0000 | 2136 | 11.24 | 30 | 116.33 |

## Totals

- Requests: 9284
- Failures: 0
- Processed samples: 295790