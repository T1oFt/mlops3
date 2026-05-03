# Load Test Report

| Scenario | Service | Models | Samples/Request | Requests | Failures | Fail Ratio | Processed Samples | Avg Latency, ms | p95, ms | Max, ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| onnx_bert_100samples | onnx | bert | 100 | 253 | 0 | 0.0000 | 25300 | 1054.55 | 1400 | 1463.19 |
| onnx_bert_1samples | onnx | bert | 1 | 2006 | 0 | 0.0000 | 2006 | 21.67 | 53 | 190.91 |
| onnx_bert_int8_100samples | onnx | bert_int8 | 100 | 373 | 0 | 0.0000 | 37300 | 673.28 | 920 | 1208.96 |
| onnx_bert_int8_1samples | onnx | bert_int8 | 1 | 2158 | 0 | 0.0000 | 2158 | 11.49 | 28 | 134.28 |
| onnx_bert_o2_100samples | onnx | bert_o2 | 100 | 264 | 0 | 0.0000 | 26400 | 1006.81 | 1200 | 1415.29 |
| onnx_bert_o2_1samples | onnx | bert_o2 | 1 | 2035 | 0 | 0.0000 | 2035 | 18.88 | 47 | 139.75 |
| onnx_lr_100samples | onnx | lr | 100 | 2213 | 0 | 0.0000 | 221300 | 8.16 | 23 | 124.44 |
| onnx_lr_1samples | onnx | lr | 1 | 2300 | 0 | 0.0000 | 2300 | 4.55 | 6 | 128.65 |

## Totals

- Requests: 11602
- Failures: 0
- Processed samples: 318799