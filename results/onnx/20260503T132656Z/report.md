# Load Test Report

| Scenario | Service | Models | Samples/Request | Requests | Failures | Fail Ratio | Processed Samples | Avg Latency, ms | p95, ms | Max, ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| onnx_bert_100samples | onnx | bert | 100 | 283 | 0 | 0.0000 | 28300 | 929.14 | 1200 | 1398.12 |
| onnx_bert_1samples | onnx | bert | 1 | 2078 | 0 | 0.0000 | 2078 | 19.07 | 47 | 153.86 |
| onnx_lr_100samples | onnx | lr | 100 | 2256 | 0 | 0.0000 | 225600 | 7.34 | 22 | 127.16 |
| onnx_lr_1samples | onnx | lr | 1 | 2299 | 0 | 0.0000 | 2299 | 4.02 | 5 | 78.93 |
| onnx_lr_bert_100samples | onnx | lr, bert | 100 | 453 | 0 | 0.0000 | 45300 | 533.33 | 940 | 1265.54 |
| onnx_lr_bert_1samples | onnx | lr, bert | 1 | 2119 | 0 | 0.0000 | 2119 | 13.32 | 39 | 146.86 |

## Totals

- Requests: 9488
- Failures: 0
- Processed samples: 305696