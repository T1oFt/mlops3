# Load Test Report

| Scenario | Service | Models | Samples/Request | Requests | Failures | Fail Ratio | Processed Samples | Avg Latency, ms | p95, ms | Max, ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native_bert_100samples | native | bert | 100 | 362 | 0 | 0.0000 | 36200 | 696.71 | 790 | 869.12 |
| native_bert_1samples | native | bert | 1 | 1867 | 0 | 0.0000 | 1867 | 33.61 | 61 | 284.28 |
| native_lr_100samples | native | lr | 100 | 2243 | 0 | 0.0000 | 224300 | 5.69 | 7 | 214.83 |
| native_lr_1samples | native | lr | 1 | 2278 | 0 | 0.0000 | 2278 | 4.99 | 6 | 192.98 |
| native_lr_bert_100samples | native | lr, bert | 100 | 634 | 0 | 0.0000 | 63400 | 343.75 | 640 | 828.01 |
| native_lr_bert_1samples | native | lr, bert | 1 | 2038 | 0 | 0.0000 | 2038 | 20.39 | 48 | 217.86 |

## Totals

- Requests: 9422
- Failures: 0
- Processed samples: 330083