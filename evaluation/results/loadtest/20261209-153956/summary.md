# Hub load test

| N | pub msg/s | loss % | hub CPU % | CPU max % | mosq %core | telegraf %core | influxd %core | mem used MB | mem avail min MB | mosq in/s | telegraf writes/s | influx points/s | write ms | e2e p50 s | e2e p95 s | gen lag p99 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0 | - | - | - | - | - | - | - | - | 7.1 | - | - | - | - | - | - |
| 1 | 1.0 | 0.00 | - | - | - | - | - | - | - | 8.0 | - | - | - | 0.655 | 0.918 | 0.002 |
| 10 | 10.0 | 0.00 | - | - | - | - | - | - | - | 16.1 | - | - | - | 0.518 | 0.912 | 0.002 |
| 50 | 50.0 | 76.88 | - | - | - | - | - | - | - | 53.2 | - | - | - | - | - | 0.002 |
| 100 | 100.0 | 87.83 | - | - | - | - | - | - | - | 101.6 | - | - | - | - | - | 0.015 |

Saturation criteria: hub CPU > 80 %, MemAvailable < 100 MB, loss > 1 %, end-to-end p95 > 1 s.

**Saturation N: 50** (measured): loss 76.9% > 1%
- N = 50: loss 76.9% > 1%
- N = 100: loss 87.8% > 1%
