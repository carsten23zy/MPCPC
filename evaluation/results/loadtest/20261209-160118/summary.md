# Hub load test

| N | pub msg/s | loss % | hub CPU % | CPU max % | mosq %core | telegraf %core | influxd %core | mem used MB | mem avail min MB | mosq in/s | telegraf writes/s | influx points/s | write ms | e2e p50 s | e2e p95 s | gen lag p99 s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0 | - | 6.5 | 31.4 | 0.5 | 2.7 | 13.3 | 611 | 351 | 7.1 | 0.99 | - | 12.2 | - | - | - |
| 1 | 1.0 | 0.00 | 8.7 | 33.4 | 0.5 | 2.7 | 23.5 | 601 | 358 | 8.0 | 1.00 | - | 10.8 | 0.501 | 0.718 | 0.002 |
| 5 | 5.0 | 0.00 | 9.6 | 39.9 | 0.6 | 2.6 | 26.5 | 600 | 358 | 11.7 | 0.99 | - | 11.8 | 0.538 | 1.073 | 0.002 |
| 10 | 10.0 | 0.00 | 10.7 | 40.6 | 0.9 | 3.2 | 30.9 | 615 | 342 | 16.5 | 1.00 | - | 13.5 | 0.617 | 1.095 | 0.003 |

Saturation criteria: hub CPU > 80 %, MemAvailable < 100 MB, loss > 1 %, end-to-end p95 > 1 s.

**Saturation N: 5** (measured): e2e p95 1.07 s > 1 s
- N = 5: e2e p95 1.07 s > 1 s
- N = 10: e2e p95 1.10 s > 1 s
