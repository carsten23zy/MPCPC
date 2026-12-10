# Hub load test results (`python -m evaluation.loadtest`)

| Folder | What | Use |
| --- | --- | --- |
| `20261208-065756-dry` | Dry run, synthetic hub (8 Dec) | Pipeline check only, not evidence |
| `20261209-153956` | First real run, N = 0, 1, 10, 50, 100 | Loss, latency and Mosquitto rates. Hub CPU/memory **not recorded** (sampler bug, fixed afterwards) |
| `20261209-160118` | Second real run, N = 0, 1, 5, 10 (below the ingest ceiling) | Hub CPU, memory, per-process load, InfluxDB write latency, latency, loss |

Each folder has `summary.md`, `summary.csv`, `loadtest.png` and `meta.json`. The raw `hub.csv`, `sys.csv`,
`latency.csv` and `publishes.csv` stay local (git-ignored); `analyse <folder>` rebuilds the summary from them.

## Findings (9 Dec 2026, rig idle)

- **The ingest path, not the hub's hardware, is the limit.** Up to N = 10, nothing was lost (1,200 of
  1,200 messages stored). At N = 50 and N = 100, Telegraf stored about 12 load-test messages/s whatever
  N was (1,387 and 1,460 per 120 s; loss 76.9 % and 87.8 %). Mosquitto logged "Outgoing messages
  are being dropped for client telegraf". Together with the rig's own ~7–8 msg/s, the path carries
  about 20 msg/s. That fits Mosquitto's default of 20 in-flight QoS 1 messages per client, with
  Telegraf acknowledging only after its 1 s flush. This explanation is likely but **not verified**.
  Raising `max_inflight_messages`/`max_queued_messages` for the Telegraf listener is the untested fix.
- **The hub has headroom.** CPU went from 6.5 % (N = 0) to 10.7 % (N = 10), about 0.42 % per node,
  mostly influxd. Memory was flat (MemAvailable ≥ 342 MB of 969 MB). InfluxDB write latency was
  11–14 ms. Extrapolating CPU to 80 % gives about 175 nodes, so about 175 nodes once the ingest
  limit is lifted (extrapolated, not measured).
- **End-to-end publish-to-store latency:** p50 0.50–0.66 s, p95 0.72–1.10 s for N ≤ 10. This is
  dominated by Telegraf's 1 s flush and the 0.5 s poll bound. The p95 > 1 s criterion trips at
  N = 5 and 10 in the second run, but not at N = 10 in the first (0.91 s). It sits at the
  measurement's resolution and is not counted as saturation.
- **Real telemetry during the test:** complete in the second run (60 of 60 sensor points per
  minute). In the first run, the N = 50 and N = 100 steps overflowed the same queue that the rig's
  own data uses. About 5.5 min of sensor and power data (15:50:50–15:56:30 UTC) was lost, and the
  path recovered by itself once the load stopped. The rig was idle, so only the passive log has
  this gap.
- **Cleanup:** both runs ended with measurement `loadtest` deleted from `raw` and `agg5s`
  (0 points left).
