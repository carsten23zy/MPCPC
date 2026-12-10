// Source of the InfluxDB task agg5s (influx task create --file agg5s.flux). Kept on the hub as ~/agg5s.flux.
import "types"
option task = {name: "agg5s", every: 1m}

from(bucket: "raw")
  |> range(start: -2m)
  |> filter(fn: (r) => types.isNumeric(v: r._value))
  |> aggregateWindow(every: 5s, fn: mean, createEmpty: false)
  |> to(bucket: "agg5s")
