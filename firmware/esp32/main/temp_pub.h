// Publishes the temperature array to the hub once a second, buffering while MQTT is down.
//
//   cooling/sensors/array  1 Hz, QoS 1: {"ts", "seq", "n", "ok", "t_<key>": degC, ...}
//                          calibrated readings; a sensor that failed to read is left out
//   cooling/sensors/meta   every 60 s and whenever a name or offset changes, QoS 1:
//                          {"ts", "seq", "n", "backlog", "dropped", "no_clock",
//                           "off_<key>", "ch_<key>", "addr_<key>", ...}
//
// <key> is the sensor's location name (`tname`), or c<ch>_<addr hex> without one.
// Readings are timestamped when taken (only once SNTP has set the clock) and kept in
// a ring of TEMP_PUB_BUFFER_S seconds; on reconnect the backlog is sent oldest first,
// with its original ts and seq, so the database has no gap for short outages.
#pragma once

#define TEMP_PUB_TOPIC     "cooling/sensors/array"
#define TEMP_META_TOPIC    "cooling/sensors/meta"
#define TEMP_PUB_BUFFER_S  600

void temp_pub_start(void);
void temp_pub_cmds_register(void);
