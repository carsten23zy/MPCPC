// Wi-Fi station, SNTP and an MQTT 5 client over TLS to the hub's Mosquitto (user esp32).
//
// Credentials live in NVS (namespace "net"), set from the console, never in the repo:
//   wifi <ssid> <password>      mqtt pass <password>      mqtt uri <mqtts://host:port>
// The hub's CA certificate is built into the image from main/ca.crt.
#pragma once

#include <stdbool.h>
#include "esp_err.h"

#define NET_DEFAULT_URI   "mqtts://192.168.8.108:8883"
#define NET_MQTT_USER     "esp32"
#define NET_STATUS_TOPIC  "cooling/status/esp32"

// Called from the MQTT task for every message on a subscribed topic.
// topic and data are NOT NUL-terminated.
typedef void (*net_msg_cb_t)(const char *topic, int topic_len, const char *data, int data_len);

// Register a topic to (re)subscribe on every connect. Call before net_init. Up to 4.
void net_subscribe(const char *topic, int qos);

// Start Wi-Fi (if credentials are stored), then SNTP and MQTT once an address is obtained.
esp_err_t net_init(net_msg_cb_t on_msg);

bool net_mqtt_up(void);
bool net_time_synced(void);        // wall clock is set (SNTP done at least once)
double net_now(void);              // Unix seconds with ms resolution

// Publish if connected. Returns the esp-mqtt message id, or -1 if not connected.
int net_publish(const char *topic, const char *payload, int qos, bool retain);

// Bytes esp-mqtt still holds for unacknowledged QoS 1 messages (0 without a client).
int net_outbox_bytes(void);

void net_cmds_register(void);
