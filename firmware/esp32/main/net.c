// Wi-Fi station + SNTP + MQTT 5 over TLS. See net.h.
#include "net.h"

#include <stdio.h>
#include <string.h>
#include <sys/time.h>
#include <time.h>
#include "esp_console.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_netif_sntp.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "mqtt_client.h"
#include "nvs.h"

static const char *TAG = "net";

#define NS            "net"
#define MAX_SUBS      4
#define RETRY_MS      3000

extern const char ca_crt_start[] asm("_binary_ca_crt_start");

static struct { const char *topic; int qos; } s_subs[MAX_SUBS];
static int s_nsubs;

static net_msg_cb_t s_on_msg;
static esp_netif_t *s_sta;
static esp_mqtt_client_handle_t s_mqtt;
static esp_timer_handle_t s_retry_timer;
static volatile bool s_have_ip, s_mqtt_up, s_time_ok, s_sntp_started, s_wifi_configured;
static uint32_t s_disconnects, s_mqtt_connects;

// Config buffers: esp-mqtt keeps pointers into these for the client's life.
static char s_ssid[33], s_wifi_pass[65];
static char s_uri[96], s_mqtt_pass[65], s_cn[64];

// ---------------------------------------------------------------- NVS

static void nvs_get(const char *key, char *buf, size_t cap, const char *dflt)
{
    nvs_handle_t h;
    size_t len = cap;
    buf[0] = 0;
    if (nvs_open(NS, NVS_READONLY, &h) == ESP_OK) {
        if (nvs_get_str(h, key, buf, &len) != ESP_OK) buf[0] = 0;
        nvs_close(h);
    }
    if (!buf[0] && dflt) snprintf(buf, cap, "%s", dflt);
}

static esp_err_t nvs_put(const char *key, const char *val)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NS, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    err = (val && val[0]) ? nvs_set_str(h, key, val) : nvs_erase_key(h, key);
    if (err == ESP_ERR_NVS_NOT_FOUND) err = ESP_OK;
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    return err;
}

static void load_config(void)
{
    nvs_get("ssid", s_ssid, sizeof(s_ssid), NULL);
    nvs_get("wifi_pass", s_wifi_pass, sizeof(s_wifi_pass), NULL);
    nvs_get("uri", s_uri, sizeof(s_uri), NET_DEFAULT_URI);
    nvs_get("mqtt_pass", s_mqtt_pass, sizeof(s_mqtt_pass), NULL);
    nvs_get("cn", s_cn, sizeof(s_cn), NULL);
}

// ---------------------------------------------------------------- MQTT

static void mqtt_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    esp_mqtt_event_handle_t ev = data;
    switch ((esp_mqtt_event_id_t)id) {
    case MQTT_EVENT_CONNECTED:
        s_mqtt_up = true;
        s_mqtt_connects++;
        ESP_LOGI(TAG, "MQTT connected to %s", s_uri);
        esp_mqtt_client_publish(ev->client, NET_STATUS_TOPIC, "online", 0, 1, 1);
        for (int i = 0; i < s_nsubs; i++) {
            esp_mqtt_client_subscribe(ev->client, s_subs[i].topic, s_subs[i].qos);
        }
        break;
    case MQTT_EVENT_DISCONNECTED:
        if (s_mqtt_up) ESP_LOGW(TAG, "MQTT disconnected");
        s_mqtt_up = false;
        break;
    case MQTT_EVENT_SUBSCRIBED:
        // The payload holds the SUBACK reason code(s); >= 0x80 means refused (ACL).
        if (ev->data_len > 0 && (uint8_t)ev->data[0] >= 0x80) {
            ESP_LOGE(TAG, "subscription msg_id=%d refused (reason 0x%02X): check the esp32 ACL on the hub",
                     ev->msg_id, (uint8_t)ev->data[0]);
        }
        break;
    case MQTT_EVENT_DATA:
        // Our messages are small; ignore anything fragmented over several events.
        if (s_on_msg && ev->current_data_offset == 0 && ev->data_len == ev->total_data_len) {
            s_on_msg(ev->topic, ev->topic_len, ev->data, ev->data_len);
        }
        break;
    case MQTT_EVENT_ERROR:
        if (ev->error_handle) {
            if (ev->error_handle->error_type == MQTT_ERROR_TYPE_CONNECTION_REFUSED) {
                ESP_LOGE(TAG, "MQTT refused (code %d): wrong password? set it with: mqtt pass <pw>",
                         ev->error_handle->connect_return_code);
            } else if (ev->error_handle->esp_tls_last_esp_err) {
                ESP_LOGE(TAG, "MQTT TLS error %s (tls stack 0x%x, cert flags 0x%x)",
                         esp_err_to_name(ev->error_handle->esp_tls_last_esp_err),
                         ev->error_handle->esp_tls_stack_err, ev->error_handle->esp_tls_cert_verify_flags);
            }
        }
        break;
    default:
        break;
    }
}

static void mqtt_stop(void)
{
    if (!s_mqtt) return;
    esp_mqtt_client_stop(s_mqtt);
    esp_mqtt_client_destroy(s_mqtt);
    s_mqtt = NULL;
    s_mqtt_up = false;
}

static void mqtt_start(void)
{
    mqtt_stop();
    if (!s_mqtt_pass[0]) {
        ESP_LOGW(TAG, "no MQTT password stored; set it with: mqtt pass <pw>");
        return;
    }
    esp_mqtt_client_config_t cfg = {
        .broker.address.uri = s_uri,
        .broker.verification.certificate = ca_crt_start,
        .credentials.username = NET_MQTT_USER,
        .credentials.client_id = NET_MQTT_USER,
        .credentials.authentication.password = s_mqtt_pass,
        .session.protocol_ver = MQTT_PROTOCOL_V_5,
        .session.keepalive = 15,
        .session.last_will = {
            .topic = NET_STATUS_TOPIC, .msg = "offline", .msg_len = 7, .qos = 1, .retain = 1,
        },
        .network.reconnect_timeout_ms = 5000,
        .network.timeout_ms = 5000,
    };
    if (strcmp(s_cn, "skip") == 0) {
        cfg.broker.verification.skip_cert_common_name_check = true;
    } else if (s_cn[0]) {
        cfg.broker.verification.common_name = s_cn;
    }
    s_mqtt = esp_mqtt_client_init(&cfg);
    if (!s_mqtt) { ESP_LOGE(TAG, "esp_mqtt_client_init failed"); return; }
    esp_mqtt_client_register_event(s_mqtt, ESP_EVENT_ANY_ID, mqtt_event, NULL);
    esp_mqtt_client_start(s_mqtt);
}

// ---------------------------------------------------------------- SNTP

static void on_time_sync(struct timeval *tv)
{
    if (!s_time_ok) ESP_LOGI(TAG, "clock set by SNTP");
    s_time_ok = true;
}

static void sntp_start(void)
{
    if (s_sntp_started) return;
    s_sntp_started = true;
    // The hub runs chrony; the pool is the fallback if it doesn't serve NTP to the LAN.
    esp_sntp_config_t c = ESP_NETIF_SNTP_DEFAULT_CONFIG_MULTIPLE(2,
                              ESP_SNTP_SERVER_LIST("192.168.8.108", "pool.ntp.org"));
    c.sync_cb = on_time_sync;
    esp_netif_sntp_init(&c);
}

// ---------------------------------------------------------------- Wi-Fi

static void retry_connect(void *arg) { if (s_wifi_configured) esp_wifi_connect(); }

static void wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        if (s_wifi_configured) esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        wifi_event_sta_disconnected_t *d = data;
        if (s_have_ip || s_disconnects % 20 == 0) {
            ESP_LOGW(TAG, "Wi-Fi disconnected (reason %d), retrying", d->reason);
        }
        s_have_ip = false;
        s_disconnects++;
        esp_timer_stop(s_retry_timer);
        esp_timer_start_once(s_retry_timer, RETRY_MS * 1000);
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = data;
        ESP_LOGI(TAG, "got IP " IPSTR, IP2STR(&e->ip_info.ip));
        s_have_ip = true;
        sntp_start();
        if (!s_mqtt) mqtt_start();   // esp-mqtt reconnects by itself after that
    }
}

static esp_err_t wifi_apply(void)
{
    wifi_config_t wc = { 0 };
    // Not NUL-terminated when full length: the driver takes all 32 / 64 bytes.
    memcpy(wc.sta.ssid, s_ssid, strnlen(s_ssid, sizeof(wc.sta.ssid)));
    memcpy(wc.sta.password, s_wifi_pass, strnlen(s_wifi_pass, sizeof(wc.sta.password)));
    wc.sta.threshold.authmode = s_wifi_pass[0] ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    wc.sta.pmf_cfg.capable = true;
    s_wifi_configured = s_ssid[0] != 0;
    return esp_wifi_set_config(WIFI_IF_STA, &wc);
}

// ---------------------------------------------------------------- API

void net_subscribe(const char *topic, int qos)
{
    if (s_nsubs < MAX_SUBS) { s_subs[s_nsubs].topic = topic; s_subs[s_nsubs].qos = qos; s_nsubs++; }
}

esp_err_t net_init(net_msg_cb_t on_msg)
{
    s_on_msg = on_msg;
    load_config();

    ESP_ERROR_CHECK(esp_netif_init());
    esp_err_t err = esp_event_loop_create_default();
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) return err;
    s_sta = esp_netif_create_default_wifi_sta();
    esp_netif_set_hostname(s_sta, "cooling-node");

    const esp_timer_create_args_t ta = { .callback = retry_connect, .name = "wifi_retry" };
    ESP_ERROR_CHECK(esp_timer_create(&ta, &s_retry_timer));

    wifi_init_config_t wcfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&wcfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));   // our own NVS keys are the source
    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event, NULL, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(wifi_apply());
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_ps(WIFI_PS_NONE);   // lowest command latency; the node is USB powered

    if (!s_wifi_configured) ESP_LOGW(TAG, "no Wi-Fi stored; set it with: wifi <ssid> <password>");
    return ESP_OK;
}

bool net_mqtt_up(void) { return s_mqtt_up; }
bool net_time_synced(void) { return s_time_ok; }

double net_now(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1e6;
}

int net_publish(const char *topic, const char *payload, int qos, bool retain)
{
    if (!s_mqtt || !s_mqtt_up) return -1;
    // enqueue: never blocks the caller on the network
    return esp_mqtt_client_enqueue(s_mqtt, topic, payload, 0, qos, retain, true);
}

int net_outbox_bytes(void)
{
    return s_mqtt ? esp_mqtt_client_get_outbox_size(s_mqtt) : 0;
}

// ---------------------------------------------------------------- console

static int cmd_wifi(int argc, char **argv)
{
    if (argc < 2) { printf("usage: wifi <ssid> [password]   (quote an SSID with spaces)\n"); return 1; }
    if (strlen(argv[1]) > 32 || (argc > 2 && strlen(argv[2]) > 64)) { printf("ERR too long\n"); return 1; }
    snprintf(s_ssid, sizeof(s_ssid), "%s", argv[1]);
    snprintf(s_wifi_pass, sizeof(s_wifi_pass), "%s", argc > 2 ? argv[2] : "");
    if (nvs_put("ssid", s_ssid) != ESP_OK || nvs_put("wifi_pass", s_wifi_pass) != ESP_OK) {
        printf("ERR saving to NVS\n"); return 1;
    }
    esp_wifi_disconnect();
    wifi_apply();
    esp_wifi_connect();
    printf("OK, connecting to \"%s\"\n", s_ssid);
    return 0;
}

static int cmd_mqtt(int argc, char **argv)
{
    if (argc < 3) {
        printf("usage: mqtt pass <password> | mqtt uri <mqtts://host:8883> | mqtt cn <name|skip|default>\n");
        return 1;
    }
    const char *key; char *buf; size_t cap;
    if (strcmp(argv[1], "pass") == 0)      { key = "mqtt_pass"; buf = s_mqtt_pass; cap = sizeof(s_mqtt_pass); }
    else if (strcmp(argv[1], "uri") == 0)  { key = "uri";       buf = s_uri;       cap = sizeof(s_uri); }
    else if (strcmp(argv[1], "cn") == 0)   { key = "cn";        buf = s_cn;        cap = sizeof(s_cn); }
    else { printf("ERR unknown field %s\n", argv[1]); return 1; }
    const char *val = strcmp(argv[2], "default") == 0 ? "" : argv[2];
    if (strlen(val) >= cap) { printf("ERR too long\n"); return 1; }
    if (nvs_put(key, val) != ESP_OK) { printf("ERR saving to NVS\n"); return 1; }
    load_config();   // restores the default URI if it was cleared
    (void)buf;
    if (s_have_ip) mqtt_start();
    printf("OK%s\n", s_have_ip ? ", MQTT restarted" : "");
    return 0;
}

static int cmd_net(int argc, char **argv)
{
    esp_netif_ip_info_t ip = { 0 };
    if (s_sta) esp_netif_get_ip_info(s_sta, &ip);
    wifi_ap_record_t ap;
    int rssi = (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) ? ap.rssi : 0;
    printf("wifi  ssid=\"%s\" %s ip=" IPSTR " rssi=%d dBm disconnects=%lu\n",
           s_ssid[0] ? s_ssid : "(not set)", s_have_ip ? "up" : "down", IP2STR(&ip.ip), rssi,
           (unsigned long)s_disconnects);
    printf("mqtt  %s user=%s password=%s cn=%s %s connects=%lu\n", s_uri, NET_MQTT_USER,
           s_mqtt_pass[0] ? "(set)" : "(not set)", s_cn[0] ? s_cn : "(host)",
           s_mqtt_up ? "up" : "down", (unsigned long)s_mqtt_connects);
    time_t now = time(NULL);
    struct tm tm;
    gmtime_r(&now, &tm);
    printf("time  %s %04d-%02d-%02d %02d:%02d:%02d UTC\n", s_time_ok ? "synced" : "NOT synced",
           tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    return 0;
}

void net_cmds_register(void)
{
    const esp_console_cmd_t cmds[] = {
        { .command = "wifi", .help = "wifi <ssid> [password]: store Wi-Fi credentials and connect", .func = cmd_wifi },
        { .command = "mqtt", .help = "mqtt pass <pw> | uri <uri> | cn <name|skip|default>: broker settings", .func = cmd_mqtt },
        { .command = "net",  .help = "show Wi-Fi, MQTT and clock status", .func = cmd_net },
    };
    for (size_t i = 0; i < sizeof(cmds) / sizeof(cmds[0]); i++) {
        ESP_ERROR_CHECK(esp_console_cmd_register(&cmds[i]));
    }
}
