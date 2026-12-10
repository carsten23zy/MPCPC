// Temperature array -> MQTT, with an offline ring buffer. See temp_pub.h.
#include "temp_pub.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include "esp_console.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "net.h"
#include "temp.h"

static const char *TAG = "temp_pub";

#define LAYOUTS          4         // sensor lists kept for buffered records (a rescan or rename mid-outage)
#define FLUSH_PER_TICK   40        // backlog messages sent per second on top of the live one
#define OUTBOX_MAX_BYTES 24000     // stop flushing while esp-mqtt still holds this much unacknowledged
#define META_PERIOD_S    60
#define MISSING          INT16_MIN

// One sensor list with its offsets and names, as it was when a record was taken.
typedef struct {
    uint32_t gen;
    int n;
    temp_sensor_t s[TEMP_MAX_SENSORS];
} layout_t;

// One 1 Hz sample. Raw readings are exact multiples of 1/256 degC for both sensor
// families, so int16 in 1/256 degC loses nothing and keeps the ring at ~48 bytes a second.
typedef struct {
    double   ts;
    uint32_t seq;
    uint32_t gen;
    uint8_t  n;
    int16_t  v[TEMP_MAX_SENSORS];
} rec_t;

static SemaphoreHandle_t s_mx;
static rec_t    s_ring[TEMP_PUB_BUFFER_S];
static int      s_head, s_count;           // oldest record, number held
static layout_t s_lay[LAYOUTS];
static int      s_lay_cur = -1;
static uint32_t s_seq, s_meta_seq;
static uint32_t s_dropped, s_no_clock, s_sent, s_failed_reads;
static double   s_last_sent_ts;
static bool     s_meta_due = true;

static const layout_t *layout_for(uint32_t gen)
{
    for (int i = 0; i < LAYOUTS; i++) {
        if (s_lay[i].gen == gen && gen != 0) return &s_lay[i];
    }
    return NULL;
}

// Caller holds s_mx.
static void push(const rec_t *r)
{
    if (s_count == TEMP_PUB_BUFFER_S) {        // full: overwrite the oldest
        s_head = (s_head + 1) % TEMP_PUB_BUFFER_S;
        s_count--;
        s_dropped++;
    }
    s_ring[(s_head + s_count) % TEMP_PUB_BUFFER_S] = *r;
    s_count++;
}

// Format one record. Returns the length, or -1 if its layout is gone (record is skipped).
static int format_rec(const rec_t *r, char *buf, size_t cap)
{
    const layout_t *L = layout_for(r->gen);
    if (!L) return -1;
    int ok = 0;
    for (int i = 0; i < r->n; i++) ok += r->v[i] != MISSING;
    int len = snprintf(buf, cap, "{\"ts\":%.3f,\"seq\":%lu,\"n\":%u,\"ok\":%d",
                       r->ts, (unsigned long)r->seq, r->n, ok);
    char key[TEMP_NAME_LEN + 8];
    for (int i = 0; i < r->n && len < (int)cap; i++) {
        if (r->v[i] == MISSING) continue;
        const temp_sensor_t *s = &L->s[i];
        float c = r->v[i] / 256.0f + (s->has_offset ? s->offset : 0.0f);
        temp_key(s, key, sizeof(key));
        len += snprintf(buf + len, cap - len, ",\"t_%s\":%.4f", key, c);
    }
    if (len < (int)cap) len += snprintf(buf + len, cap - len, "}");
    return len < (int)cap ? len : -1;
}

static bool publish_meta(double now)
{
    static char buf[1536];
    xSemaphoreTake(s_mx, portMAX_DELAY);
    const layout_t *L = s_lay_cur >= 0 ? &s_lay[s_lay_cur] : NULL;
    int len = snprintf(buf, sizeof(buf),
                       "{\"ts\":%.3f,\"seq\":%lu,\"n\":%d,\"backlog\":%d,\"dropped\":%lu,\"no_clock\":%lu",
                       now, (unsigned long)++s_meta_seq, L ? L->n : 0, s_count,
                       (unsigned long)s_dropped, (unsigned long)s_no_clock);
    char key[TEMP_NAME_LEN + 8];
    for (int i = 0; L && i < L->n && len < (int)sizeof(buf); i++) {
        const temp_sensor_t *s = &L->s[i];
        temp_key(s, key, sizeof(key));
        len += snprintf(buf + len, sizeof(buf) - len, ",\"ch_%s\":%u,\"addr_%s\":%u", key, s->ch, key, s->addr);
        if (s->has_offset && len < (int)sizeof(buf)) {
            len += snprintf(buf + len, sizeof(buf) - len, ",\"off_%s\":%.4f", key, s->offset);
        }
    }
    xSemaphoreGive(s_mx);
    if (len + 2 > (int)sizeof(buf)) { ESP_LOGE(TAG, "meta message too long"); return true; }
    snprintf(buf + len, sizeof(buf) - len, "}");
    return net_publish(TEMP_META_TOPIC, buf, 1, false) >= 0;
}

// Send buffered records oldest first while the link and the outbox allow it.
static void flush(int max)
{
    static char buf[1024];
    for (int k = 0; k < max; k++) {
        if (!net_mqtt_up() || net_outbox_bytes() > OUTBOX_MAX_BYTES) return;
        xSemaphoreTake(s_mx, portMAX_DELAY);
        if (s_count == 0) { xSemaphoreGive(s_mx); return; }
        rec_t r = s_ring[s_head];
        int len = format_rec(&r, buf, sizeof(buf));
        xSemaphoreGive(s_mx);
        if (len >= 0 && net_publish(TEMP_PUB_TOPIC, buf, 1, false) < 0) return;   // keep it for later
        xSemaphoreTake(s_mx, portMAX_DELAY);
        if (s_count > 0 && s_ring[s_head].seq == r.seq) {
            s_head = (s_head + 1) % TEMP_PUB_BUFFER_S;
            s_count--;
            if (len >= 0) { s_sent++; s_last_sent_ts = r.ts; }
            else          s_dropped++;          // layout evicted: cannot name its fields
        }
        xSemaphoreGive(s_mx);
    }
}

static void pub_task(void *arg)
{
    temp_sensor_t sens[TEMP_MAX_SENSORS];
    float raw[TEMP_MAX_SENSORS];
    int64_t last_meta = 0;
    for (;;) {
        // whole seconds, in step with the Levoit state and the 1 Hz power samples
        vTaskDelay(pdMS_TO_TICKS(1000 - (int)(fmod(net_now(), 1.0) * 1000)));
        if (!net_time_synced()) { s_no_clock++; continue; }   // no honest ts to give it

        double ts = net_now();
        int n = 0;
        uint32_t gen = temp_snapshot(sens, raw, &n);

        rec_t r = { .ts = ts, .gen = gen, .n = (uint8_t)n };
        for (int i = 0; i < n; i++) {
            r.v[i] = isnan(raw[i]) ? MISSING : (int16_t)lrintf(raw[i] * 256.0f);
            if (isnan(raw[i])) s_failed_reads++;
        }

        xSemaphoreTake(s_mx, portMAX_DELAY);
        if (s_lay_cur < 0 || s_lay[s_lay_cur].gen != gen) {
            s_lay_cur = (s_lay_cur + 1) % LAYOUTS;
            s_lay[s_lay_cur].gen = gen;
            s_lay[s_lay_cur].n = n;
            memcpy(s_lay[s_lay_cur].s, sens, n * sizeof(sens[0]));
            s_meta_due = true;
        }
        r.seq = ++s_seq;
        push(&r);
        xSemaphoreGive(s_mx);

        flush(1 + FLUSH_PER_TICK);

        int64_t now_s = (int64_t)ts;
        if (net_mqtt_up() && (s_meta_due || now_s - last_meta >= META_PERIOD_S) && publish_meta(ts)) {
            s_meta_due = false;
            last_meta = now_s;
        }
    }
}

void temp_pub_start(void)
{
    s_mx = xSemaphoreCreateMutex();
    xTaskCreate(pub_task, "temp_pub", 6144, NULL, 4, NULL);
}

// ---------------------------------------------------------------- console

static int cmd_pub(int argc, char **argv)
{
    xSemaphoreTake(s_mx, portMAX_DELAY);
    int backlog = s_count;
    double oldest = s_count ? s_ring[s_head].ts : 0;
    uint32_t seq = s_seq, sent = s_sent, dropped = s_dropped, no_clock = s_no_clock, bad = s_failed_reads;
    double last = s_last_sent_ts;
    xSemaphoreGive(s_mx);
    double now = net_now();
    printf("topic    %s (1 Hz), %s (every %d s)\n", TEMP_PUB_TOPIC, TEMP_META_TOPIC, META_PERIOD_S);
    printf("mqtt     %s, clock %s\n", net_mqtt_up() ? "up" : "down", net_time_synced() ? "synced" : "NOT synced");
    printf("seq      %lu taken, %lu sent", (unsigned long)seq, (unsigned long)sent);
    if (sent) printf(", last sent %.1f s ago", now - last);
    printf("\nbacklog  %d/%d", backlog, TEMP_PUB_BUFFER_S);
    if (backlog) printf(", oldest %.0f s ago", now - oldest);
    printf("\nlost     %lu dropped (buffer full), %lu s skipped (no clock), %lu failed sensor reads\n",
           (unsigned long)dropped, (unsigned long)no_clock, (unsigned long)bad);
    int n = temp_count();
    char key[TEMP_NAME_LEN + 8];
    printf("fields  ");
    for (int i = 0; i < n; i++) { temp_key(temp_sensor(i), key, sizeof(key)); printf(" t_%s", key); }
    printf(n ? "\n" : " (no sensors; run scan)\n");
    return 0;
}

void temp_pub_cmds_register(void)
{
    const esp_console_cmd_t cmd = {
        .command = "pub", .help = "pub: temperature publishing status (topic, backlog, losses)", .func = cmd_pub,
    };
    ESP_ERROR_CHECK(esp_console_cmd_register(&cmd));
}
