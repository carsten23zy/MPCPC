// Levoit level controller: IR out, P110 power back. See levoit.h for the idea.
#include "levoit.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include "cJSON.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "net.h"
#include "nvs.h"

static const char *TAG = "levoit";

#define NS               "levoit"
#define RING             32
#define PRESS_GAP_MS     300      // between presses in a burst
#define MAX_ROUNDS       8        // measure/press rounds per drive before giving up
#define RETRY_AFTER_MS   30000    // after a failed drive
#define CMD_MAX_AGE_S    15.0     // same staleness rule as the FanControl plugin
#define NO_TABLE_ON_W    1.5f     // on/off threshold when not calibrated
#define FRESH_MS         5000
#define MISMATCH_CHECKS  4        // consecutive idle checks before calling a level change external
#define MAX_STEADY_READS 6        // extra windows to wait for the motor to stop ramping

static lv_table_t s_tab = {
    .wraps = 1, .wake = 0, .wake_idle_s = 5, .settle_ms = 6000, .window_ms = 3000,
};

static SemaphoreHandle_t s_mx;     // state below
static SemaphoreHandle_t s_act;    // exclusive use of the fan (controller vs console)
static TaskHandle_t s_ctl;

static struct { float w; int64_t t; } s_pw[RING];
static int s_pw_head, s_pw_n;

static int      s_target = LV_UNKNOWN;    // LV_UNKNOWN = manual, nothing enforced
static uint32_t s_gen, s_done_gen;        // target generation, last one finished
static int      s_level = LV_UNKNOWN;     // measured level
static bool     s_verified, s_fault, s_busy;
static char     s_mode[16] = "boot";
static uint32_t s_cmd_seq, s_tx, s_remote, s_corrections, s_state_seq;
static int64_t  s_last_press_us;
static float    s_err_w;

static int64_t now_us(void) { return esp_timer_get_time(); }
static void lock(void)   { xSemaphoreTake(s_mx, portMAX_DELAY); }
static void unlock(void) { xSemaphoreGive(s_mx); }

// ---------------------------------------------------------------- table / NVS

const lv_table_t *levoit_table(void) { return &s_tab; }

esp_err_t levoit_table_save(const lv_table_t *t)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NS, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    err = nvs_set_blob(h, "table", t, sizeof(*t));
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    if (err == ESP_OK && t != &s_tab) { lock(); s_tab = *t; unlock(); }
    return err;
}

esp_err_t levoit_table_clear(void)
{
    lv_table_t t = s_tab;
    memset(t.w, 0, sizeof(t.w));
    t.valid = 0;
    t.noise_w = 0;
    return levoit_table_save(&t);
}

static void table_load(void)
{
    nvs_handle_t h;
    if (nvs_open(NS, NVS_READONLY, &h) != ESP_OK) return;
    lv_table_t t;
    size_t len = sizeof(t);
    if (nvs_get_blob(h, "table", &t, &len) == ESP_OK && len == sizeof(t)) s_tab = t;
    nvs_close(h);
}

// ---------------------------------------------------------------- power feed

static void on_power(float w)
{
    lock();
    s_pw[s_pw_head].w = w;
    s_pw[s_pw_head].t = now_us();
    s_pw_head = (s_pw_head + 1) % RING;
    if (s_pw_n < RING) s_pw_n++;
    unlock();
}

bool levoit_latest(float *w, uint32_t *age_ms)
{
    lock();
    bool ok = s_pw_n > 0;
    if (ok) {
        int i = (s_pw_head + RING - 1) % RING;
        if (w) *w = s_pw[i].w;
        if (age_ms) *age_ms = (uint32_t)((now_us() - s_pw[i].t) / 1000);
    }
    unlock();
    return ok;
}

bool levoit_power_fresh(void)
{
    uint32_t age;
    return levoit_latest(NULL, &age) && age < FRESH_MS;
}

// Mean/SD of samples that arrived at or after t0.
static int stats_since(int64_t t0, float *mean, float *sd)
{
    double s = 0, s2 = 0;
    int n = 0;
    lock();
    for (int k = 0; k < s_pw_n; k++) {
        int i = (s_pw_head + RING - 1 - k) % RING;
        if (s_pw[i].t < t0) break;
        s += s_pw[i].w; s2 += (double)s_pw[i].w * s_pw[i].w; n++;
    }
    unlock();
    if (n) {
        *mean = (float)(s / n);
        double v = s2 / n - (s / n) * (s / n);
        *sd = v > 0 ? (float)sqrt(v) : 0;
    }
    return n;
}

bool levoit_read(lv_reading_t *r, uint32_t settle_ms, uint32_t window_ms)
{
    int64_t since = now_us() - s_last_press_us;
    if (since < (int64_t)settle_ms * 1000) vTaskDelay(pdMS_TO_TICKS(settle_ms - since / 1000));
    int64_t t0 = now_us();
    vTaskDelay(pdMS_TO_TICKS(window_ms));
    r->n = stats_since(t0, &r->mean_w, &r->sd_w);
    for (int extra = 0; r->n < 2 && extra < 3; extra++) {   // poller missed a tick: wait a bit more
        vTaskDelay(pdMS_TO_TICKS(1000));
        r->n = stats_since(t0, &r->mean_w, &r->sd_w);
    }
    if (r->n == 0) return false;

    // After a press the motor ramps for longer on big jumps (1 -> 11 takes well over 8 s).
    // Keep reading windows until two in a row agree and the window itself is flat.
    if (settle_ms > 0) {
        float tol = fmaxf(0.15f, 3.0f * s_tab.noise_w);
        for (int i = 0; i < MAX_STEADY_READS; i++) {
            int64_t t1 = now_us();
            vTaskDelay(pdMS_TO_TICKS(window_ms));
            lv_reading_t nx;
            nx.n = stats_since(t1, &nx.mean_w, &nx.sd_w);
            if (nx.n == 0) break;
            bool steady = fabsf(nx.mean_w - r->mean_w) < tol && nx.sd_w < tol;
            *r = nx;
            if (steady) break;
        }
    }
    return true;
}

int levoit_estimate(float w, float *err_w)
{
    if (!s_tab.valid) { if (err_w) *err_w = 0; return LV_UNKNOWN; }
    int best = 0;
    float bd = INFINITY;
    for (int i = 0; i <= LV_LEVELS; i++) {
        float d = fabsf(w - s_tab.w[i]);
        if (d < bd) { bd = d; best = i; }
    }
    if (err_w) *err_w = bd;
    return best;
}

// ---------------------------------------------------------------- IR

esp_err_t levoit_press(lv_btn_t b)
{
    static ir_frame_t f;   // only used by the holder of s_act
    static const uint8_t code[] = { LV_NEC_POWER, LV_NEC_UP, LV_NEC_DOWN };
    // keep presses apart so the fan sees separate key-downs
    int64_t gap = now_us() - s_last_press_us;
    if (gap < PRESS_GAP_MS * 1000) vTaskDelay(pdMS_TO_TICKS(PRESS_GAP_MS - gap / 1000));
    ir_build_nec(&f, LV_NEC_ADDR, code[b]);
    esp_err_t err = ir_send(&f, 1, 0);
    s_last_press_us = now_us();
    lock(); s_tx++; unlock();
    return err;
}

bool levoit_wake_if_idle(lv_btn_t wake_btn)
{
    if (!s_tab.wake || now_us() - s_last_press_us <= (int64_t)s_tab.wake_idle_s * 1000000) return false;
    levoit_press(wake_btn);
    return true;
}

bool levoit_acquire(uint32_t timeout_ms) { return xSemaphoreTake(s_act, pdMS_TO_TICKS(timeout_ms)) == pdTRUE; }
void levoit_release(void) { xSemaphoreGive(s_act); }

// ---------------------------------------------------------------- the drive loop

static const char *btn_name(lv_btn_t b) { return b == LV_BTN_POWER ? "power" : b == LV_BTN_UP ? "up" : "down"; }

// One measure/press loop. gen != 0: give up early when a newer target arrives.
static int drive(int target, bool verbose, uint32_t gen)
{
    for (int round = 1; round <= MAX_ROUNDS; round++) {
        if (gen && gen != s_gen) return LV_UNKNOWN;
        lv_reading_t r;
        if (!levoit_read(&r, s_tab.settle_ms, s_tab.window_ms)) {
            if (verbose) printf("  no power readings from %s: cannot verify\n", LV_POWER_TOPIC);
            return LV_UNKNOWN;
        }
        float err = 0;
        int cur;
        if (s_tab.valid) {
            cur = levoit_estimate(r.mean_w, &err);
        } else {   // uncalibrated: only on/off is known
            cur = r.mean_w < NO_TABLE_ON_W ? 0 : LV_UNKNOWN;
        }
        lock(); s_level = cur; s_err_w = err; unlock();

        bool on = s_tab.valid ? cur > 0 : r.mean_w >= NO_TABLE_ON_W;
        lv_btn_t b = LV_BTN_POWER;
        int n = 0;
        if (target == 0) {
            if (!on) return 0;
            n = 1;
        } else if (!on) {
            n = 1;                                        // switch on; next round reads where it resumed
        } else if (!s_tab.valid) {
            return LV_UNKNOWN;                            // on, but which level can't be told
        } else if (cur == target) {
            return cur;
        } else {
            int up, down;
            if (s_tab.wraps) {
                up = (target - cur + LV_LEVELS) % LV_LEVELS;
                down = LV_LEVELS - up;
            } else {
                up = target > cur ? target - cur : 0;
                down = cur > target ? cur - target : 0;
            }
            b = (up && (up <= down || !down)) ? LV_BTN_UP : LV_BTN_DOWN;
            n = b == LV_BTN_UP ? up : down;
        }
        // A running fan with a sleeping display swallows the first press of any button, so wake
        // it with the same button (measured: power x2 switches a running fan off; down + power
        // does not). An off fan acts on the first press. If the display was awake after all,
        // the next round sees the extra step and corrects it.
        bool woke = on && levoit_wake_if_idle(b);
        if (verbose) {
            printf("  round %d: %.2f W (sd %.2f, n %d) -> level %d (off by %.2f W); %spress %s x%d\n",
                   round, r.mean_w, r.sd_w, r.n, cur, err, woke ? "wake + " : "", btn_name(b), n);
        }
        for (int i = 0; i < n; i++) levoit_press(b);
    }
    return LV_UNKNOWN;
}

int levoit_drive(int level, bool verbose) { return drive(level, verbose, 0); }

// ---------------------------------------------------------------- controller task

static void controller_task(void *arg)
{
    int64_t retry_at = 0;
    int mismatch = 0;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(1000));

        lock();
        int target = s_target;
        uint32_t gen = s_gen;
        bool pending = gen != s_done_gen;
        unlock();

        // Idle check: does the settled power still match the level we think the fan is at?
        bool drift = false;
        int64_t quiet = now_us() - s_last_press_us;
        if (!pending && s_tab.valid && levoit_power_fresh() &&
            xSemaphoreGetMutexHolder(s_act) == NULL &&           // the console isn't driving it
            quiet > (int64_t)(s_tab.settle_ms + s_tab.window_ms) * 1000) {
            float m, sd;
            if (stats_since(now_us() - 3500000, &m, &sd) >= 2) {
                float err;
                int est = levoit_estimate(m, &err);
                if (est != s_level) {
                    if (++mismatch >= MISMATCH_CHECKS) {
                        ESP_LOGW(TAG, "level changed outside the controller: %d -> %d (%.2f W)", s_level, est, m);
                        lock();
                        s_level = est; s_err_w = err;
                        s_verified = target == LV_UNKNOWN ? false : est == target;
                        unlock();
                        mismatch = 0;
                        if (target != LV_UNKNOWN && est != target) { drift = true; lock(); s_corrections++; unlock(); }
                    }
                } else {
                    mismatch = 0;
                }
            }
        }

        bool retry = s_fault && target != LV_UNKNOWN && now_us() > retry_at;
        if (target == LV_UNKNOWN || !(pending || drift || retry)) {
            if (pending) { lock(); s_done_gen = gen; unlock(); }
            continue;
        }
        if (!levoit_acquire(0)) continue;   // the console is using the fan

        lock(); s_busy = true; unlock();
        ESP_LOGI(TAG, "drive to %d (%s)", target, pending ? "command" : drift ? "correction" : "retry");
        int got = drive(target, false, gen);
        levoit_release();

        lock();
        s_busy = false;
        if (gen == s_gen) {
            s_done_gen = gen;
            s_verified = got == target;
            s_fault = got != target;
            if (got != LV_UNKNOWN) s_level = got;
        }
        unlock();
        if (gen == s_gen) {
            if (got == target) ESP_LOGI(TAG, "at level %d (verified by power)", got);
            else {
                ESP_LOGW(TAG, "could not confirm level %d (measured %d); retry in %d s",
                         target, got, RETRY_AFTER_MS / 1000);
                retry_at = now_us() + RETRY_AFTER_MS * 1000LL;
            }
        }
        mismatch = 0;
    }
}

void levoit_set_target(int level, const char *mode, uint32_t seq)
{
    lock();
    s_target = level;
    s_gen++;
    s_fault = false;
    s_verified = false;   // every command is re-verified against power
    snprintf(s_mode, sizeof(s_mode), "%s", mode ? mode : "");
    s_cmd_seq = seq;
    unlock();
    if (s_ctl) xTaskNotifyGive(s_ctl);
}

// ---------------------------------------------------------------- inputs

static bool topic_is(const char *t, int len, const char *want)
{
    return (int)strlen(want) == len && memcmp(t, want, len) == 0;
}

void levoit_on_mqtt(const char *topic, int topic_len, const char *data, int data_len)
{
    cJSON *j = cJSON_ParseWithLength(data, data_len);
    if (!j) { ESP_LOGW(TAG, "bad JSON on %.*s", topic_len, topic); return; }

    if (topic_is(topic, topic_len, LV_POWER_TOPIC)) {
        const cJSON *p = cJSON_GetObjectItem(j, "p_w");
        if (cJSON_IsNumber(p)) on_power((float)p->valuedouble);
    } else if (topic_is(topic, topic_len, LV_CMD_TOPIC)) {
        const cJSON *lv = cJSON_GetObjectItem(j, "level");
        const cJSON *ts = cJSON_GetObjectItem(j, "ts");
        const cJSON *sq = cJSON_GetObjectItem(j, "seq");
        const cJSON *md = cJSON_GetObjectItem(j, "mode");
        uint32_t seq = cJSON_IsNumber(sq) ? (uint32_t)sq->valuedouble : 0;
        if (!cJSON_IsNumber(lv) || lv->valuedouble != (int)lv->valuedouble ||
            lv->valueint < LV_UNKNOWN || lv->valueint > LV_LEVELS) {
            ESP_LOGW(TAG, "cmd seq %lu: level must be an integer -1..12", (unsigned long)seq);
        } else if (cJSON_IsNumber(ts) && net_time_synced() && fabs(net_now() - ts->valuedouble) > CMD_MAX_AGE_S) {
            ESP_LOGW(TAG, "cmd seq %lu dropped: ts is %.1f s off the clock", (unsigned long)seq,
                     net_now() - ts->valuedouble);
        } else {
            ESP_LOGI(TAG, "cmd seq %lu: level %d (%s)", (unsigned long)seq, lv->valueint,
                     cJSON_IsString(md) ? md->valuestring : "-");
            levoit_set_target(lv->valueint, cJSON_IsString(md) ? md->valuestring : "mqtt", seq);
        }
    }
    cJSON_Delete(j);
}

// A press on the real remote: the person wins until the next command.
void levoit_on_ir(const ir_frame_t *f)
{
    uint16_t addr; uint8_t cmd; bool rpt;
    if (!ir_decode_nec(f, &addr, &cmd, &rpt) || rpt || addr != LV_NEC_ADDR) return;
    if (cmd != LV_NEC_POWER && cmd != LV_NEC_UP && cmd != LV_NEC_DOWN) return;
    lock();
    s_remote++;
    bool was_auto = s_target != LV_UNKNOWN;
    s_target = LV_UNKNOWN;
    s_gen++;
    s_verified = false;
    snprintf(s_mode, sizeof(s_mode), "remote");
    unlock();
    if (was_auto) ESP_LOGW(TAG, "remote control used: holding off until the next command");
}

// ---------------------------------------------------------------- state

static void state_task(void *arg)
{
    char buf[320];
    for (;;) {
        // tick on whole seconds so the state lines up with the 1 Hz power samples
        vTaskDelay(pdMS_TO_TICKS(1000 - (int)(fmod(net_now(), 1.0) * 1000)));
        if (!net_mqtt_up() || !net_time_synced()) continue;
        float w = NAN;
        uint32_t age = 0;
        bool have = levoit_latest(&w, &age) && age < FRESH_MS;
        lock();
        snprintf(buf, sizeof(buf),
                 "{\"ts\":%.3f,\"seq\":%lu,\"level\":%d,\"target\":%d,\"verified\":%d,\"fault\":%d,"
                 "\"busy\":%d,\"manual\":%d,\"p_w\":%.3f,\"power_ok\":%d,\"match_err_w\":%.3f,"
                 "\"ir_tx\":%lu,\"remote\":%lu,\"corrections\":%lu,\"cmd_seq\":%lu,\"mode\":\"%s\"}",
                 net_now(), (unsigned long)++s_state_seq, s_level, s_target, s_verified, s_fault,
                 s_busy, s_target == LV_UNKNOWN, have ? w : 0.0, have, s_err_w,
                 (unsigned long)s_tx, (unsigned long)s_remote, (unsigned long)s_corrections,
                 (unsigned long)s_cmd_seq, s_mode);
        unlock();
        net_publish(LV_STATE_TOPIC, buf, 1, false);
    }
}

int64_t levoit_last_press_us(void) { return s_last_press_us; }

bool levoit_wait_done(uint32_t timeout_ms)
{
    int64_t end = now_us() + timeout_ms * 1000LL;
    while (now_us() < end) {
        lock();
        bool done = s_done_gen == s_gen && !s_busy;
        bool ok = s_verified;
        unlock();
        if (done) return ok;
        vTaskDelay(pdMS_TO_TICKS(200));
    }
    return false;
}

void levoit_print_status(void)
{
    float w = 0;
    uint32_t age = 0;
    bool have = levoit_latest(&w, &age);
    lock();
    printf("levoit  level=%d target=%d%s verified=%d fault=%d busy=%d mode=%s\n", s_level, s_target,
           s_target == LV_UNKNOWN ? " (manual)" : "", s_verified, s_fault, s_busy, s_mode);
    printf("        ir_tx=%lu remote=%lu corrections=%lu\n",
           (unsigned long)s_tx, (unsigned long)s_remote, (unsigned long)s_corrections);
    unlock();
    if (have) {
        float err;
        int est = levoit_estimate(w, &err);
        printf("power   %.2f W, %lu ms old -> level %d (off by %.2f W)\n", w, (unsigned long)age, est, err);
    } else {
        printf("power   no readings yet on %s\n", LV_POWER_TOPIC);
    }
    printf("table   %s, wraps=%d wake=%d wake_idle=%us settle=%ums window=%ums\n",
           s_tab.valid ? "calibrated" : "NOT calibrated (run: fan cal)", s_tab.wraps, s_tab.wake,
           s_tab.wake_idle_s, s_tab.settle_ms, s_tab.window_ms);
}

esp_err_t levoit_init(void)
{
    s_mx = xSemaphoreCreateMutex();
    s_act = xSemaphoreCreateMutex();
    table_load();
    net_subscribe(LV_CMD_TOPIC, 1);
    net_subscribe(LV_POWER_TOPIC, 0);
    if (!s_tab.valid) ESP_LOGW(TAG, "no power table: only on/off can be confirmed until `fan cal` runs");
    xTaskCreate(controller_task, "levoit", 6144, NULL, 5, &s_ctl);
    xTaskCreate(state_task, "levoit_st", 4096, NULL, 4, NULL);
    return ESP_OK;
}
