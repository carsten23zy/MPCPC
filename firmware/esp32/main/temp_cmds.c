// Serial console commands for the temperature array: scan, read, calibrate, name.
//
// Calibration is a one-point offset match. With every sensor at the same
// temperature, each sensor's offset moves its mean onto the median of all
// sensor means. That removes sensor-to-sensor offsets (what the model's
// temperature differences need); the absolute level stays as accurate as
// the median sensor (MCP9808: +/-0.25 degC typical; LM75B: +/-2 degC max).
#include "temp_cmds.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "esp_console.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "temp.h"

#define CAL_DEFAULT_S     300
#define CAL_MIN_S         30
#define CAL_MAX_S         3600
#define CAL_MIN_VALID     0.9f    // fraction of samples a sensor must deliver
#define CAL_DRIFT_WARN_C  0.5f    // array mean change, first vs last 10 % of the run
#define CAL_NOISE_WARN_C  0.10f   // per-sensor standard deviation about the array mean
#define CAL_SPEC_C        0.5f    // MCP9808 max error (-20..100 degC); larger offsets are suspect
#define CAL_SPEC_LM75_C   2.0f    // LM75B max error (-25..100 degC)

static int cmp_float(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static void print_header(void)
{
    printf("     ");
    for (int i = 0; i < temp_count(); i++) {
        const temp_sensor_t *s = temp_sensor(i);
        if (s->name[0]) printf(" %8.8s", s->name);
        else            printf("  ch%u/%02X", s->ch, s->addr);
    }
    printf("   spread\n");
}

static void print_row(const char *label, const float *v)
{
    float lo = INFINITY, hi = -INFINITY;
    printf("%-5s", label);
    for (int i = 0; i < temp_count(); i++) {
        if (isnan(v[i])) { printf("     ---"); continue; }
        printf(" %7.3f", v[i]);
        if (v[i] < lo) lo = v[i];
        if (v[i] > hi) hi = v[i];
    }
    if (hi >= lo) printf("   %6.3f", hi - lo);
    printf("\n");
}

static int cmd_scan(int argc, char **argv)
{
    temp_scan_print();
    int n = temp_scan();
    printf("%d sensor(s):\n", n);
    for (int i = 0; i < n; i++) {
        const temp_sensor_t *s = temp_sensor(i);
        printf("  [%d] ch%u 0x%02X %-7s  %-10s  %s\n", i, s->ch, s->addr, temp_type_name(s->type),
               s->has_offset ? "calibrated" : "no offset", s->name[0] ? s->name : "(no name)");
    }
    return 0;
}

// temps [count] [raw]: one line per second, calibrated unless "raw".
static int cmd_temps(int argc, char **argv)
{
    int n = temp_count();
    if (n == 0) { printf("ERR no sensors; run scan\n"); return 1; }
    int count = 1;
    bool show_raw = false;
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "raw") == 0) show_raw = true;
        else count = atoi(argv[a]);
    }
    if (count < 1) count = 1;

    float raw[TEMP_MAX_SENSORS], cal[TEMP_MAX_SENSORS];
    print_header();
    TickType_t wake = xTaskGetTickCount();
    for (int k = 0; k < count; k++) {
        if (k) vTaskDelayUntil(&wake, pdMS_TO_TICKS(1000));
        temp_read_all(raw, cal);
        print_row(show_raw ? "raw" : "cal", show_raw ? raw : cal);
    }
    return 0;
}

static int cal_show(void)
{
    int n = temp_count();
    printf("sensor       offset\n");
    for (int i = 0; i < n; i++) {
        const temp_sensor_t *s = temp_sensor(i);
        if (s->has_offset) printf("ch%u 0x%02X   %+7.3f C\n", s->ch, s->addr, s->offset);
        else               printf("ch%u 0x%02X      none\n", s->ch, s->addr);
    }
    return 0;
}

static int cal_run(int seconds, bool save)
{
    int n = temp_count();
    if (n < 2) { printf("ERR need at least 2 sensors (found %d); run scan\n", n); return 1; }

    // Statistics are taken on each sensor minus the array mean of the same sweep,
    // so a slow room drift common to all sensors cancels out of both the offset
    // and the noise figure. Only sweeps where every sensor read are used.
    double dsum[TEMP_MAX_SENSORS] = {0}, dsumsq[TEMP_MAX_SENSORS] = {0};
    int cnt[TEMP_MAX_SENSORS] = {0};
    int full = 0;
    double amsum = 0;
    int edge = seconds / 10;                       // first/last 10 % for the drift check
    double head = 0, tail = 0;
    int head_n = 0, tail_n = 0;
    float raw[TEMP_MAX_SENSORS];

    printf("Calibrating %d sensors for %d s. Keep them together, still air, no hands.\n", n, seconds);
    TickType_t wake = xTaskGetTickCount();
    for (int k = 0; k < seconds; k++) {
        if (k) vTaskDelayUntil(&wake, pdMS_TO_TICKS(1000));
        temp_read_all(raw, NULL);
        double am = 0;
        int an = 0;
        float lo = INFINITY, hi = -INFINITY;
        for (int i = 0; i < n; i++) {
            if (isnan(raw[i])) continue;
            cnt[i]++;
            am += raw[i];
            an++;
            if (raw[i] < lo) lo = raw[i];
            if (raw[i] > hi) hi = raw[i];
        }
        if (an) am /= an;
        if (an == n) {
            for (int i = 0; i < n; i++) {
                double d = raw[i] - am;
                dsum[i] += d;
                dsumsq[i] += d * d;
            }
            amsum += am;
            full++;
        }
        if (an) {
            if (k < edge)            { head += am; head_n++; }
            if (k >= seconds - edge) { tail += am; tail_n++; }
        }
        if ((k + 1) % 10 == 0 || k + 1 == seconds) {
            if (an) printf("  %4d/%d s  mean %.3f C  spread %.3f C  (%d/%d read)\n",
                           k + 1, seconds, am, hi - lo, an, n);
            else    printf("  %4d/%d s  no sensor read\n", k + 1, seconds);
        }
    }

    if (full < CAL_MIN_VALID * seconds) {
        printf("ERR only %d/%d sweeps read every sensor; nothing saved. Reads per sensor:\n", full, seconds);
        for (int i = 0; i < n; i++) {
            const temp_sensor_t *s = temp_sensor(i);
            printf("  ch%u 0x%02X  %d/%d\n", s->ch, s->addr, cnt[i], seconds);
        }
        return 1;
    }

    // dev[i]: sensor i's mean difference from the array; sd[i]: its scatter about the array.
    float dev[TEMP_MAX_SENSORS], sd[TEMP_MAX_SENSORS], sorted[TEMP_MAX_SENSORS];
    for (int i = 0; i < n; i++) {
        double m = dsum[i] / full;
        double var = dsumsq[i] / full - m * m;
        dev[i] = sorted[i] = (float)m;
        sd[i] = (float)sqrt(var > 0 ? var : 0);
    }
    qsort(sorted, n, sizeof(float), cmp_float);
    float med = (n % 2) ? sorted[n / 2] : 0.5f * (sorted[n / 2 - 1] + sorted[n / 2]);
    float array_mean = (float)(amsum / full);

    float offs[TEMP_MAX_SENSORS];
    int warnings = 0;
    printf("\nreference (median sensor): %.3f C over %d full sweeps\n", array_mean + med, full);
    printf("sensor     samples    mean   sd(rel)  offset\n");
    for (int i = 0; i < n; i++) {
        const temp_sensor_t *s = temp_sensor(i);
        offs[i] = med - dev[i];
        printf("ch%u 0x%02X   %4d/%-4d %7.3f  %6.3f  %+7.3f", s->ch, s->addr, cnt[i], seconds,
               array_mean + dev[i], sd[i], offs[i]);
        float spec = s->type == TEMP_MCP9808 ? CAL_SPEC_C : CAL_SPEC_LM75_C;
        if (fabsf(offs[i]) > spec) { printf("  <- beyond the +/-%.1f C spec", spec); warnings++; }
        if (sd[i] > CAL_NOISE_WARN_C)    { printf("  <- noisy (air movement?)"); warnings++; }
        printf("\n");
    }
    float drift = (head_n && tail_n) ? (float)(tail / tail_n - head / head_n) : 0;
    printf("array drift over the run: %+.3f C\n", drift);
    if (fabsf(drift) > CAL_DRIFT_WARN_C) {
        printf("WARN the room moved %.2f C during the run. Common drift cancels, but sensors with\n"
               "     different thermal mass lag apart; if sd(rel) is high, let it settle and rerun.\n", drift);
        warnings++;
    }
    if (warnings) printf("%d warning(s); check them before trusting these offsets.\n", warnings);

    if (!save) { printf("dry run; nothing saved\n"); return 0; }
    esp_err_t err = temp_cal_save(offs);
    if (err != ESP_OK) { printf("ERR saving: %s\n", esp_err_to_name(err)); return 1; }
    printf("OK offsets saved to NVS (cal show / cal clear)\n");
    return 0;
}

// cal [seconds] [dry] | cal show | cal clear
static int cmd_cal(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "show") == 0) return cal_show();
    if (argc >= 2 && strcmp(argv[1], "clear") == 0) {
        esp_err_t err = temp_cal_clear();
        if (err != ESP_OK) { printf("ERR %s\n", esp_err_to_name(err)); return 1; }
        printf("OK offsets cleared\n");
        return 0;
    }
    int seconds = CAL_DEFAULT_S;
    bool save = true;
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "dry") == 0) save = false;
        else seconds = atoi(argv[a]);
    }
    if (seconds < CAL_MIN_S || seconds > CAL_MAX_S) {
        printf("usage: cal [seconds %d-%d, default %d] [dry] | cal show | cal clear\n",
               CAL_MIN_S, CAL_MAX_S, CAL_DEFAULT_S);
        return 1;
    }
    return cal_run(seconds, save);
}

// tname | tname <index> <name> | tname <index> -
static int cmd_tname(int argc, char **argv)
{
    int n = temp_count();
    if (argc == 1) {
        char key[TEMP_NAME_LEN + 8];
        for (int i = 0; i < n; i++) {
            const temp_sensor_t *s = temp_sensor(i);
            temp_key(s, key, sizeof(key));
            printf("  [%d] ch%u 0x%02X  field t_%s\n", i, s->ch, s->addr, key);
        }
        if (!n) printf("no sensors; run scan\n");
        return 0;
    }
    if (argc != 3) { printf("usage: tname | tname <index> <name> | tname <index> -   (index from scan)\n"); return 1; }
    char *end;
    long i = strtol(argv[1], &end, 10);
    if (*end || i < 0 || i >= n) { printf("ERR no sensor [%s]; see scan\n", argv[1]); return 1; }
    const char *name = strcmp(argv[2], "-") == 0 ? NULL : argv[2];
    esp_err_t err = temp_name_set((int)i, name);
    if (err == ESP_ERR_INVALID_ARG)        printf("ERR names are 1-%d characters of a-z 0-9 _\n", TEMP_NAME_LEN - 1);
    else if (err == ESP_ERR_INVALID_STATE) printf("ERR another sensor is already called %s\n", name);
    else if (err != ESP_OK)                printf("ERR %s\n", esp_err_to_name(err));
    else                                   printf("OK [%ld] %s\n", i, name ? name : "unnamed");
    return err == ESP_OK ? 0 : 1;
}

// i2cget <ch|-1> <addr> <reg> [len]
static int cmd_i2cget(int argc, char **argv)
{
    if (argc < 4) { printf("usage: i2cget <ch|-1> <addr> <reg> [len 1-16]\n"); return 1; }
    int ch = atoi(argv[1]);
    uint8_t addr = (uint8_t)strtoul(argv[2], NULL, 0), reg = (uint8_t)strtoul(argv[3], NULL, 0);
    int len = argc > 4 ? atoi(argv[4]) : 2;
    if (len < 1 || len > 16 || ch < -1 || ch >= TEMP_MUX_CHANNELS) { printf("ERR bad argument\n"); return 1; }
    uint8_t buf[16];
    esp_err_t err = temp_raw_read(ch, addr, reg, buf, len);
    if (err != ESP_OK) { printf("ERR %s\n", esp_err_to_name(err)); return 1; }
    printf("ch%d 0x%02X reg 0x%02X:", ch, addr, reg);
    for (int i = 0; i < len; i++) printf(" %02X", buf[i]);
    printf("\n");
    return 0;
}

void temp_cmds_register(void)
{
    const esp_console_cmd_t diag = { .command = "i2cget", .help = "i2cget <ch|-1> <addr> <reg> [len]: raw register read", .func = cmd_i2cget };
    ESP_ERROR_CHECK(esp_console_cmd_register(&diag));
    const esp_console_cmd_t cmds[] = {
        { .command = "scan",  .help = "scan: list I2C devices per mux channel and rebuild the sensor list", .func = cmd_scan },
        { .command = "temps", .help = "temps [count] [raw]: read every sensor once a second",               .func = cmd_temps },
        { .command = "cal",   .help = "cal [seconds] [dry] | show | clear: match sensors held at one temperature", .func = cmd_cal },
        { .command = "tname", .help = "tname | tname <index> <name> | tname <index> -: location names (MQTT field t_<name>)", .func = cmd_tname },
    };
    for (size_t i = 0; i < sizeof(cmds) / sizeof(cmds[0]); i++) {
        ESP_ERROR_CHECK(esp_console_cmd_register(&cmds[i]));
    }
}
