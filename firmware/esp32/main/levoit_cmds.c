// Console commands for the Levoit: set a level, press buttons, calibrate the power table and
// test the fan's behaviour (wrap-around, resume level, display wake).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "esp_console.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "levoit.h"

#define ON_DELTA_W   1.0f     // power step that means the fan switched on
#define ON_THRESHOLD_W 1.5f   // above this the fan is running (it reads 0.00 W when off)
#define MAX_SWEEP    30
#define WAKE_PROBE_S 12       // idle before cal's first press, to see whether the display sleeps

static int64_t now_us(void) { return esp_timer_get_time(); }
static uint32_t cal_settle(void) { uint32_t s = levoit_table()->settle_ms; return s < 10000 ? 10000 : s; }
static uint32_t cal_window(void) { uint32_t w = levoit_table()->window_ms; return w < 4000 ? 4000 : w; }

static bool rd(lv_reading_t *r, uint32_t settle, uint32_t window, const char *label)
{
    if (!levoit_read(r, settle, window)) { printf("ERR no power readings on %s\n", LV_POWER_TOPIC); return false; }
    float err;
    int est = levoit_estimate(r->mean_w, &err);
    if (est == LV_UNKNOWN) printf("  %-18s %7.2f W  (sd %.2f, n %d)\n", label, r->mean_w, r->sd_w, r->n);
    else printf("  %-18s %7.2f W  (sd %.2f, n %d) -> level %d (off by %.2f W)\n",
                label, r->mean_w, r->sd_w, r->n, est, err);
    return true;
}

// Take the fan away from the controller for a console job.
static bool begin(const char *what, bool need_table)
{
    if (need_table && !levoit_table()->valid) { printf("ERR no power table: run `fan cal` first\n"); return false; }
    if (!levoit_power_fresh()) {
        printf("ERR no fresh power readings on %s (Wi-Fi/MQTT up? tapo poller running? `net`)\n", LV_POWER_TOPIC);
        return false;
    }
    levoit_set_target(LV_UNKNOWN, what, 0);
    if (!levoit_acquire(120000)) { printf("ERR controller busy\n"); return false; }
    return true;
}

static void finish(void) { levoit_release(); printf("fan is in manual mode now; `fan <level>` hands it back to the controller\n"); }

// ---------------------------------------------------------------- calibration

// Switch the fan on from whatever state it is in. Returns false if POWER never changed anything.
static bool switch_on(float *off_w, float *on_w, float *noise_acc, int *noise_n, int *eaten)
{
    // A running fan whose display has gone to sleep swallows the first press, so switching off
    // is two power presses (the first only wakes it; cal waits long enough that it is asleep).
    // Switching on from off is a lone power press. An off fan draws next to nothing.
    lv_reading_t r;
    if (!rd(&r, 0, cal_window(), "start")) return false;
    float prev = r.mean_w;
    *noise_acc += r.sd_w; (*noise_n)++;
    for (int i = 0; i < 5; i++) {
        bool running = prev >= ON_THRESHOLD_W;
        if (running) {
            while (now_us() - levoit_last_press_us() < WAKE_PROBE_S * 1000000LL) vTaskDelay(pdMS_TO_TICKS(200));
            levoit_press(LV_BTN_POWER);   // wake
        }
        levoit_press(LV_BTN_POWER);
        if (!rd(&r, cal_settle(), cal_window(), running ? "wake + power" : "power")) return false;
        *noise_acc += r.sd_w; (*noise_n)++;
        if (!running && r.mean_w > prev + ON_DELTA_W) { *off_w = prev; *on_w = r.mean_w; return true; }
        if (running && r.mean_w < ON_THRESHOLD_W) { prev = r.mean_w; continue; }   // now off
        (*eaten)++;
        printf("  (that did not switch the fan %s)\n", running ? "off" : "on");
        prev = r.mean_w;
    }
    printf("ERR could not switch the fan off and on: check the IR LEDs point at the fan and the plug is on\n");
    return false;
}

static int cmd_cal(bool dry)
{
    if (!begin("cal", false)) return 1;
    lv_table_t t = *levoit_table();
    float noise = 0, off = 0, on = 0;
    int nn = 0, eaten = 0;
    int ret = 1;
    lv_reading_t r;
    char label[24];

    printf("Calibrating (about 5 min). Keep the remote away and don't touch the fan.\n");
    if (!switch_on(&off, &on, &noise, &nn, &eaten)) goto out;
    // The motor overshoots after switching on (seen: 18.6 W settling to 16.0 W): read until two
    // readings agree, or that settling looks like the first press acting.
    for (int i = 0; i < 6; i++) {
        if (!rd(&r, 0, cal_window(), "settling")) goto out;
        float steady = fmaxf(0.25f, 3.0f * noise / nn);
        bool done = fabsf(r.mean_w - on) < steady;
        on = r.mean_w;
        if (done) break;
    }
    printf("  off = %.2f W, switched on at %.2f W\n", off, on);

    // Sweep up one level at a time. Count a level only when the power moves by > thr.
    // Step 1 is a single press after WAKE_PROBE_S of idle: if it does nothing, the display was
    // asleep and swallowed it, so every later step sends a wake press first (steps are always
    // further apart than the display stays awake).
    float vals[MAX_SWEEP + 2];
    int nv = 0, drop_at = -1, flat = 0;
    bool rose = false, sat = false;
    vals[nv++] = on;
    float prev = on;
    t.wake = 0;
    while (now_us() - levoit_last_press_us() < WAKE_PROBE_S * 1000000LL) vTaskDelay(pdMS_TO_TICKS(200));
    for (int k = 1; k <= MAX_SWEEP; k++) {
        float thr = fmaxf(0.25f, 3.0f * noise / nn);
        if (t.wake) levoit_press(LV_BTN_UP);    // wake the display
        levoit_press(LV_BTN_UP);
        snprintf(label, sizeof(label), "up #%d%s", k, t.wake ? " (+wake)" : "");
        if (!rd(&r, cal_settle(), cal_window(), label)) goto out;
        noise += r.sd_w; nn++;
        float d = r.mean_w - prev;
        if (fabsf(d) < thr) {
            if (k == 1) {
                t.wake = 1;
                if (t.wake_idle_s > 5) t.wake_idle_s = 5;
                printf("  (first press after %d s idle did nothing: display wake press needed)\n", WAKE_PROBE_S);
                continue;
            }
            if (rose && ++flat >= 2) { sat = true; break; }
            continue;
        }
        flat = 0;
        if (d < 0) { if (drop_at < 0) drop_at = nv; }
        else rose = true;
        vals[nv++] = r.mean_w;
        prev = r.mean_w;
        if (drop_at >= 0 && nv - drop_at >= LV_LEVELS) break;
    }

    if (drop_at >= 0 && nv - drop_at >= LV_LEVELS) {
        t.wraps = 1;
        for (int i = 0; i < LV_LEVELS; i++) t.w[i + 1] = vals[drop_at + i];
        printf("  -> speed WRAPS (12 -> 1 on up)\n");
    } else if (sat) {
        // Up stops at 12: walk down to 1 one press at a time.
        t.wraps = 0;
        float down[LV_LEVELS + 4];
        int nd = 0;
        down[nd++] = prev;
        flat = 0;
        for (int k = 1; k <= LV_LEVELS + 3 && nd < LV_LEVELS; k++) {
            float thr = fmaxf(0.25f, 3.0f * noise / nn);
            if (t.wake) levoit_press(LV_BTN_DOWN);   // wake the display
            levoit_press(LV_BTN_DOWN);
            snprintf(label, sizeof(label), "down #%d", k);
            if (!rd(&r, cal_settle(), cal_window(), label)) goto out;
            noise += r.sd_w; nn++;
            if (fabsf(r.mean_w - prev) < thr) { if (++flat >= 2) break; continue; }
            flat = 0;
            down[nd++] = r.mean_w;
            prev = r.mean_w;
        }
        if (nd != LV_LEVELS) { printf("ERR found %d distinct levels going down, expected %d\n", nd, LV_LEVELS); goto out; }
        for (int i = 0; i < LV_LEVELS; i++) t.w[LV_LEVELS - i] = down[i];
        printf("  -> speed STOPS at 12 (no wrap)\n");
    } else {
        printf("ERR could not find 12 levels in %d presses (%d distinct readings). Levels may be too\n"
               "    close in power to tell apart, or presses were missed. Try `fan set settle 8000`.\n",
               MAX_SWEEP, nv);
        goto out;
    }
    t.w[0] = off;
    t.noise_w = noise / nn;

    // Sanity: strictly increasing, gaps vs noise.
    float min_gap = INFINITY;
    int min_at = 0;
    for (int i = 0; i < LV_LEVELS; i++) {
        float g = t.w[i + 1] - t.w[i];
        if (g < min_gap) { min_gap = g; min_at = i; }
    }
    printf("\n  level   W        gap\n");
    for (int i = 0; i <= LV_LEVELS; i++) {
        printf("  %5d %7.2f  %7.2f\n", i, t.w[i], i ? t.w[i] - t.w[i - 1] : 0.0f);
    }
    printf("  noise (sd of a reading) %.2f W, smallest gap %.2f W between %d and %d\n",
           t.noise_w, min_gap, min_at, min_at + 1);
    if (min_gap <= 0) { printf("ERR power is not increasing with level; not saved\n"); goto out; }
    if (min_gap < 3 * t.noise_w) printf("WARN smallest gap is under 3x the noise: those levels may be confused\n");
    printf("  display wake press: %s\n", t.wake ? "needed (run `fan test wake` to time it)" : "not needed");
    if (eaten) printf("NOTE %d power press(es) did nothing\n", eaten);

    t.valid = 1;
    if (dry) { printf("dry run: not saved\n"); ret = 0; goto out; }
    if (levoit_table_save(&t) != ESP_OK) { printf("ERR saving table\n"); goto out; }
    float err;
    printf("saved. The fan switched on at level %d (run `fan test resume` to see if it resumes the last level)\n",
           levoit_estimate(on, &err));
    ret = 0;
out:
    finish();
    return ret;
}

// ---------------------------------------------------------------- tests

static int drive_or_fail(int level)
{
    int got = levoit_drive(level, true);
    if (got != level) printf("  FAIL could not reach level %d (measured %d)\n", level, got);
    return got == level;
}

static int test_wrap(void)
{
    printf("== wrap: does up from 12 go to 1, and down from 1 go to 12?\n");
    lv_reading_t r;
    if (!drive_or_fail(LV_LEVELS)) return -1;
    levoit_wake_if_idle(LV_BTN_UP);
    levoit_press(LV_BTN_UP);
    if (!rd(&r, levoit_table()->settle_ms, levoit_table()->window_ms, "up from 12")) return -1;
    int up = levoit_estimate(r.mean_w, NULL);
    if (!drive_or_fail(1)) return -1;
    levoit_wake_if_idle(LV_BTN_DOWN);
    levoit_press(LV_BTN_DOWN);
    if (!rd(&r, levoit_table()->settle_ms, levoit_table()->window_ms, "down from 1")) return -1;
    int down = levoit_estimate(r.mean_w, NULL);

    int wraps = (up == 1 && down == LV_LEVELS) ? 1 : (up == LV_LEVELS && down == 1) ? 0 : -1;
    printf("  RESULT up from 12 -> %d, down from 1 -> %d: %s\n", up, down,
           wraps == 1 ? "WRAPS" : wraps == 0 ? "STOPS at the ends" : "UNCLEAR (rerun)");
    if (wraps >= 0 && wraps != levoit_table()->wraps) {
        lv_table_t t = *levoit_table();
        t.wraps = wraps;
        levoit_table_save(&t);
        printf("  table updated: wraps=%d\n", wraps);
    }
    return wraps;
}

static int test_resume(void)
{
    printf("== resume: which level does the fan start at after off/on?\n");
    static const int probe[] = { 4, 9 };
    int got[2];
    lv_reading_t r;
    for (int i = 0; i < 2; i++) {
        if (!drive_or_fail(probe[i])) return -1;
        levoit_wake_if_idle(LV_BTN_POWER);   // only when the display has slept, so it is swallowed
        levoit_press(LV_BTN_POWER);
        if (!rd(&r, levoit_table()->settle_ms, levoit_table()->window_ms, "power off")) return -1;
        if (levoit_estimate(r.mean_w, NULL) != 0) { printf("  FAIL fan did not switch off\n"); return -1; }
        printf("  waiting 10 s off\n");
        vTaskDelay(pdMS_TO_TICKS(10000));
        got[i] = 0;
        for (int tries = 0; tries < 2 && got[i] == 0; tries++) {
            levoit_press(LV_BTN_POWER);
            if (!rd(&r, levoit_table()->settle_ms + 2000, levoit_table()->window_ms, "power on")) return -1;
            got[i] = levoit_estimate(r.mean_w, NULL);
            if (got[i] == 0) printf("  (power press did nothing, pressing again)\n");
        }
        printf("  was at %d -> came back on at %d\n", probe[i], got[i]);
    }
    if (got[0] == probe[0] && got[1] == probe[1]) printf("  RESULT RESUMES the last level\n");
    else if (got[0] == got[1]) printf("  RESULT always starts at level %d\n", got[0]);
    else printf("  RESULT UNCLEAR (%d, %d)\n", got[0], got[1]);
    return 0;
}

static int test_wake(void)
{
    // Each probe: from `base` with the display asleep, "down, down" (wake + one step) leaves the
    // display awake at base-1. Wait exactly idle_s, press up once, then read: back at base means
    // the display was still awake; base-1 means it had slept and swallowed the press.
    printf("== wake: how long does the display stay awake after a press? (about 4 min)\n");
    static const int idle_s[] = { 1, 2, 3, 4, 6, 8 };
    const int base = 6;
    int awake_max = 0, eaten_min = 0;
    lv_reading_t r;
    for (size_t i = 0; i < sizeof(idle_s) / sizeof(idle_s[0]); i++) {
        if (!drive_or_fail(base)) return -1;
        while (now_us() - levoit_last_press_us() < 12000000LL) vTaskDelay(pdMS_TO_TICKS(200));
        levoit_press(LV_BTN_DOWN);   // wake (swallowed)
        levoit_press(LV_BTN_DOWN);   // acts: base - 1
        int64_t until = levoit_last_press_us() + idle_s[i] * 1000000LL;
        while (now_us() < until) vTaskDelay(pdMS_TO_TICKS(20));
        levoit_press(LV_BTN_UP);
        char label[24];
        snprintf(label, sizeof(label), "up %ds after", idle_s[i]);
        if (!rd(&r, levoit_table()->settle_ms, levoit_table()->window_ms, label)) return -1;
        int est = levoit_estimate(r.mean_w, NULL);
        bool acted = est == base, swallowed = est == base - 1;
        printf("  %d s after the last press: one up press -> level %d: %s\n", idle_s[i], est,
               acted ? "acted (display awake)" : swallowed ? "SWALLOWED (display asleep)" : "unexpected");
        if (swallowed && !eaten_min) eaten_min = idle_s[i];
        if (acted && !eaten_min) awake_max = idle_s[i];
    }
    lv_table_t t = *levoit_table();
    if (!eaten_min) {
        printf("  RESULT no wake press needed (up to %d s idle)\n", awake_max);
        t.wake = 0;
    } else {
        t.wake = 1;
        // a wake press once idle exceeds the longest idle at which a press still acted
        t.wake_idle_s = (uint16_t)(awake_max ? awake_max : 1);
        printf("  RESULT first press is swallowed after %d-%d s idle; wake press when idle > %u s\n",
               awake_max, eaten_min, t.wake_idle_s);
    }
    levoit_table_save(&t);
    return t.wake;
}

static int test_steps(void)
{
    printf("== steps: end-to-end level changes, each verified by power\n");
    static const int seq[] = { 3, 11, 1, 12, 6, 0, 7, 2, 0 };
    int pass = 0, n = sizeof(seq) / sizeof(seq[0]);
    for (int i = 0; i < n; i++) {
        int64_t t0 = now_us();
        printf("  -> %d\n", seq[i]);
        int got = levoit_drive(seq[i], true);
        printf("  %s level %d in %.1f s\n", got == seq[i] ? "OK  " : "FAIL", seq[i], (now_us() - t0) / 1e6);
        pass += got == seq[i];
    }
    printf("  RESULT %d/%d targets reached and verified\n", pass, n);
    return pass == n ? 0 : -1;
}

static int cmd_test(const char *which)
{
    bool all = strcmp(which, "all") == 0;
    if (!all && strcmp(which, "wrap") && strcmp(which, "resume") && strcmp(which, "wake") && strcmp(which, "steps")) {
        printf("usage: fan test wrap|resume|wake|steps|all\n");
        return 1;
    }
    if (!begin("test", true)) return 1;
    if (all || !strcmp(which, "wrap"))   test_wrap();
    if (all || !strcmp(which, "resume")) test_resume();
    if (all || !strcmp(which, "wake"))   test_wake();
    if (all || !strcmp(which, "steps"))  test_steps();
    finish();
    return 0;
}

// ---------------------------------------------------------------- the `fan` command

static void print_table(void)
{
    const lv_table_t *t = levoit_table();
    if (!t->valid) { printf("no table (run `fan cal`)\n"); return; }
    printf("level      W     gap\n");
    for (int i = 0; i <= LV_LEVELS; i++) printf("%5d %7.2f %7.2f\n", i, t->w[i], i ? t->w[i] - t->w[i - 1] : 0.0f);
    printf("noise %.2f W, wraps=%d wake=%d wake_idle=%us settle=%ums window=%ums\n",
           t->noise_w, t->wraps, t->wake, t->wake_idle_s, t->settle_ms, t->window_ms);
}

static int cmd_set(int argc, char **argv)
{
    if (argc < 4) { printf("usage: fan set settle|window|wake|wake_idle|wraps <value>\n"); return 1; }
    lv_table_t t = *levoit_table();
    long v = strtol(argv[3], NULL, 0);
    if      (!strcmp(argv[2], "settle"))    t.settle_ms = v < 1000 ? 1000 : v > 30000 ? 30000 : v;
    else if (!strcmp(argv[2], "window"))    t.window_ms = v < 1500 ? 1500 : v > 20000 ? 20000 : v;
    else if (!strcmp(argv[2], "wake"))      t.wake = v != 0;
    else if (!strcmp(argv[2], "wake_idle")) t.wake_idle_s = v < 1 ? 1 : v > 3600 ? 3600 : v;
    else if (!strcmp(argv[2], "wraps"))     t.wraps = v != 0;
    else { printf("ERR unknown setting %s\n", argv[2]); return 1; }
    if (levoit_table_save(&t) != ESP_OK) { printf("ERR saving\n"); return 1; }
    print_table();
    return 0;
}

static int cmd_press(int argc, char **argv)
{
    if (argc < 3) { printf("usage: fan press power|up|down [n]\n"); return 1; }
    lv_btn_t b;
    if      (!strcmp(argv[2], "power")) b = LV_BTN_POWER;
    else if (!strcmp(argv[2], "up"))    b = LV_BTN_UP;
    else if (!strcmp(argv[2], "down"))  b = LV_BTN_DOWN;
    else { printf("ERR button must be power, up or down\n"); return 1; }
    int n = argc > 3 ? atoi(argv[3]) : 1;
    n = n < 1 ? 1 : n > 24 ? 24 : n;
    levoit_set_target(LV_UNKNOWN, "console", 0);
    if (!levoit_acquire(60000)) { printf("ERR controller busy\n"); return 1; }
    for (int i = 0; i < n; i++) levoit_press(b);
    lv_reading_t r;
    if (levoit_power_fresh()) rd(&r, levoit_table()->settle_ms, levoit_table()->window_ms, "then");
    levoit_release();
    return 0;
}

static int cmd_watch(int secs)
{
    for (int i = 0; i < secs; i++) {
        float w, err;
        uint32_t age;
        if (levoit_latest(&w, &age)) {
            int est = levoit_estimate(w, &err);
            printf("%7.2f W  age %4lu ms  -> level %d\n", w, (unsigned long)age, est);
        } else {
            printf("no readings yet\n");
        }
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
    return 0;
}

static int cmd_fan(int argc, char **argv)
{
    if (argc < 2) { levoit_print_status(); return 0; }
    const char *a = argv[1];
    if (!strcmp(a, "cal"))     return cmd_cal(argc > 2 && !strcmp(argv[2], "dry"));
    if (!strcmp(a, "test"))    return cmd_test(argc > 2 ? argv[2] : "");
    if (!strcmp(a, "press"))   return cmd_press(argc, argv);
    if (!strcmp(a, "set"))     return cmd_set(argc, argv);
    if (!strcmp(a, "watch"))   return cmd_watch(argc > 2 ? atoi(argv[2]) : 20);
    if (!strcmp(a, "release")) { levoit_set_target(LV_UNKNOWN, "console", 0); printf("manual: controller holds off\n"); return 0; }
    if (!strcmp(a, "table")) {
        if (argc > 2 && !strcmp(argv[2], "clear")) return levoit_table_clear() == ESP_OK ? 0 : 1;
        print_table();
        return 0;
    }
    if (!strcmp(a, "read")) {
        lv_reading_t r;
        return rd(&r, 0, levoit_table()->window_ms, "now") ? 0 : 1;
    }
    int level = !strcmp(a, "off") ? 0 : (int)strtol(a, NULL, 10);
    if ((strcmp(a, "off") && (a[0] < '0' || a[0] > '9')) || level < 0 || level > LV_LEVELS) {
        printf("usage: fan [<0-12>|off|release|read|watch [s]|press <btn> [n]|cal [dry]|test <what>|table [clear]|set <k> <v>]\n");
        return 1;
    }
    levoit_set_target(level, "console", 0);
    int64_t t0 = now_us();
    bool ok = levoit_wait_done(120000);
    printf("%s level %d after %.1f s\n", ok ? "OK" : "NOT CONFIRMED", level, (now_us() - t0) / 1e6);
    levoit_print_status();
    return ok ? 0 : 1;
}

void levoit_cmds_register(void)
{
    const esp_console_cmd_t cmd = {
        .command = "fan",
        .help = "Levoit: fan | fan <0-12>|off | release | read | watch [s] | press power|up|down [n] |\n"
                "  cal [dry] | test wrap|resume|wake|steps|all | table [clear] | set settle|window|wake|wake_idle|wraps <v>",
        .func = cmd_fan,
    };
    ESP_ERROR_CHECK(esp_console_cmd_register(&cmd));
}
