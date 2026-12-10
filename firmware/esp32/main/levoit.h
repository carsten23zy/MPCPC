// Levoit tower fan: absolute level 0-12 over IR, confirmed by the fan's Tapo P110 power reading.
//
// The remote only has power / speed up / speed down, the fan may wrap from 12 to 1, may resume
// its last level when switched on, and may swallow the first press after idle to wake its
// display. Counting presses is therefore not trusted: the controller presses, waits for the
// P110 reading (cooling/power/levoit, via the hub) to settle, looks the power up in a
// calibrated per-level table, and presses again until the measured level is the target.
//
// MQTT:  cooling/levoit/cmd    in   {"ts","seq","mode","level"}   level 0 = off, 1..12
//        cooling/power/levoit  in   {"ts","seq","p_w",...}        from the hub's Tapo poller
//        cooling/levoit/state  out  1 Hz, see levoit.c publish_state()
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"
#include "ir.h"

#define LV_LEVELS      12
#define LV_UNKNOWN     (-1)       // level not known / no target (manual)

#define LV_NEC_ADDR    0x05
#define LV_NEC_POWER   0x01
#define LV_NEC_UP      0x04
#define LV_NEC_DOWN    0x06

#define LV_CMD_TOPIC   "cooling/levoit/cmd"
#define LV_STATE_TOPIC "cooling/levoit/state"
#define LV_POWER_TOPIC "cooling/power/levoit"

typedef enum { LV_BTN_POWER, LV_BTN_UP, LV_BTN_DOWN } lv_btn_t;

// Per-level power, from `fan cal`. w[0] is the off (standby) draw, w[1..12] the levels.
typedef struct {
    float   w[LV_LEVELS + 1];
    float   noise_w;          // typical SD of a settled window, for the match tolerance
    uint8_t valid;
    uint8_t wraps;            // 1: up from 12 goes to 1 (and down from 1 to 12); 0: stops
    uint8_t wake;             // 1: first press after wake_idle_s is swallowed (display wake)
    uint8_t _pad;
    uint16_t wake_idle_s;     // idle time after which the display sleeps (when wake = 1)
    uint16_t settle_ms;       // wait after a press before reading power
    uint16_t window_ms;       // averaging window for one reading
} lv_table_t;

// A settled power reading.
typedef struct {
    float mean_w, sd_w;
    int   n;
} lv_reading_t;

esp_err_t levoit_init(void);

// New target from MQTT or the console. level LV_UNKNOWN = stop enforcing (manual).
void levoit_set_target(int level, const char *mode, uint32_t seq);

// Feed from net.c / ir.c.
void levoit_on_mqtt(const char *topic, int topic_len, const char *data, int data_len);
void levoit_on_ir(const ir_frame_t *f);

// --- primitives for the console, calibration and tests ---------------------------------------

// Take / release exclusive use of the fan (pauses the controller). Blocks up to timeout_ms.
bool levoit_acquire(uint32_t timeout_ms);
void levoit_release(void);

esp_err_t levoit_press(lv_btn_t b);                    // one IR press (no bookkeeping beyond counters)
// If the table says the display sleeps and it has been idle long enough, press wake_btn to wake
// it (only meaningful while the fan runs). Returns true if it pressed.
bool levoit_wake_if_idle(lv_btn_t wake_btn);
bool levoit_read(lv_reading_t *r, uint32_t settle_ms, uint32_t window_ms);   // false: no power feed
bool levoit_latest(float *w, uint32_t *age_ms);        // last P110 sample
int  levoit_estimate(float w, float *err_w);           // nearest table level (0..12), LV_UNKNOWN if no table
bool levoit_power_fresh(void);                         // a sample within the last 5 s

const lv_table_t *levoit_table(void);
esp_err_t levoit_table_save(const lv_table_t *t);
esp_err_t levoit_table_clear(void);

// Drive to `level` with the power-verified loop (caller holds levoit_acquire). Returns the
// measured level reached, or LV_UNKNOWN. verbose prints each round.
int levoit_drive(int level, bool verbose);

int64_t levoit_last_press_us(void);                    // esp_timer time of the last IR press

// Wait until the controller has finished the latest target. Returns true if it was verified.
bool levoit_wait_done(uint32_t timeout_ms);

void levoit_print_status(void);
void levoit_cmds_register(void);
