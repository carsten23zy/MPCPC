// Temperature sensors behind a PCA9548A I2C multiplexer.
//
// The sensor list is built by scanning every mux channel for MCP9808s
// (0x18-0x1F, checked against the manufacturer and device IDs) and
// LM75-family parts such as LM75A/B or PCT2075 (0x48-0x4F, checked by a
// plausible, repeatable temperature read), so any mix of channels,
// addresses and the two families works. Calibration offsets are kept
// in NVS keyed by (channel, address); if a sensor with a unique address
// moves to another channel, its offset follows it.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#define TEMP_I2C_SDA_GPIO    6
#define TEMP_I2C_SCL_GPIO    7
#define TEMP_MUX_RESET_GPIO  15     // PCA9548A RESET, active low
#define TEMP_MUX_ADDR        0x70   // A0-A2 to GND
#define TEMP_I2C_HZ          50000  // long sensor leads; see the design doc
#define TEMP_MUX_CHANNELS    8
#define TEMP_MAX_SENSORS     16
#define TEMP_NAME_LEN        12     // location name incl. NUL: [a-z0-9_], up to 11 chars

typedef enum { TEMP_MCP9808, TEMP_LM75 } temp_type_t;

typedef struct {
    uint8_t ch;          // mux channel 0-7
    uint8_t addr;        // 0x18-0x1F (MCP9808) or 0x48-0x4F (LM75)
    temp_type_t type;
    bool    has_offset;
    float   offset;      // degC, added to the raw reading
    char    name[TEMP_NAME_LEN];   // location name ("" = none); see temp_name_set
} temp_sensor_t;

esp_err_t temp_init(void);       // bus, mux, scan, load calibration
int  temp_scan(void);            // rebuild the sensor list; returns the count
void temp_scan_print(void);      // print every I2C address that ACKs, per channel
// Diagnostic: read len bytes from reg of any device; ch -1 = no mux channel.
esp_err_t temp_raw_read(int ch, uint8_t addr, uint8_t reg, uint8_t *buf, size_t len);
int  temp_count(void);
const char *temp_type_name(temp_type_t t);
const temp_sensor_t *temp_sensor(int i);

// Read every sensor once. raw[i] / cal[i] get degC, or NAN on failure
// (cal[i] equals raw[i] when that sensor has no offset). Either may be NULL.
// Returns the number of sensors read successfully.
int temp_read_all(float *raw, float *cal);

// Read every sensor once and copy the sensor list taken under the same lock, so
// readings and names/offsets always belong together. sens gets n entries, raw
// gets degC (uncalibrated) or NAN. Returns the layout generation, which changes
// whenever the list, an offset or a name changes.
uint32_t temp_snapshot(temp_sensor_t *sens, float *raw, int *n);
uint32_t temp_layout_gen(void);

// The JSON field suffix for a sensor: its name, or "c<ch>_<addr hex>" without one.
void temp_key(const temp_sensor_t *s, char *buf, size_t cap);

// Give sensor i a location name, kept in NVS by (channel, address) like the offsets.
// NULL or "" removes it. Refuses invalid names and names another sensor already has.
esp_err_t temp_name_set(int i, const char *name);

// offsets[i] for sensor i; NAN leaves that sensor uncalibrated.
esp_err_t temp_cal_save(const float *offsets);
esp_err_t temp_cal_clear(void);
