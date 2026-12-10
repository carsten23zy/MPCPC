// MCP9808 and LM75-family sensors behind a PCA9548A, on the ESP-IDF i2c_master driver.
#include "temp.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "esp_log.h"
#include "esp_rom_sys.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "nvs.h"

static const char *TAG = "temp";

#define TIMEOUT_MS      50
#define MCP_ADDR_FIRST  0x18
#define MCP_ADDR_LAST   0x1F
#define LM75_ADDR_FIRST 0x48
#define LM75_ADDR_LAST  0x4F
#define LM75_REG_TEMP   0x00
#define LM75_REG_CONF   0x01
#define MCP_REG_TA      0x05
#define MCP_REG_MANUF   0x06   // reads 0x0054
#define MCP_REG_DEVID   0x07   // upper byte 0x04
#define MCP_REG_RES     0x08
#define MCP_RES_0625    0x03   // 0.0625 degC, 250 ms conversion

#define NVS_NS   "tempcal"
#define NVS_KEY  "v1"
#define NVS_NAME_KEY  "names1"
#define MAX_NAMES     32      // saved names, including sensors not plugged in right now

typedef struct {
    uint8_t ch;
    uint8_t addr;
    float   offset;
} cal_entry_t;

typedef struct {
    uint8_t ch;
    uint8_t addr;
    char    name[TEMP_NAME_LEN];
} name_entry_t;

static i2c_master_bus_handle_t s_bus;
static i2c_master_dev_handle_t s_mux;
static i2c_master_dev_handle_t s_dev[128];   // added on first use
static temp_sensor_t s_sens[TEMP_MAX_SENSORS];
static int s_n;
static SemaphoreHandle_t s_lock;
static volatile uint32_t s_gen = 1;          // layout generation, see temp_snapshot

static void mux_reset(void)
{
    gpio_set_level(TEMP_MUX_RESET_GPIO, 0);
    esp_rom_delay_us(10);
    gpio_set_level(TEMP_MUX_RESET_GPIO, 1);
    esp_rom_delay_us(10);
}

static esp_err_t mux_select(uint8_t mask)
{
    return i2c_master_transmit(s_mux, &mask, 1, TIMEOUT_MS);
}

// Clear a hung bus: reset the mux (disconnects every channel) and clock SCL.
static void bus_recover(void)
{
    mux_reset();
    i2c_master_bus_reset(s_bus);
}

static i2c_master_dev_handle_t dev(uint8_t addr)
{
    if (!s_dev[addr]) {
        const i2c_device_config_t cfg = {
            .dev_addr_length = I2C_ADDR_BIT_LEN_7,
            .scl_speed_hz = TEMP_I2C_HZ,
            .device_address = addr,
        };
        ESP_ERROR_CHECK(i2c_master_bus_add_device(s_bus, &cfg, &s_dev[addr]));
    }
    return s_dev[addr];
}

static esp_err_t reg_read(uint8_t addr, uint8_t reg, uint8_t *buf, size_t len)
{
    return i2c_master_transmit_receive(dev(addr), &reg, 1, buf, len, TIMEOUT_MS);
}

static esp_err_t reg_read16(uint8_t addr, uint8_t reg, uint16_t *val)
{
    uint8_t buf[2];
    esp_err_t err = reg_read(addr, reg, buf, 2);
    if (err == ESP_OK) *val = (uint16_t)(buf[0] << 8 | buf[1]);
    return err;
}

// A real one-byte read instead of i2c_master_probe, which gave phantom ACKs on this bus.
static bool acks(uint8_t addr)
{
    uint8_t b;
    return i2c_master_receive(dev(addr), &b, 1, TIMEOUT_MS) == ESP_OK;
}

static float mcp_to_c(uint16_t raw)
{
    float c = (raw & 0x0FFF) / 16.0f;
    return (raw & 0x1000) ? c - 256.0f : c;
}

// LM75 family: left-aligned two's complement, 9-12 bits depending on the part.
static float lm75_to_c(uint16_t raw) { return (int16_t)raw / 256.0f; }

static bool is_lm75(uint8_t addr)
{
    uint8_t conf;
    uint16_t t1, t2;
    if (reg_read(addr, LM75_REG_CONF, &conf, 1) != ESP_OK) return false;
    if (reg_read16(addr, LM75_REG_TEMP, &t1) != ESP_OK) return false;
    if (reg_read16(addr, LM75_REG_TEMP, &t2) != ESP_OK) return false;
    float c1 = lm75_to_c(t1), c2 = lm75_to_c(t2);
    return (t1 & 0x0F) == 0 && c1 > -40 && c1 < 125 && fabsf(c1 - c2) < 2;
}

static bool is_mcp9808(uint8_t addr)
{
    uint16_t manuf, dev;
    return reg_read16(addr, MCP_REG_MANUF, &manuf) == ESP_OK && manuf == 0x0054 &&
           reg_read16(addr, MCP_REG_DEVID, &dev) == ESP_OK && (dev >> 8) == 0x04;
}

// ---- calibration storage -------------------------------------------------

static int cal_load(cal_entry_t *e, int max)
{
    nvs_handle_t h;
    if (nvs_open(NVS_NS, NVS_READONLY, &h) != ESP_OK) return 0;
    size_t len = max * sizeof(*e);
    esp_err_t err = nvs_get_blob(h, NVS_KEY, e, &len);
    nvs_close(h);
    return err == ESP_OK ? (int)(len / sizeof(*e)) : 0;
}

// Match by (channel, address); fall back to address alone when only one
// saved entry has that address, so a re-plugged sensor keeps its offset.
static void cal_apply(void)
{
    cal_entry_t e[TEMP_MAX_SENSORS];
    int ne = cal_load(e, TEMP_MAX_SENSORS);
    for (int i = 0; i < s_n; i++) {
        temp_sensor_t *s = &s_sens[i];
        s->has_offset = false;
        int by_addr = -1, addr_hits = 0;
        for (int j = 0; j < ne; j++) {
            if (e[j].addr != s->addr) continue;
            if (e[j].ch == s->ch) { s->offset = e[j].offset; s->has_offset = true; break; }
            by_addr = j;
            addr_hits++;
        }
        if (!s->has_offset && addr_hits == 1) {
            s->offset = e[by_addr].offset;
            s->has_offset = true;
            ESP_LOGW(TAG, "sensor 0x%02X moved from ch%u to ch%u; offset kept",
                     s->addr, e[by_addr].ch, s->ch);
        }
    }
    if (ne > 0) {
        int applied = 0;
        for (int i = 0; i < s_n; i++) applied += s_sens[i].has_offset;
        ESP_LOGI(TAG, "calibration: %d saved offset(s), %d applied", ne, applied);
    }
    s_gen++;
}

esp_err_t temp_cal_save(const float *offsets)
{
    cal_entry_t e[TEMP_MAX_SENSORS];
    int ne = 0;
    for (int i = 0; i < s_n; i++) {
        if (isnan(offsets[i])) continue;
        e[ne++] = (cal_entry_t){ .ch = s_sens[i].ch, .addr = s_sens[i].addr, .offset = offsets[i] };
    }
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    err = nvs_set_blob(h, NVS_KEY, e, ne * sizeof(e[0]));
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    if (err == ESP_OK) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
        cal_apply();
        xSemaphoreGive(s_lock);
    }
    return err;
}

esp_err_t temp_cal_clear(void)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    err = nvs_erase_key(h, NVS_KEY);
    if (err == ESP_ERR_NVS_NOT_FOUND) err = ESP_OK;
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    xSemaphoreTake(s_lock, portMAX_DELAY);
    for (int i = 0; i < s_n; i++) s_sens[i].has_offset = false;
    s_gen++;
    xSemaphoreGive(s_lock);
    return err;
}

// ---- location names ------------------------------------------------------

static int names_load(name_entry_t *e, int max)
{
    nvs_handle_t h;
    if (nvs_open(NVS_NS, NVS_READONLY, &h) != ESP_OK) return 0;
    size_t len = max * sizeof(*e);
    esp_err_t err = nvs_get_blob(h, NVS_NAME_KEY, e, &len);
    nvs_close(h);
    int n = err == ESP_OK ? (int)(len / sizeof(*e)) : 0;
    for (int i = 0; i < n; i++) e[i].name[TEMP_NAME_LEN - 1] = 0;
    return n;
}

// Match by (channel, address). A sensor with no exact entry takes the name of a saved entry
// with its address only if that entry is the only one with the address and no present sensor
// matches it exactly (the sensor was moved to another channel). Caller holds s_lock.
static void names_apply(void)
{
    name_entry_t e[MAX_NAMES];
    int ne = names_load(e, MAX_NAMES);
    bool used[MAX_NAMES] = { 0 };
    for (int i = 0; i < s_n; i++) {
        temp_sensor_t *s = &s_sens[i];
        s->name[0] = 0;
        for (int j = 0; j < ne; j++) {
            if (e[j].ch == s->ch && e[j].addr == s->addr) {
                snprintf(s->name, sizeof(s->name), "%s", e[j].name);
                used[j] = true;
                break;
            }
        }
    }
    for (int i = 0; i < s_n; i++) {
        temp_sensor_t *s = &s_sens[i];
        if (s->name[0]) continue;
        int by_addr = -1, addr_hits = 0;
        for (int j = 0; j < ne; j++) {
            if (e[j].addr != s->addr) continue;
            addr_hits++;
            if (!used[j]) by_addr = j;
        }
        if (addr_hits == 1 && by_addr >= 0) {
            snprintf(s->name, sizeof(s->name), "%s", e[by_addr].name);
            used[by_addr] = true;
            ESP_LOGW(TAG, "name %s moved from ch%u to ch%u (0x%02X)", s->name, e[by_addr].ch, s->ch, s->addr);
        }
    }
    // A name reached through the address fallback can clash with an exact match: drop the later one.
    for (int i = 0; i < s_n; i++) {
        for (int k = 0; k < i; k++) {
            if (s_sens[i].name[0] && strcmp(s_sens[i].name, s_sens[k].name) == 0) {
                ESP_LOGW(TAG, "name %s on both ch%u 0x%02X and ch%u 0x%02X; dropped from the second",
                         s_sens[i].name, s_sens[k].ch, s_sens[k].addr, s_sens[i].ch, s_sens[i].addr);
                s_sens[i].name[0] = 0;
            }
        }
    }
    s_gen++;
}

static bool name_valid(const char *n)
{
    size_t len = strlen(n);
    if (len == 0 || len >= TEMP_NAME_LEN) return false;
    for (size_t i = 0; i < len; i++) {
        char c = n[i];
        if (!(islower((unsigned char)c) || isdigit((unsigned char)c) || c == '_')) return false;
    }
    return true;
}

esp_err_t temp_name_set(int i, const char *name)
{
    bool clear = !name || !name[0];
    if (!clear && !name_valid(name)) return ESP_ERR_INVALID_ARG;
    xSemaphoreTake(s_lock, portMAX_DELAY);
    esp_err_t err = ESP_OK;
    if (i < 0 || i >= s_n) { err = ESP_ERR_NOT_FOUND; goto out; }
    const temp_sensor_t *s = &s_sens[i];
    if (!clear) {
        for (int k = 0; k < s_n; k++) {
            if (k != i && strcmp(s_sens[k].name, name) == 0) { err = ESP_ERR_INVALID_STATE; goto out; }
        }
    }
    name_entry_t e[MAX_NAMES];
    int ne = names_load(e, MAX_NAMES), m = 0;
    for (int j = 0; j < ne; j++) {
        // drop this sensor's old entry and any absent sensor's entry with the same name
        if (e[j].ch == s->ch && e[j].addr == s->addr) continue;
        if (!clear && strcmp(e[j].name, name) == 0) continue;
        e[m++] = e[j];
    }
    if (!clear) {
        if (m == MAX_NAMES) { err = ESP_ERR_NO_MEM; goto out; }
        e[m] = (name_entry_t){ .ch = s->ch, .addr = s->addr };
        snprintf(e[m].name, sizeof(e[m].name), "%s", name);
        m++;
    }
    nvs_handle_t h;
    err = nvs_open(NVS_NS, NVS_READWRITE, &h);
    if (err != ESP_OK) goto out;
    err = m ? nvs_set_blob(h, NVS_NAME_KEY, e, m * sizeof(e[0])) : nvs_erase_key(h, NVS_NAME_KEY);
    if (err == ESP_ERR_NVS_NOT_FOUND) err = ESP_OK;
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    if (err == ESP_OK) names_apply();
out:
    xSemaphoreGive(s_lock);
    return err;
}

void temp_key(const temp_sensor_t *s, char *buf, size_t cap)
{
    if (s->name[0]) snprintf(buf, cap, "%s", s->name);
    else            snprintf(buf, cap, "c%u_%02x", s->ch, s->addr);
}

// ---- bus and sensors -----------------------------------------------------

int temp_scan(void)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    esp_log_level_set("i2c.master", ESP_LOG_NONE);   // every empty address NACKs
    s_n = 0;
    for (int ch = 0; ch < TEMP_MUX_CHANNELS; ch++) {
        if (mux_select(1u << ch) != ESP_OK) {
            ESP_LOGE(TAG, "PCA9548A at 0x%02X not answering", TEMP_MUX_ADDR);
            bus_recover();
            break;
        }
        for (uint8_t a = MCP_ADDR_FIRST; a <= LM75_ADDR_LAST; a++) {
            if (a == MCP_ADDR_LAST + 1) a = LM75_ADDR_FIRST;
            bool mcp = a <= MCP_ADDR_LAST;
            if (!acks(a)) continue;
            if (mcp ? !is_mcp9808(a) : !is_lm75(a)) {
                ESP_LOGW(TAG, "ch%d 0x%02X answers but is not an %s", ch, a, mcp ? "MCP9808" : "LM75");
                continue;
            }
            if (s_n == TEMP_MAX_SENSORS) {
                ESP_LOGW(TAG, "more than %d sensors; ignoring ch%d 0x%02X", TEMP_MAX_SENSORS, ch, a);
                continue;
            }
            if (mcp) {
                uint8_t res[2] = { MCP_REG_RES, MCP_RES_0625 };
                i2c_master_transmit(dev(a), res, 2, TIMEOUT_MS);
            }
            s_sens[s_n++] = (temp_sensor_t){ .ch = ch, .addr = a, .type = mcp ? TEMP_MCP9808 : TEMP_LM75 };
        }
    }
    mux_select(0);
    esp_log_level_set("i2c.master", ESP_LOG_WARN);
    cal_apply();
    names_apply();
    int n = s_n;
    xSemaphoreGive(s_lock);
    return n;
}

void temp_scan_print(void)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    esp_log_level_set("i2c.master", ESP_LOG_NONE);
    for (int ch = -1; ch < TEMP_MUX_CHANNELS; ch++) {
        uint8_t mask = ch < 0 ? 0 : (uint8_t)(1u << ch);
        if (mux_select(mask) != ESP_OK) {
            printf("PCA9548A at 0x%02X not answering (check SDA=GPIO%d SCL=GPIO%d, pull-ups, RESET=GPIO%d high)\n",
                   TEMP_MUX_ADDR, TEMP_I2C_SDA_GPIO, TEMP_I2C_SCL_GPIO, TEMP_MUX_RESET_GPIO);
            bus_recover();
            break;
        }
        if (ch < 0) printf("upstream:");
        else        printf("ch%d:     ", ch);
        int hits = 0;
        for (uint8_t a = 0x08; a < 0x78; a++) {
            if (a == TEMP_MUX_ADDR) continue;   // the mux itself, seen on every channel
            if (acks(a)) { printf(" 0x%02X", a); hits++; }
        }
        printf(hits ? "\n" : " -\n");
    }
    mux_select(0);
    esp_log_level_set("i2c.master", ESP_LOG_WARN);
    xSemaphoreGive(s_lock);
}

esp_err_t temp_raw_read(int ch, uint8_t addr, uint8_t reg, uint8_t *buf, size_t len)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    esp_err_t err = (addr < 0x08 || addr > 0x77) ? ESP_ERR_INVALID_ARG
                                                : mux_select(ch < 0 ? 0 : (uint8_t)(1u << ch));
    if (err == ESP_OK) err = reg_read(addr, reg, buf, len);
    mux_select(0);
    xSemaphoreGive(s_lock);
    return err;
}

int temp_count(void) { return s_n; }

const char *temp_type_name(temp_type_t t) { return t == TEMP_MCP9808 ? "MCP9808" : "LM75"; }

const temp_sensor_t *temp_sensor(int i) { return (i >= 0 && i < s_n) ? &s_sens[i] : NULL; }

// Caller holds s_lock.
static int read_all_locked(float *raw, float *cal)
{
    if (s_n == 0) return 0;   // also covers a bus that never came up (no mux handle)
    int ok = 0, cur_ch = -1;
    bool recovered = false;
    for (int i = 0; i < s_n; i++) {
        const temp_sensor_t *s = &s_sens[i];
        float c = NAN;
        uint16_t v;
        esp_err_t err = ESP_OK;
        if (s->ch != cur_ch) {
            err = mux_select(1u << s->ch);
            cur_ch = (err == ESP_OK) ? s->ch : -1;
        }
        if (err == ESP_OK) err = reg_read16(s->addr, s->type == TEMP_MCP9808 ? MCP_REG_TA : LM75_REG_TEMP, &v);
        if (err == ESP_OK) {
            c = s->type == TEMP_MCP9808 ? mcp_to_c(v) : lm75_to_c(v);
            ok++;
        } else if (!recovered) {
            bus_recover();          // once per sweep; the next sensor reselects its channel
            recovered = true;
            cur_ch = -1;
        }
        if (raw) raw[i] = c;
        if (cal) cal[i] = s->has_offset ? c + s->offset : c;
    }
    mux_select(0);
    return ok;
}

int temp_read_all(float *raw, float *cal)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    int ok = read_all_locked(raw, cal);
    xSemaphoreGive(s_lock);
    return ok;
}

uint32_t temp_snapshot(temp_sensor_t *sens, float *raw, int *n)
{
    xSemaphoreTake(s_lock, portMAX_DELAY);
    read_all_locked(raw, NULL);
    memcpy(sens, s_sens, s_n * sizeof(s_sens[0]));
    *n = s_n;
    uint32_t gen = s_gen;
    xSemaphoreGive(s_lock);
    return gen;
}

uint32_t temp_layout_gen(void) { return s_gen; }

esp_err_t temp_init(void)
{
    s_lock = xSemaphoreCreateMutex();

    const gpio_config_t rst = {
        .pin_bit_mask = 1ULL << TEMP_MUX_RESET_GPIO,
        .mode = GPIO_MODE_OUTPUT,
    };
    ESP_ERROR_CHECK(gpio_config(&rst));
    mux_reset();

    const i2c_master_bus_config_t bus_cfg = {
        .i2c_port = I2C_NUM_0,
        .sda_io_num = TEMP_I2C_SDA_GPIO,
        .scl_io_num = TEMP_I2C_SCL_GPIO,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,   // weak; the external 4.7k do the work
    };
    esp_err_t err = i2c_new_master_bus(&bus_cfg, &s_bus);
    if (err != ESP_OK) return err;

    s_mux = dev(TEMP_MUX_ADDR);

    int n = temp_scan();
    ESP_LOGI(TAG, "%d sensor(s) found", n);
    for (int i = 0; i < n; i++) {
        ESP_LOGI(TAG, "  [%d] ch%u 0x%02X %s%s", i, s_sens[i].ch, s_sens[i].addr, temp_type_name(s_sens[i].type),
                 s_sens[i].has_offset ? " (calibrated)" : "");
    }
    return n > 0 ? ESP_OK : ESP_ERR_NOT_FOUND;
}
