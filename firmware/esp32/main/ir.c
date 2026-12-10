#include "ir.h"

#include <stdio.h>
#include <string.h>
#include "driver/rmt_rx.h"
#include "driver/rmt_tx.h"
#include "esp_check.h"
#include "esp_log.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

static const char *TAG = "ir";

#define RMT_RES_HZ       1000000   // 1 tick = 1 us
#define RMT_MAX_TICKS    32767     // 15-bit duration field
#define RX_IDLE_US       12000     // a gap longer than this ends a frame
#define RX_GLITCH_NS     1250      // ignore pulses shorter than this
#define RX_MAX_SYMBOLS   IR_MAX_DURATIONS
#define TX_MAX_SYMBOLS   (IR_MAX_DURATIONS + 8)
#define SELF_ECHO_US     30000     // ignore what RX sees for this long after we transmit

static rmt_channel_handle_t s_tx, s_rx;
static rmt_encoder_handle_t s_copy;
static QueueHandle_t s_rx_q;
static SemaphoreHandle_t s_tx_lock;
static ir_rx_cb_t s_on_frame;
static volatile int64_t s_ignore_rx_until;

static rmt_symbol_word_t s_rx_buf[RX_MAX_SYMBOLS];
static rmt_symbol_word_t s_tx_buf[TX_MAX_SYMBOLS];

// ---------------------------------------------------------------- transmit

typedef struct {
    rmt_symbol_word_t *buf;
    size_t cap, n;
    bool half;   // true when buf[n] has its first half filled
} sym_writer_t;

static bool put_half(sym_writer_t *w, unsigned level, unsigned ticks)
{
    if (w->n >= w->cap) return false;
    rmt_symbol_word_t *s = &w->buf[w->n];
    if (!w->half) {
        s->level0 = level; s->duration0 = ticks;
        w->half = true;
    } else {
        s->level1 = level; s->duration1 = ticks;
        w->half = false;
        w->n++;
    }
    return true;
}

// Durations longer than the 15-bit field are split across several halves.
static bool put_level(sym_writer_t *w, unsigned level, uint32_t us)
{
    while (us > 0) {
        unsigned chunk = us > RMT_MAX_TICKS ? RMT_MAX_TICKS : us;
        if (!put_half(w, level, chunk)) return false;
        us -= chunk;
    }
    return true;
}

esp_err_t ir_send(const ir_frame_t *f, int repeats, uint32_t gap_us)
{
    if (f->n == 0) return ESP_ERR_INVALID_ARG;
    if (repeats < 1) repeats = 1;

    sym_writer_t w = { .buf = s_tx_buf, .cap = TX_MAX_SYMBOLS };
    for (size_t i = 0; i < f->n; i++) {
        if (!put_level(&w, (i % 2 == 0) ? 1 : 0, f->d[i])) return ESP_ERR_NO_MEM;
    }
    if (f->n % 2 == 1) {
        // Frame ended on a mark: close it with the inter-copy gap (or 1 us) as the space.
        if (!put_level(&w, 0, gap_us ? gap_us : 1)) return ESP_ERR_NO_MEM;
    }
    if (w.half && !put_half(&w, 0, 1)) return ESP_ERR_NO_MEM;   // pad to a whole symbol

    xSemaphoreTake(s_tx_lock, portMAX_DELAY);
    rmt_transmit_config_t cfg = { .loop_count = 0, .flags.eot_level = 0 };
    esp_err_t err = ESP_OK;
    for (int r = 0; r < repeats && err == ESP_OK; r++) {
        s_ignore_rx_until = INT64_MAX;
        err = rmt_transmit(s_tx, s_copy, s_tx_buf, w.n * sizeof(rmt_symbol_word_t), &cfg);
        if (err == ESP_OK) err = rmt_tx_wait_all_done(s_tx, 1000);
        // Gap between copies when the frame itself ended on a space
        if (err == ESP_OK && r + 1 < repeats && f->n % 2 == 0 && gap_us) {
            esp_rom_delay_us(gap_us);
        }
    }
    s_ignore_rx_until = esp_timer_get_time() + SELF_ECHO_US;
    xSemaphoreGive(s_tx_lock);
    return err;
}

// ---------------------------------------------------------------- NEC

#define NEC_LEAD_MARK   9000
#define NEC_LEAD_SPACE  4500
#define NEC_RPT_SPACE   2250
#define NEC_BIT_MARK    560
#define NEC_ZERO_SPACE  560
#define NEC_ONE_SPACE   1690

void ir_build_nec(ir_frame_t *out, uint16_t addr, uint8_t cmd)
{
    uint32_t data;
    if (addr <= 0xFF) {
        data = addr | ((uint32_t)(~addr & 0xFF) << 8);
    } else {
        data = addr;                       // extended NEC: 16-bit address, no inverse
    }
    data |= ((uint32_t)cmd << 16) | ((uint32_t)(uint8_t)~cmd << 24);

    size_t n = 0;
    out->d[n++] = NEC_LEAD_MARK;
    out->d[n++] = NEC_LEAD_SPACE;
    for (int i = 0; i < 32; i++) {
        out->d[n++] = NEC_BIT_MARK;
        out->d[n++] = (data >> i) & 1 ? NEC_ONE_SPACE : NEC_ZERO_SPACE;
    }
    out->d[n++] = NEC_BIT_MARK;            // stop bit
    out->n = n;
}

static bool near(uint32_t v, uint32_t target)
{
    uint32_t tol = target * 3 / 10 + 100; // +-30 % plus 100 us for the receiver's skew
    return v + tol >= target && v <= target + tol;
}

bool ir_decode_nec(const ir_frame_t *f, uint16_t *addr, uint8_t *cmd, bool *repeat)
{
    if (f->n >= 3 && near(f->d[0], NEC_LEAD_MARK) && near(f->d[1], NEC_RPT_SPACE) && f->n <= 4) {
        *repeat = true;
        return true;
    }
    if (f->n < 67 || !near(f->d[0], NEC_LEAD_MARK) || !near(f->d[1], NEC_LEAD_SPACE)) return false;

    uint32_t data = 0;
    for (int i = 0; i < 32; i++) {
        uint16_t m = f->d[2 + 2 * i], s = f->d[3 + 2 * i];
        if (!near(m, NEC_BIT_MARK)) return false;
        if (near(s, NEC_ONE_SPACE))       data |= 1u << i;
        else if (!near(s, NEC_ZERO_SPACE)) return false;
    }
    uint8_t a = data, na = data >> 8, c = data >> 16, nc = data >> 24;
    if ((uint8_t)~c != nc) return false;
    *addr = ((uint8_t)~a == na) ? a : (uint16_t)(data & 0xFFFF);
    *cmd = c;
    *repeat = false;
    return true;
}

void ir_print_frame(const ir_frame_t *f)
{
    for (size_t i = 0; i < f->n; i++) {
        printf(i ? ",%u" : "%u", f->d[i]);
    }
    printf("\n");
}

// ---------------------------------------------------------------- receive

static bool IRAM_ATTR on_rx_done(rmt_channel_handle_t ch, const rmt_rx_done_event_data_t *ev, void *ctx)
{
    BaseType_t woke = pdFALSE;
    size_t n = ev->num_symbols;
    xQueueSendFromISR(s_rx_q, &n, &woke);
    return woke == pdTRUE;
}

static void arm_rx(void)
{
    rmt_receive_config_t cfg = {
        .signal_range_min_ns = RX_GLITCH_NS,
        .signal_range_max_ns = RX_IDLE_US * 1000ULL,
    };
    ESP_ERROR_CHECK(rmt_receive(s_rx, s_rx_buf, sizeof(s_rx_buf), &cfg));
}

// RMT symbols -> mark/space list. VS1838B output is active low, so level 0 is a mark.
static void symbols_to_frame(const rmt_symbol_word_t *sym, size_t nsym, ir_frame_t *f)
{
    f->n = 0;
    int last_level = -1;
    for (size_t i = 0; i < nsym; i++) {
        unsigned lv[2] = { sym[i].level0, sym[i].level1 };
        unsigned du[2] = { sym[i].duration0, sym[i].duration1 };
        for (int h = 0; h < 2; h++) {
            if (du[h] == 0) return;                       // end marker (idle)
            int mark = lv[h] == 0;
            if (f->n == 0 && !mark) continue;             // frames start with a mark
            if (mark == last_level && f->n > 0) {         // merge same-level halves
                uint32_t sum = f->d[f->n - 1] + du[h];
                f->d[f->n - 1] = sum > 0xFFFF ? 0xFFFF : sum;
            } else {
                if (f->n >= IR_MAX_DURATIONS) return;
                f->d[f->n++] = du[h];
                last_level = mark;
            }
        }
    }
}

static void rx_task(void *arg)
{
    static ir_frame_t frame;
    size_t nsym;
    arm_rx();
    for (;;) {
        if (xQueueReceive(s_rx_q, &nsym, portMAX_DELAY) != pdTRUE) continue;
        bool echo = esp_timer_get_time() < s_ignore_rx_until;
        symbols_to_frame(s_rx_buf, nsym, &frame);
        arm_rx();
        // Drop our own echo and lone noise pulses
        if (!echo && frame.n >= 4 && s_on_frame) s_on_frame(&frame);
    }
}

// ---------------------------------------------------------------- init

esp_err_t ir_init(ir_rx_cb_t on_frame)
{
    s_on_frame = on_frame;
    s_tx_lock = xSemaphoreCreateMutex();
    s_rx_q = xQueueCreate(4, sizeof(size_t));

    rmt_tx_channel_config_t tx_cfg = {
        .gpio_num = IR_TX_GPIO,
        .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = RMT_RES_HZ,
        .mem_block_symbols = 48,
        .trans_queue_depth = 4,
    };
    ESP_RETURN_ON_ERROR(rmt_new_tx_channel(&tx_cfg, &s_tx), TAG, "tx channel");
    rmt_carrier_config_t carrier = { .frequency_hz = IR_CARRIER_HZ, .duty_cycle = 0.33 };
    ESP_RETURN_ON_ERROR(rmt_apply_carrier(s_tx, &carrier), TAG, "carrier");
    rmt_copy_encoder_config_t copy_cfg = {};
    ESP_RETURN_ON_ERROR(rmt_new_copy_encoder(&copy_cfg, &s_copy), TAG, "encoder");
    ESP_RETURN_ON_ERROR(rmt_enable(s_tx), TAG, "tx enable");

    rmt_rx_channel_config_t rx_cfg = {
        .gpio_num = IR_RX_GPIO,
        .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = RMT_RES_HZ,
        .mem_block_symbols = 96,       // ping-pong fills the larger user buffer
    };
    ESP_RETURN_ON_ERROR(rmt_new_rx_channel(&rx_cfg, &s_rx), TAG, "rx channel");
    rmt_rx_event_callbacks_t cbs = { .on_recv_done = on_rx_done };
    ESP_RETURN_ON_ERROR(rmt_rx_register_event_callbacks(s_rx, &cbs, NULL), TAG, "rx cb");
    ESP_RETURN_ON_ERROR(rmt_enable(s_rx), TAG, "rx enable");

    xTaskCreate(rx_task, "ir_rx", 4096, NULL, 10, NULL);
    ESP_LOGI(TAG, "TX on GPIO%d (%d Hz carrier), RX on GPIO%d", IR_TX_GPIO, IR_CARRIER_HZ, IR_RX_GPIO);
    return ESP_OK;
}
