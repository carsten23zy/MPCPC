// IR transmit/receive on the ESP32-S3 RMT peripheral.
//
// Frames are held as alternating mark/space durations in microseconds,
// starting with a mark: d[0] = mark, d[1] = space, d[2] = mark, ...
// That one format covers learned raw captures and synthesised NEC frames.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#define IR_TX_GPIO         4      // -> 330R -> 2N2222 base; LEDs on the collector
#define IR_RX_GPIO         5      // <- VS1838B OUT (active low)
#define IR_CARRIER_HZ      38000
#define IR_MAX_DURATIONS   512    // longest frame we capture/send (AC remotes run ~300)

typedef struct {
    uint16_t d[IR_MAX_DURATIONS];
    size_t   n;
} ir_frame_t;

// Called from the receive task for every frame the VS1838B sees.
typedef void (*ir_rx_cb_t)(const ir_frame_t *frame);

esp_err_t ir_init(ir_rx_cb_t on_frame);

// Send a frame `repeats` times, with `gap_us` of silence between copies.
esp_err_t ir_send(const ir_frame_t *frame, int repeats, uint32_t gap_us);

// Build a standard NEC frame (9 ms leader, 32 bits LSB first).
// addr <= 0xFF sends addr,~addr; a 16-bit addr sends extended NEC.
void ir_build_nec(ir_frame_t *out, uint16_t addr, uint8_t cmd);

// Try to decode NEC from a frame. Returns true on success.
bool ir_decode_nec(const ir_frame_t *f, uint16_t *addr, uint8_t *cmd, bool *repeat);

// Print a frame as a comma-separated line that `raw` accepts back.
void ir_print_frame(const ir_frame_t *f);
