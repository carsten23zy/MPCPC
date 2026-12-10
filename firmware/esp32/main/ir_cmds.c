// Serial console commands for learning and blasting IR codes.
#include "ir_cmds.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "esp_console.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "ir.h"
#include "ir_store.h"

#define LEARN_TIMEOUT_MS 15000
#define REPEAT_GAP_US    40000   // silence between repeated copies (NEC frame period ~108 ms)

static ir_frame_t s_frame;       // scratch for send/raw/nec
static ir_frame_t s_learned;
static SemaphoreHandle_t s_learn_sem;
static volatile bool s_learning;
static volatile bool s_rx_print = true;

void ir_cmds_on_frame(const ir_frame_t *f)
{
    if (s_learning) {
        memcpy(&s_learned, f, sizeof(*f));
        s_learning = false;
        xSemaphoreGive(s_learn_sem);
        return;
    }
    if (!s_rx_print) return;

    uint16_t addr; uint8_t cmd; bool rpt;
    if (ir_decode_nec(f, &addr, &cmd, &rpt)) {
        if (rpt) { printf("RX NEC repeat\n"); return; }
        printf("RX NEC addr=0x%02X cmd=0x%02X  (%u durations)\n", addr, cmd, (unsigned)f->n);
    } else {
        printf("RX raw (%u durations)\n", (unsigned)f->n);
    }
    ir_print_frame(f);
}

static int parse_repeats(int argc, char **argv, int idx)
{
    int r = (argc > idx) ? atoi(argv[idx]) : 1;
    return r < 1 ? 1 : (r > 20 ? 20 : r);
}

static int report(esp_err_t err)
{
    if (err == ESP_OK) { printf("OK\n"); return 0; }
    printf("ERR %s\n", esp_err_to_name(err));
    return 1;
}

static int cmd_learn(int argc, char **argv)
{
    if (argc < 2) { printf("usage: learn <name>\n"); return 1; }
    xSemaphoreTake(s_learn_sem, 0);   // clear any stale signal
    s_learning = true;
    printf("Point the remote at the receiver and press the button (%d s)...\n", LEARN_TIMEOUT_MS / 1000);
    if (xSemaphoreTake(s_learn_sem, pdMS_TO_TICKS(LEARN_TIMEOUT_MS)) != pdTRUE) {
        s_learning = false;
        printf("ERR timeout, nothing received\n");
        return 1;
    }
    uint16_t addr; uint8_t cmd; bool rpt;
    if (ir_decode_nec(&s_learned, &addr, &cmd, &rpt) && !rpt) {
        printf("Got NEC addr=0x%02X cmd=0x%02X\n", addr, cmd);
    }
    printf("Got %u durations: ", (unsigned)s_learned.n);
    ir_print_frame(&s_learned);
    return report(ir_store_save(argv[1], &s_learned));
}

static int cmd_send(int argc, char **argv)
{
    if (argc < 2) { printf("usage: send <name> [repeats]\n"); return 1; }
    esp_err_t err = ir_store_load(argv[1], &s_frame);
    if (err != ESP_OK) return report(err);
    return report(ir_send(&s_frame, parse_repeats(argc, argv, 2), REPEAT_GAP_US));
}

static int cmd_nec(int argc, char **argv)
{
    if (argc < 3) { printf("usage: nec <addr> <cmd> [repeats]   (e.g. nec 0x00 0x45)\n"); return 1; }
    ir_build_nec(&s_frame, (uint16_t)strtoul(argv[1], NULL, 0), (uint8_t)strtoul(argv[2], NULL, 0));
    return report(ir_send(&s_frame, parse_repeats(argc, argv, 3), REPEAT_GAP_US));
}

// raw <d0,d1,d2,...> [repeats]  -- same format the RX dump prints
static int parse_raw(const char *s, ir_frame_t *f)
{
    f->n = 0;
    while (*s && f->n < IR_MAX_DURATIONS) {
        char *end;
        unsigned long v = strtoul(s, &end, 10);
        if (end == s || v == 0 || v > 0xFFFF) return -1;
        f->d[f->n++] = (uint16_t)v;
        s = (*end == ',') ? end + 1 : end;
        if (*end && *end != ',') return -1;
    }
    return f->n ? 0 : -1;
}

static int cmd_raw(int argc, char **argv)
{
    if (argc < 2 || parse_raw(argv[1], &s_frame) != 0) {
        printf("usage: raw <mark,space,mark,...> [repeats]   (microseconds)\n");
        return 1;
    }
    return report(ir_send(&s_frame, parse_repeats(argc, argv, 2), REPEAT_GAP_US));
}

static int cmd_save(int argc, char **argv)
{
    if (argc < 3 || parse_raw(argv[2], &s_frame) != 0) {
        printf("usage: save <name> <mark,space,mark,...>\n");
        return 1;
    }
    return report(ir_store_save(argv[1], &s_frame));
}

static int cmd_list(int argc, char **argv) { ir_store_list(false); return 0; }
static int cmd_dump(int argc, char **argv) { ir_store_list(true);  return 0; }

static int cmd_del(int argc, char **argv)
{
    if (argc < 2) { printf("usage: del <name>\n"); return 1; }
    return report(ir_store_delete(argv[1]));
}

static int cmd_rx(int argc, char **argv)
{
    if (argc >= 2) s_rx_print = strcmp(argv[1], "off") != 0;
    printf("rx printing %s\n", s_rx_print ? "on" : "off");
    return 0;
}

// 1 s of 50 ms on / 50 ms off carrier: easy to see through a phone camera.
static int cmd_test(int argc, char **argv)
{
    s_frame.d[0] = 50000; s_frame.d[1] = 50000; s_frame.n = 2;
    return report(ir_send(&s_frame, 10, 0));
}

void ir_cmds_register(void)
{
    s_learn_sem = xSemaphoreCreateBinary();
    const esp_console_cmd_t cmds[] = {
        { .command = "learn", .help = "learn <name>: capture the next IR frame and store it", .func = cmd_learn },
        { .command = "send",  .help = "send <name> [repeats]: transmit a stored code",          .func = cmd_send },
        { .command = "nec",   .help = "nec <addr> <cmd> [repeats]: transmit an NEC code",       .func = cmd_nec },
        { .command = "raw",   .help = "raw <m,s,m,...> [repeats]: transmit raw durations (us)", .func = cmd_raw },
        { .command = "save",  .help = "save <name> <m,s,m,...>: store raw durations as a code", .func = cmd_save },
        { .command = "list",  .help = "list stored codes",                                     .func = cmd_list },
        { .command = "dump",  .help = "print every stored code as name: durations (backup)",   .func = cmd_dump },
        { .command = "del",   .help = "del <name>: delete a stored code",                      .func = cmd_del },
        { .command = "rx",    .help = "rx [on|off]: print frames the receiver sees",            .func = cmd_rx },
        { .command = "test",  .help = "blink the IR LEDs for 1 s (check with a phone camera)",  .func = cmd_test },
    };
    for (size_t i = 0; i < sizeof(cmds) / sizeof(cmds[0]); i++) {
        ESP_ERROR_CHECK(esp_console_cmd_register(&cmds[i]));
    }
}
