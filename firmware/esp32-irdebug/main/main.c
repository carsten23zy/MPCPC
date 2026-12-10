// Temporary bench firmware for the TSAL6200 IR driver (see firmware/esp32/README.md, Wiring).
//
// Holds GPIO4 in a fixed state so every node of the driver can be checked with a DMM.
// Keys over the USB serial monitor pick the state; the expected readings are printed
// each time. Boots into the 38 kHz carrier, which the LEDs can take indefinitely.
//
//   5V ─ LED1 ─ LED2 ─ 15R ─ C   2N2222   B ─ 330R ─ GPIO4      E ─ GND

#include <stdio.h>
#include <string.h>
#include "driver/ledc.h"
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#define IR_TX_GPIO     4
#define CARRIER_HZ     38000
#define DUTY_BITS      LEDC_TIMER_10_BIT
#define DUTY_33        ((1u << 10) * 33 / 100)

#define ON_ONCE_MS     5000    // '1': DC on, then back off
#define PULSE_ON_MS    2000    // 'p': repeating DC on / off, hands free
#define PULSE_OFF_MS   6000

// 130 mA DC is above the TSAL6200's 100 mA continuous rating and puts 0.25 W in
// the 15 R (its full rating), so the DC-on states are kept short.

typedef enum { M_OFF, M_CARRIER, M_ON_ONCE, M_PULSE } mode_t_;

#define LS LEDC_LOW_SPEED_MODE
#define CH LEDC_CHANNEL_0

static mode_t_ s_mode;
static int64_t s_t0;          // when the current mode / phase started (us)
static bool s_pulse_on;

static void out_low(void)     { ledc_stop(LS, CH, 0); }
static void out_high(void)    { ledc_stop(LS, CH, 1); }
static void out_carrier(void) { ledc_set_duty(LS, CH, DUTY_33); ledc_update_duty(LS, CH); }

static void print_help(void)
{
    printf("\n=== TSAL6200 driver DMM check (GPIO%d) ===\n"
           "  0  OFF        GPIO4 low, LEDs off                 (indefinite)\n"
           "  c  CARRIER    38 kHz, 33 %% duty, like a real send (indefinite, boot default)\n"
           "  1  ON         GPIO4 high, DC, for %d s then OFF\n"
           "  p  PULSE      DC on %d s / off %d s, repeating     (hands free)\n"
           "  ?  this help\n"
           "Black probe on GND unless the line says 'across'.\n\n",
           IR_TX_GPIO, ON_ONCE_MS / 1000, PULSE_ON_MS / 1000, PULSE_OFF_MS / 1000);
}

static void print_expect_off(void)
{
    printf("[OFF] expected:\n"
           "  5V rail ................ 4.7 - 5.1 V   (USB VBUS; note it, the rest scales with it)\n"
           "  GPIO4 / base ........... 0.00 V\n"
           "  across 330R ............ 0.00 V\n"
           "  across 15R ............. ~0 V (< 10 mV)  no current\n"
           "  collector .............. floats; anything 1 - 5 V is fine (LED leakage vs 10M meter)\n"
           "  Diode test, power off: each TSAL6200 red->anode(long leg) ~1.0-1.2 V, reversed = OL\n");
}

static void print_expect_on(void)
{
    printf("[ON] expected (LEDs at ~120-130 mA):\n"
           "  5V rail ................ 4.6 - 5.1 V   (should not sag more than ~0.2 V vs OFF)\n"
           "  GPIO4 .................. 3.1 - 3.3 V\n"
           "  base ................... 0.75 - 0.90 V\n"
           "  across 330R ............ 2.3 - 2.5 V   (= base current 7-8 mA)\n"
           "  collector (Vce) ........ 0.05 - 0.30 V (saturated; > 0.5 V = not saturated)\n"
           "  across each TSAL6200 ... 1.35 - 1.55 V (both within ~0.1 V of each other)\n"
           "  across 15R ............. 1.7 - 2.1 V   (/15 = LED current, 115-140 mA)\n"
           "  Check: 2 x LED + 15R + Vce ~= 5V rail\n");
}

static void print_expect_carrier(void)
{
    printf("[CARRIER] a DC meter shows the average:\n"
           "  GPIO4 .................. ~1.1 V        (3.3 V x 33 %%)\n"
           "  across 330R ............ ~0.8 V\n"
           "  across 15R ............. ~0.6 - 0.7 V  (average LED current ~40-45 mA)\n"
           "  Hz / %% mode on GPIO4 ... 38.0 kHz, 33 %% duty\n"
           "  Hz mode on collector ... 38.0 kHz, duty ~67 %% (inverted)\n"
           "  Phone camera on LEDs ... steady purple glow\n");
}

static void set_mode(mode_t_ m)
{
    s_mode = m;
    s_t0 = esp_timer_get_time();
    switch (m) {
    case M_OFF:
        out_low();
        print_expect_off();
        break;
    case M_CARRIER:
        out_carrier();
        print_expect_carrier();
        break;
    case M_ON_ONCE:
        out_high();
        printf(">> DC ON for %d s\n", ON_ONCE_MS / 1000);
        print_expect_on();
        break;
    case M_PULSE:
        s_pulse_on = true;
        out_high();
        printf(">> PULSE: %d s on / %d s off\n", PULSE_ON_MS / 1000, PULSE_OFF_MS / 1000);
        print_expect_on();
        print_expect_off();
        printf("ON\n");
        break;
    }
    fflush(stdout);
}

static void tick(void)
{
    int64_t ms = (esp_timer_get_time() - s_t0) / 1000;
    if (s_mode == M_ON_ONCE && ms >= ON_ONCE_MS) {
        printf(">> DC ON timed out\n");
        set_mode(M_OFF);
    } else if (s_mode == M_PULSE && ms >= (s_pulse_on ? PULSE_ON_MS : PULSE_OFF_MS)) {
        s_pulse_on = !s_pulse_on;
        s_t0 = esp_timer_get_time();
        if (s_pulse_on) out_high(); else out_low();
        printf(s_pulse_on ? "ON\n" : "off\n");
        fflush(stdout);
    }
}

void app_main(void)
{
    // Drive GPIO4 first so the LEDs are never left in an unknown state.
    ledc_timer_config_t tcfg = {
        .speed_mode = LS,
        .timer_num = LEDC_TIMER_0,
        .duty_resolution = DUTY_BITS,
        .freq_hz = CARRIER_HZ,
        .clk_cfg = LEDC_AUTO_CLK,
    };
    ESP_ERROR_CHECK(ledc_timer_config(&tcfg));
    ledc_channel_config_t ccfg = {
        .gpio_num = IR_TX_GPIO,
        .speed_mode = LS,
        .channel = CH,
        .timer_sel = LEDC_TIMER_0,
        .duty = 0,
    };
    ESP_ERROR_CHECK(ledc_channel_config(&ccfg));
    out_low();

    // Blocking-capable serial I/O on the USB-Serial/JTAG port
    usb_serial_jtag_driver_config_t ucfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&ucfg));
    usb_serial_jtag_vfs_use_driver();
    setvbuf(stdin, NULL, _IONBF, 0);

    vTaskDelay(pdMS_TO_TICKS(500));    // let the monitor attach
    print_help();
    set_mode(M_CARRIER);

    for (;;) {
        uint8_t c;
        if (usb_serial_jtag_read_bytes(&c, 1, pdMS_TO_TICKS(50)) == 1) {
            switch (c) {
            case '0': set_mode(M_OFF); break;
            case 'c': case 'C': set_mode(M_CARRIER); break;
            case '1': set_mode(M_ON_ONCE); break;
            case 'p': case 'P': set_mode(M_PULSE); break;
            case '?': case 'h': case 'H': print_help(); break;
            default: break;
            }
        }
        tick();
    }
}
