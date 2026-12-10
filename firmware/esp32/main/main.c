// Cooling node firmware: IR learn + blast, the temperature array (published at 1 Hz), and the
// Levoit level controller (IR out, Tapo P110 power back over MQTT), all on the USB serial console.
#include "esp_console.h"
#include "esp_log.h"
#include "ir.h"
#include "ir_cmds.h"
#include "ir_store.h"
#include "levoit.h"
#include "net.h"
#include "temp.h"
#include "temp_cmds.h"
#include "temp_pub.h"

// Every received IR frame goes to the console (learn/print) and to the Levoit controller,
// which notices presses on the real remote.
static void on_ir_frame(const ir_frame_t *f)
{
    levoit_on_ir(f);
    ir_cmds_on_frame(f);
}

void app_main(void)
{
    ESP_ERROR_CHECK(ir_store_init());   // also initialises NVS for the temperature calibration
    ESP_ERROR_CHECK(ir_init(on_ir_frame));
    esp_err_t err = temp_init();
    if (err != ESP_OK) {
        ESP_LOGE("main", "temperature array: %s (IR still works; fix wiring, then run scan)", esp_err_to_name(err));
    }

    ESP_ERROR_CHECK(levoit_init());          // registers its MQTT subscriptions
    ESP_ERROR_CHECK(net_init(levoit_on_mqtt));
    temp_pub_start();                         // 1 Hz to cooling/sensors/array, even with 0 sensors

    esp_console_repl_t *repl = NULL;
    esp_console_repl_config_t repl_cfg = ESP_CONSOLE_REPL_CONFIG_DEFAULT();
    repl_cfg.prompt = "node> ";
    repl_cfg.max_cmdline_length = 4096;   // raw frames from AC-style remotes are long
    repl_cfg.task_stack_size = 8192;      // float printf in the temperature commands
    esp_console_dev_usb_serial_jtag_config_t dev_cfg = ESP_CONSOLE_DEV_USB_SERIAL_JTAG_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_console_new_repl_usb_serial_jtag(&dev_cfg, &repl_cfg, &repl));

    esp_console_register_help_command();
    ir_cmds_register();
    temp_cmds_register();
    temp_pub_cmds_register();
    net_cmds_register();
    levoit_cmds_register();
    ESP_ERROR_CHECK(esp_console_start_repl(repl));
}
