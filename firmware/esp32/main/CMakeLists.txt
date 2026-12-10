if(NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/ca.crt")
    message(FATAL_ERROR "firmware/esp32/main/ca.crt is missing: copy the hub CA with
"
                        "  scp opz3:pki/ca.crt firmware/esp32/main/ca.crt
"
                        "(it is public, but kept out of git like the FanControl one)")
endif()

idf_component_register(
    SRCS "main.c" "ir.c" "ir_store.c" "ir_cmds.c" "temp.c" "temp_cmds.c" "temp_pub.c"
         "net.c" "levoit.c" "levoit_cmds.c"
    INCLUDE_DIRS "."
    PRIV_REQUIRES esp_driver_rmt esp_driver_gpio esp_driver_i2c nvs_flash console esp_timer
                  esp_wifi esp_netif esp_event mqtt json
    EMBED_TXTFILES "ca.crt"
)
