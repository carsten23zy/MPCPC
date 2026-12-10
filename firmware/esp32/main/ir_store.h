#pragma once

#include <stdbool.h>
#include "esp_err.h"
#include "ir.h"

esp_err_t ir_store_init(void);
esp_err_t ir_store_save(const char *name, const ir_frame_t *f);   // name: up to 15 chars
esp_err_t ir_store_load(const char *name, ir_frame_t *f);
esp_err_t ir_store_delete(const char *name);
void ir_store_list(bool with_data);   // with_data: print "name: d0,d1,..." lines for backup
