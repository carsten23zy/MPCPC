// Learned IR codes, kept in NVS so they survive reflashing the app.
#include "ir_store.h"

#include <stdio.h>
#include <string.h>
#include "nvs.h"
#include "nvs_flash.h"

#define NS "ircodes"

esp_err_t ir_store_init(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    return err;
}

esp_err_t ir_store_save(const char *name, const ir_frame_t *f)
{
    if (strlen(name) > NVS_KEY_NAME_MAX_SIZE - 1) return ESP_ERR_INVALID_ARG;
    nvs_handle_t h;
    esp_err_t err = nvs_open(NS, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    err = nvs_set_blob(h, name, f->d, f->n * sizeof(f->d[0]));
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    return err;
}

esp_err_t ir_store_load(const char *name, ir_frame_t *f)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NS, NVS_READONLY, &h);
    if (err != ESP_OK) return err;
    size_t len = sizeof(f->d);
    err = nvs_get_blob(h, name, f->d, &len);
    f->n = (err == ESP_OK) ? len / sizeof(f->d[0]) : 0;
    nvs_close(h);
    return err;
}

esp_err_t ir_store_delete(const char *name)
{
    nvs_handle_t h;
    esp_err_t err = nvs_open(NS, NVS_READWRITE, &h);
    if (err != ESP_OK) return err;
    err = nvs_erase_key(h, name);
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    return err;
}

void ir_store_list(bool with_data)
{
    nvs_iterator_t it = NULL;
    esp_err_t err = nvs_entry_find(NVS_DEFAULT_PART_NAME, NS, NVS_TYPE_BLOB, &it);
    int count = 0;
    static ir_frame_t f;
    while (err == ESP_OK) {
        nvs_entry_info_t info;
        nvs_entry_info(it, &info);
        if (ir_store_load(info.key, &f) == ESP_OK) {
            if (with_data) {
                printf("%s: ", info.key);
                ir_print_frame(&f);
            } else {
                printf("  %-15s %3u durations\n", info.key, (unsigned)f.n);
            }
            count++;
        }
        err = nvs_entry_next(&it);
    }
    nvs_release_iterator(it);
    if (!with_data) printf("%d stored code(s)\n", count);
}
