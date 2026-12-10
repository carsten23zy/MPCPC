#pragma once

#include "ir.h"

void ir_cmds_register(void);
void ir_cmds_on_frame(const ir_frame_t *f);   // pass to ir_init()
