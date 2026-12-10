# Temporary bench firmware: holds the IR LED driver in fixed states so the
# circuit can be checked with a multimeter. Not part of the node firmware.
cmake_minimum_required(VERSION 3.16)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(ir_dmm_debug)
