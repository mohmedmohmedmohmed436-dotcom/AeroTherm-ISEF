#pragma once
#include "Arduino.h"
extern double g_tc[64];                       // value returned for each chip-select pin (NAN = open)
class MAX6675 {
  int cs_;
 public:
  MAX6675(int8_t, int8_t cs, int8_t) : cs_(cs) {}
  double readCelsius() { return g_tc[cs_]; }
};
