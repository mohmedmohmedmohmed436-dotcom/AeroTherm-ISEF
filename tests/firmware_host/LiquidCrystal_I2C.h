#pragma once
#include "Arduino.h"
struct LiquidCrystal_I2C {
  char lines[2][17];
  uint8_t row = 0, col = 0;
  LiquidCrystal_I2C(uint8_t, uint8_t, uint8_t) {
    memset(lines, ' ', sizeof lines);
    lines[0][16] = lines[1][16] = 0;
  }
  void init() {}
  void backlight() {}
  void setCursor(uint8_t c, uint8_t r) { col = c; row = r; }
  size_t print(const char *s) {
    size_t n = 0;
    while (*s && col + n < 16) { lines[row][col + n] = *s++; n++; }
    return n;
  }
};
