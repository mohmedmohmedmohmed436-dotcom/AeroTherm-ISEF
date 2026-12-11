// Minimal FAKE of the Arduino core - only for compiling and testing the sketch on a PC.
// It is not the real Arduino library and says nothing about AVR timing or memory.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string>

#define HIGH 1
#define LOW 0
#define OUTPUT 1
#define INPUT 0

class __FlashStringHelper;
#define F(s) (reinterpret_cast<const __FlashStringHelper *>(s))

extern unsigned long g_millis;
extern int g_pin_level[64];
extern int g_first_level[64];
extern int g_writes[64];

inline unsigned long millis() { return g_millis; }
inline void delay(unsigned long ms) { g_millis += ms; }
inline void pinMode(uint8_t, uint8_t) {}
inline void digitalWrite(uint8_t pin, uint8_t v) {
  if (g_first_level[pin] == -1) g_first_level[pin] = v;
  g_pin_level[pin] = v;
  g_writes[pin]++;
}
inline char *dtostrf(double v, signed char w, unsigned char p, char *buf) {
  sprintf(buf, "%*.*f", (int)w, (int)p, v);
  return buf;
}

struct MockSerial {
  std::string out, in;
  size_t pos = 0;
  void begin(unsigned long) {}
  int available() { return (int)(in.size() - pos); }
  int read() { return pos < in.size() ? (unsigned char)in[pos++] : -1; }
  void inject(const std::string &s) { in += s; }
  size_t print(const char *s) { out += s; return strlen(s); }
  size_t print(const __FlashStringHelper *s) { return print(reinterpret_cast<const char *>(s)); }
  size_t print(char c) { out += c; return 1; }
  size_t print(int v) { char b[24]; snprintf(b, sizeof b, "%d", v); return print(b); }
  size_t print(unsigned long v) { char b[24]; snprintf(b, sizeof b, "%lu", v); return print(b); }
  size_t print(double v, int d = 2) { char b[48]; snprintf(b, sizeof b, "%.*f", d, v); return print(b); }
  size_t println() { return print("\r\n"); }
  template <typename T> size_t println(T v) { size_t n = print(v); return n + println(); }
  size_t println(double v, int d) { size_t n = print(v, d); return n + println(); }
};
extern MockSerial Serial;
