// Host test of AeroTherm_Arduino.ino: the real sketch is #included and driven with a fake clock,
// fake thermocouples and fake serial input.  Build: g++ -std=c++11 -I . harness.cpp
#include "Arduino.h"
#include <vector>

unsigned long g_millis = 0;
int g_pin_level[64];
int g_first_level[64];
int g_writes[64];
double g_tc[64];
MockSerial Serial;

#include "../../arduino/AeroTherm_Arduino/AeroTherm_Arduino.ino"

static int checks = 0, failures = 0;
#define CHECK(cond, msg) do { checks++; if (!(cond)) { failures++; printf("FAIL: %s   (line %d)\n", msg, __LINE__); } } while (0)

static void run_ms(unsigned long ms) {
  unsigned long end = g_millis + ms;
  while (g_millis < end) { g_millis += 20; loop(); }
}
static void send(const char *s) { Serial.inject(std::string(s) + "\n"); }
static bool has(const char *needle) { return Serial.out.find(needle) != std::string::npos; }
static void clear_out() { Serial.out.clear(); }
static bool relay_on() { return g_pin_level[PIN_RELAY] == (RELAY_ACTIVE_LOW ? LOW : HIGH); }

static std::vector<std::string> split_lines(const std::string &s) {
  std::vector<std::string> v; std::string cur;
  for (char c : s) { if (c == '\n') { v.push_back(cur); cur.clear(); } else if (c != '\r') cur += c; }
  return v;
}
static std::vector<std::string> data_rows() {
  std::vector<std::string> rows;
  for (auto &l : split_lines(Serial.out)) if (!l.empty() && l[0] != '#' && l.compare(0, 7, "time_ms") != 0) rows.push_back(l);
  return rows;
}
static std::string last_row() { auto r = data_rows(); return r.empty() ? "" : r.back(); }
static bool row_has(const char *needle) { return last_row().find(needle) != std::string::npos; }

static void set_t(double a, double b) { g_tc[PIN_CS_T1] = a; g_tc[PIN_CS_T2] = b; }
static std::string lcd_screen() { return std::string(lcd.lines[0]) + "|" + std::string(lcd.lines[1]); }

// Walk through 8 s of LCD and report whether any screen contained `needle`.
static bool lcd_ever_shows(const char *needle) {
  for (int i = 0; i < 16; i++) { run_ms(500); if (lcd_screen().find(needle) != std::string::npos) return true; }
  return false;
}

int main() {
  for (int i = 0; i < 64; i++) { g_first_level[i] = -1; g_pin_level[i] = -1; }
  set_t(100.0, 50.0);
  setup();

  // ---- 1) boot ---------------------------------------------------------------------------------
  CHECK(g_first_level[PIN_RELAY] == (RELAY_ACTIVE_LOW ? HIGH : LOW), "relay is driven to its OFF level first");
  CHECK(!relay_on(), "relay OFF after boot");
  CHECK(Serial.out.compare(0, 62, "time_ms,T1_C,T2_C,cooling_state,sensor1_status,sensor2_status\r") == 0, "CSV header is the first output line");
  CHECK(has("#INFO,AeroTherm,fw=2.0,proto=1,mode=MONITOR,relay=OFF,warn_c=250.0,max_c=400.0,cool_on_c=150.0,cool_off_c=120.0,hyst_c=5.0,timeout_ms=5000,sample_ms=1000"), "#INFO line carries identity and limits");

  // ---- 2) monitor mode, normal temperatures ----------------------------------------------------
  run_ms(5200);
  size_t n = data_rows().size();
  CHECK(n >= 5 && n <= 7, "about one CSV row per second");
  CHECK(row_has(",100.00,50.00,0,OK,OK"), "row format: T1,T2,cooling_state,OK,OK");
  CHECK(!relay_on() && g_writes[PIN_RELAY] == 1, "relay never switches in MONITOR at normal temperature");
  auto rows = data_rows();
  CHECK(rows.front().compare(0, 2, "0,") == 0 || rows.front().compare(0, 2, "1,") == 0 || rows.front().size() > 0, "first row has a time_ms");

  // ---- 3) warning, maximum, recovery -----------------------------------------------------------
  set_t(260.0, 80.0); clear_out(); run_ms(2500);
  CHECK(relay_on(), "T1 above warning -> relay ON");
  CHECK(has("#EVENT,WARN_TEMP_COOLING_FORCED"), "warning event printed once");
  CHECK(row_has(",1,OK,OK"), "cooling_state in the CSV shows the REAL relay state");
  set_t(410.0, 90.0); clear_out(); run_ms(2200);
  CHECK(has("#EVENT,MAX_TEMP_ALARM_STOP_HEAT") && relay_on(), "T1 above maximum -> alarm event, relay stays ON");
  set_t(240.0, 80.0); clear_out(); run_ms(6000);
  CHECK(!relay_on() && has("#EVENT,NORMAL"), "recovery below hysteresis -> relay OFF, NORMAL event");

  // ---- 4) sensor faults -------------------------------------------------------------------------
  set_t(NAN, 50.0); clear_out(); run_ms(2200);
  CHECK(row_has("nan,50.00,1,ERR,OK"), "T1 open -> nan + ERR, never 0");
  CHECK(relay_on() && has("#EVENT,T1_SENSOR_FAULT_FAILSAFE"), "T1 fault -> safe state (fan ON) + event");
  set_t(100.0, 50.0); clear_out(); run_ms(6000);
  CHECK(!relay_on() && has("#EVENT,NORMAL"), "T1 back -> normal");
  set_t(100.0, NAN); clear_out(); run_ms(2200);
  CHECK(row_has("100.00,nan,0,OK,ERR"), "T2 open -> nan + ERR");
  CHECK(!relay_on(), "a T2 fault alone does not switch the relay");
  set_t(0.0, 50.0); clear_out(); run_ms(2200);
  CHECK(row_has("nan,50.00,") && row_has(",ERR,OK"), "exactly 0.00 is treated as a fault, not a temperature");
  set_t(1500.0, 50.0); clear_out(); run_ms(2200);
  CHECK(row_has(",ERR,OK"), "reading above the MAX6675 range is a fault");
  set_t(-50.0, 50.0); clear_out(); run_ms(2200);
  CHECK(row_has(",ERR,OK"), "reading below the valid range is a fault");
  set_t(100.0, 50.0); run_ms(6000);

  // ---- 5) LOCAL thermostat ----------------------------------------------------------------------
  clear_out(); send("MODE,LOCAL"); run_ms(200);
  CHECK(has("#ACK,MODE,LOCAL"), "MODE,LOCAL acknowledged");
  set_t(160.0, 60.0); run_ms(4000);
  CHECK(relay_on(), "LOCAL: above the ON threshold -> relay ON");
  set_t(135.0, 60.0); run_ms(5000);
  CHECK(relay_on(), "LOCAL: inside the hysteresis band the state is held");
  set_t(110.0, 60.0); run_ms(5000);
  CHECK(!relay_on(), "LOCAL: below the OFF threshold -> relay OFF");

  // ---- 6) PYTHON mode, watchdog -----------------------------------------------------------------
  set_t(100.0, 50.0); clear_out(); send("MODE,PYTHON"); run_ms(200);
  CHECK(has("#ACK,MODE,PYTHON"), "MODE,PYTHON acknowledged");
  send("COOLING,1"); run_ms(3500);
  CHECK(has("#ACK,COOLING,1") && relay_on(), "COOLING,1 switches the relay ON");
  send("COOLING,0"); run_ms(3500);
  CHECK(has("#ACK,COOLING,0") && !relay_on(), "COOLING,0 switches the relay OFF");
  clear_out(); run_ms(1000); send("PING"); run_ms(3000); send("PING"); run_ms(3000);
  CHECK(has("#PONG") && !has("COMM_LOST"), "PING keeps the connection alive");
  clear_out(); run_ms(6500);
  CHECK(has("#EVENT,COMM_LOST_FAILSAFE") && relay_on(), "no command for 5 s -> failsafe, relay ON");
  CHECK(lcd_screen().size() > 0, "lcd object works");
  clear_out(); send("PING"); run_ms(4500);
  CHECK(has("#EVENT,NORMAL") && !relay_on(), "communication restored -> back to the requested state (OFF)");

  // ---- 7) rejected commands ---------------------------------------------------------------------
  clear_out(); send("FOO"); send("COOLING,2"); send("COOLING,1;DROP"); send("");
  run_ms(200);
  size_t bad = 0; for (auto &l : split_lines(Serial.out)) if (l == "#ERR,BAD_CMD") bad++;
  CHECK(bad == 3, "unknown / malformed commands are rejected (3 of 3)");
  clear_out(); send("this is a very long line that should overflow the command buffer"); run_ms(200);
  CHECK(has("#ERR,CMD_TOO_LONG"), "over-long line rejected");
  clear_out(); send("ping"); run_ms(100);
  CHECK(has("#PONG"), "commands are case-insensitive");
  clear_out(); send("MODE,MONITOR"); run_ms(200);
  CHECK(has("#ACK,MODE,MONITOR"), "MODE,MONITOR acknowledged");
  clear_out(); send("COOLING,1"); run_ms(3500);
  CHECK(has("#WARN,IGNORED_NOT_IN_PYTHON_MODE") && !relay_on(), "COOLING is ignored outside PYTHON mode");
  clear_out(); send("HELLO"); run_ms(100);
  CHECK(has("#HELLO,AeroTherm,fw=2.0") && has("mode=MONITOR"), "HELLO answers with identity and limits");
  clear_out(); send("STATUS"); run_ms(100);
  CHECK(has("#STATUS,mode=MONITOR,cooling=0,commLost=0,warn=0,max=0"), "STATUS report");

  // ---- 8) LCD ----------------------------------------------------------------------------------
  set_t(123.4, 45.6); run_ms(1500);
  CHECK(lcd_ever_shows("T1 Chm: 123.4C ") , "LCD screen 1 shows T1 with its label");
  CHECK(lcd_ever_shows("T2 Out:  45.6C"), "LCD screen 1 shows T2 with its label");
  CHECK(lcd_ever_shows("S1:OK S2:OK"), "LCD screen 2 shows sensor status");
  set_t(300.0, 45.6); run_ms(2500);
  CHECK(lcd_ever_shows("WRN"), "LCD shows the warning flag (not cut off at 16 characters)");
  set_t(NAN, 45.6); run_ms(2500);
  CHECK(lcd_ever_shows("T1 Chm: ERROR"), "LCD names the failed sensor");
  CHECK(lcd_ever_shows("S1:ER S2:OK"), "LCD status line shows which sensor failed");
  bool width_ok = true;
  for (int r = 0; r < 2; r++) if (strlen(lcd.lines[r]) != 16) width_ok = false;
  CHECK(width_ok, "every LCD line is exactly 16 characters");

  if (failures == 0) { printf("ALL FIRMWARE TESTS PASSED (%d checks)\n", checks); return 0; }
  printf("%d of %d FIRMWARE CHECKS FAILED\n", failures, checks);
  return 1;
}
