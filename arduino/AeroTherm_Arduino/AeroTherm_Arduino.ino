/*
  ============================================================================
  AeroTherm - Arduino Uno firmware  v2.0
  ============================================================================
  LABORATORY DEMONSTRATION ONLY - this is NOT an aircraft-engine controller.

  What it measures (two MAX6675 modules + two K-type thermocouples)
    T1 = prototype COMBUSTION CHAMBER (hot zone)
    T2 = AFTER the cooling system (cooling outlet)

  Architecture
    Arduino Uno --USB serial 115200--> laptop (Python: logging, analysis, AI, dashboard)

  Libraries (Arduino IDE > Tools > Manage Libraries):
    1) "MAX6675 library"  by Adafruit
    2) "LiquidCrystal I2C" by Frank de Brabander

  Wiring
    MAX6675 #1 (T1)   SCK D13   SO D12   CS D10   VCC 5V   GND
    MAX6675 #2 (T2)   SCK D13   SO D12   CS D9    VCC 5V   GND
    LCD 16x2 I2C      SDA A4    SCL A5   VCC 5V   GND        (address 0x27, or 0x3F)
    Relay module IN1  D7        VCC 5V   GND
      The relay may only switch a LOW-VOLTAGE cooling fan or pump on its OWN supply (COM + NO).
      NEVER gas, a valve, the igniter, the burner or any mains load.  For a DC fan/pump put a
      diode across the load (flyback protection).

  Serial stream (so pandas / pyserial never get confused)
    - After every reset: ONE csv header line, then ONE data row per second:
        time_ms,T1_C,T2_C,cooling_state,sensor1_status,sensor2_status
        12000,512.25,201.50,0,OK,OK         a faulty sensor prints   nan  and  ERR   (never 0)
    - Every other message starts with '#':  #INFO #HELLO #EVENT #ACK #WARN #ERR #PONG #STATUS
      In pandas:  pd.read_csv(..., comment='#')

  Modes (the board always BOOTS in MONITOR with the relay OFF)
    MODE,MONITOR  measure and log only; relay stays OFF (except the safety layer below)
    MODE,LOCAL    simple thermostat on T1 - the baseline to compare the AI against
    MODE,PYTHON   relay follows COOLING,1 / COOLING,0 from the laptop.  The laptop must send any
                  valid command (PING is enough) at least every COMM_TIMEOUT_MS, otherwise the
                  board falls back to the safe state.

  Other commands:  HELLO  PING  STATUS      (anything else is rejected with #ERR,BAD_CMD)

  SAFETY LAYER - runs in EVERY mode; the laptop / AI can never override it
    - T1 invalid (thermocouple open, bad read)  -> safe state: fan ON
    - T1 >= TEMP_WARN_C                         -> fan forced ON
    - T1 >= TEMP_MAX_C                          -> fan forced ON + "#EVENT,MAX_TEMP_ALARM_STOP_HEAT"
    - This board CANNOT close the gas.  When the alarm appears, a human supervisor closes the valve.
  ============================================================================
*/

#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <max6675.h>

#define FW_VERSION    "2.0"
#define PROTO_VERSION 1

// ============================================================================
// 1) USER CONFIGURATION  (change only this block)
// ============================================================================

// ---- Serial ----
const unsigned long BAUD_RATE = 115200;          // must match config.BAUD_RATE in Python

// ---- Pins (Arduino Uno) ----
const int8_t  PIN_SCK   = 13;                    // shared by both MAX6675
const int8_t  PIN_SO    = 12;                    // shared by both MAX6675 (MISO)
const int8_t  PIN_CS_T1 = 10;                    // MAX6675 #1 chip select  (T1, combustion chamber)
const int8_t  PIN_CS_T2 = 9;                     // MAX6675 #2 chip select  (T2, after the cooling system)
const uint8_t PIN_RELAY = 7;                     // relay IN1 (low-voltage fan/pump ONLY)
// The I2C LCD uses A4 (SDA) and A5 (SCL) through the Wire library.

// ---- LCD ----
const uint8_t LCD_I2C_ADDR = 0x27;               // try 0x3F if the screen stays blank
const uint8_t LCD_COLS = 16;
const uint8_t LCD_ROWS = 2;
const unsigned long LCD_SCREEN_SWITCH_MS = 3000; // screen 1 <-> screen 2
const unsigned long LCD_REFRESH_MS       = 250;  // how often the text is checked for changes

// ---- Relay ----
// Most 2-channel relay boards are ACTIVE LOW (IN = LOW -> relay ON).
// If your relay is ON at power-up, set this to false.
const bool RELAY_ACTIVE_LOW = true;
const unsigned long MIN_SWITCH_INTERVAL_MS = 3000;   // anti-chatter (safety switching ignores it)

// ---- Timing ----
const unsigned long SAMPLE_INTERVAL_MS = 1000;   // one CSV row per second (MAX6675 needs >= 250 ms)
                                                 // If you change it, tell Python: config.SAMPLE_PERIOD_S

// ---- Temperature limits in degC  (PLACEHOLDERS - set them WITH YOUR SUPERVISOR) ----
// Keep them below what the weakest part can take: the thermocouple's rating, its cable insulation
// (often only about 400-480 degC), and the can material (aluminium melts at about 660 degC).
const float TEMP_COOL_ON_C  = 150.0;             // MODE LOCAL: fan ON  at/above this T1
const float TEMP_COOL_OFF_C = 120.0;             // MODE LOCAL: fan OFF at/below this T1
const float TEMP_WARN_C     = 250.0;             // warning: fan forced ON
const float TEMP_MAX_C      = 400.0;             // maximum experimental T1: alarm, fan forced ON
const float ALARM_HYST_C    = 5.0;               // hysteresis to clear warning / maximum
const float SENSOR_MIN_VALID_C = -20.0;
const float SENSOR_MAX_VALID_C = 1024.0;         // MAX6675 range limit
const bool  TREAT_EXACT_ZERO_AS_FAULT = true;    // 0.00 exactly = module unpowered / SO wire loose

// ---- Safe state / failsafe ----
// What the fan does when T1 is invalid or Python stops talking.  true = fan ON (thermally safer).
const bool SAFE_STATE_COOLING_ON = true;
const unsigned long COMM_TIMEOUT_MS = 5000;      // PYTHON mode: a valid command is needed this often

// ============================================================================
// 2) TYPES, OBJECTS, GLOBALS
// ============================================================================

enum ControlMode : uint8_t { MODE_MONITOR = 0, MODE_LOCAL = 1, MODE_PYTHON = 2 };
enum Reason : uint8_t { R_NONE = 0, R_SENSOR_FAULT, R_WARN, R_MAX, R_COMM_LOST };

struct Channel {
  float tempC;      // NAN when not ok
  bool  ok;
};

MAX6675 tc1(PIN_SCK, PIN_CS_T1, PIN_SO);
MAX6675 tc2(PIN_SCK, PIN_CS_T2, PIN_SO);
LiquidCrystal_I2C lcd(LCD_I2C_ADDR, LCD_COLS, LCD_ROWS);

Channel t1 = { NAN, false };
Channel t2 = { NAN, false };

ControlMode mode   = MODE_MONITOR;     // always boots in monitor-only
bool coolingOn     = false;            // ACTUAL relay state
bool pythonRequest = false;            // last COOLING,x requested by Python
bool commLost      = false;
bool warnLatched   = false;
bool maxLatched    = false;
Reason reason      = R_NONE;

unsigned long bootRefMs     = 0;       // time_ms = millis() - bootRefMs
unsigned long lastSampleMs  = 0;
unsigned long lastSwitchMs  = 0;
unsigned long lastCommandMs = 0;
unsigned long lastLcdMs     = 0;
unsigned long lastScreenMs  = 0;
uint8_t lcdScreen           = 0;

// Serial command buffer (no String objects -> no heap fragmentation on the Uno)
const uint8_t CMD_BUF_LEN = 24;
char    cmdBuf[CMD_BUF_LEN];
uint8_t cmdLen      = 0;
bool    cmdOverflow = false;

// LCD shadow buffer (a line is redrawn only when its text changes -> no flicker)
char lcdShadow[LCD_ROWS][LCD_COLS + 1];

// ============================================================================
// 3) RELAY
// ============================================================================

void relayWrite(bool on) {
  // ON + active-low -> LOW ; OFF + active-low -> HIGH
  digitalWrite(PIN_RELAY, (on ^ RELAY_ACTIVE_LOW) ? HIGH : LOW);
}

// Apply a cooling decision.  'urgent' (safety) bypasses the anti-chatter timer.
void applyCooling(bool wantOn, bool urgent, unsigned long now) {
  if (wantOn == coolingOn) return;
  if (!urgent && (now - lastSwitchMs) < MIN_SWITCH_INTERVAL_MS) return;
  coolingOn = wantOn;
  relayWrite(coolingOn);
  lastSwitchMs = now;
}

// ============================================================================
// 4) SENSORS
// ============================================================================

Channel readChannel(MAX6675 &tc) {
  Channel c;
  float v = (float)tc.readCelsius();             // the Adafruit library returns NAN if the thermocouple is open
  bool bad = isnan(v) || v < SENSOR_MIN_VALID_C || v > SENSOR_MAX_VALID_C;
  if (!bad && TREAT_EXACT_ZERO_AS_FAULT && v == 0.0f) bad = true;
  c.ok    = !bad;
  c.tempC = bad ? NAN : v;
  return c;
}

void sampleSensors() {
  t1 = readChannel(tc1);
  t2 = readChannel(tc2);
}

// ============================================================================
// 5) MESSAGES  (everything that is not a data row starts with '#')
// ============================================================================

void printModeName() {
  if (mode == MODE_MONITOR)    Serial.print(F("MONITOR"));
  else if (mode == MODE_LOCAL) Serial.print(F("LOCAL"));
  else                         Serial.print(F("PYTHON"));
}

// One line with the identity and the safety limits, so Python always knows them.
void printInfo(const __FlashStringHelper *tag) {
  Serial.print(tag);
  Serial.print(F(",AeroTherm,fw="));     Serial.print(F(FW_VERSION));
  Serial.print(F(",proto="));            Serial.print(PROTO_VERSION);
  Serial.print(F(",mode="));             printModeName();
  Serial.print(F(",relay="));            Serial.print(coolingOn ? F("ON") : F("OFF"));
  Serial.print(F(",warn_c="));           Serial.print(TEMP_WARN_C, 1);
  Serial.print(F(",max_c="));            Serial.print(TEMP_MAX_C, 1);
  Serial.print(F(",cool_on_c="));        Serial.print(TEMP_COOL_ON_C, 1);
  Serial.print(F(",cool_off_c="));       Serial.print(TEMP_COOL_OFF_C, 1);
  Serial.print(F(",hyst_c="));           Serial.print(ALARM_HYST_C, 1);
  Serial.print(F(",timeout_ms="));       Serial.print(COMM_TIMEOUT_MS);
  Serial.print(F(",sample_ms="));        Serial.println(SAMPLE_INTERVAL_MS);
}

void printReason(Reason r) {
  switch (r) {
    case R_NONE:         Serial.println(F("#EVENT,NORMAL"));                    break;
    case R_SENSOR_FAULT: Serial.println(F("#EVENT,T1_SENSOR_FAULT_FAILSAFE"));  break;
    case R_WARN:         Serial.println(F("#EVENT,WARN_TEMP_COOLING_FORCED"));  break;
    case R_MAX:          Serial.println(F("#EVENT,MAX_TEMP_ALARM_STOP_HEAT"));  break;
    case R_COMM_LOST:    Serial.println(F("#EVENT,COMM_LOST_FAILSAFE"));        break;
  }
}

// ============================================================================
// 6) CONTROL  (safety layer first, then the mode logic)
// ============================================================================

void runControl(unsigned long now) {
  // --- communication watchdog (only matters in PYTHON mode) ---
  commLost = (mode == MODE_PYTHON) && ((now - lastCommandMs) > COMM_TIMEOUT_MS);

  // --- hysteresis latches for warning / maximum (only with a valid T1) ---
  if (t1.ok) {
    if (t1.tempC >= TEMP_MAX_C)                       maxLatched = true;
    else if (t1.tempC <= TEMP_MAX_C - ALARM_HYST_C)   maxLatched = false;
    if (t1.tempC >= TEMP_WARN_C)                      warnLatched = true;
    else if (t1.tempC <= TEMP_WARN_C - ALARM_HYST_C)  warnLatched = false;
  }

  Reason r = R_NONE;
  bool want = coolingOn;

  // LAYER 1: independent hard safety - Python / the AI cannot override this
  if (!t1.ok)           { r = R_SENSOR_FAULT; want = SAFE_STATE_COOLING_ON; }
  else if (maxLatched)  { r = R_MAX;          want = true; }
  else if (warnLatched) { r = R_WARN;         want = true; }
  // LAYER 2: mode logic
  else if (mode == MODE_PYTHON) {
    if (commLost)       { r = R_COMM_LOST;    want = SAFE_STATE_COOLING_ON; }
    else                { want = pythonRequest; }
  }
  else if (mode == MODE_LOCAL) {
    if (t1.tempC >= TEMP_COOL_ON_C)       want = true;
    else if (t1.tempC <= TEMP_COOL_OFF_C) want = false;
  }
  else {
    want = false;                         // MONITOR: the relay stays off
  }

  if (r != reason) {                      // report only when it changes
    reason = r;
    printReason(r);
  }

  bool urgent = (r != R_NONE) && want;    // safety turning the fan ON is immediate
  applyCooling(want, urgent, now);
}

// ============================================================================
// 7) SERIAL: CSV OUT  +  COMMANDS IN
// ============================================================================

void printCsvHeader() {
  Serial.println(F("time_ms,T1_C,T2_C,cooling_state,sensor1_status,sensor2_status"));
}

void printTemp(const Channel &c) {
  if (c.ok) Serial.print(c.tempC, 2);
  else      Serial.print(F("nan"));
}

void sendCsvRow(unsigned long now) {
  Serial.print(now - bootRefMs);   Serial.print(',');
  printTemp(t1);                   Serial.print(',');
  printTemp(t2);                   Serial.print(',');
  Serial.print(coolingOn ? 1 : 0); Serial.print(',');
  Serial.print(t1.ok ? F("OK") : F("ERR")); Serial.print(',');
  Serial.println(t2.ok ? F("OK") : F("ERR"));
}

void heartbeat(unsigned long now) { lastCommandMs = now; }

void handleCommand(const char *cmd, unsigned long now) {
  if (strcmp(cmd, "COOLING,1") == 0 || strcmp(cmd, "COOLING,0") == 0) {
    bool req = (cmd[8] == '1');
    heartbeat(now);
    if (mode == MODE_PYTHON) {
      pythonRequest = req;
      Serial.print(F("#ACK,COOLING,")); Serial.println(req ? 1 : 0);
    } else {
      Serial.println(F("#WARN,IGNORED_NOT_IN_PYTHON_MODE"));
    }
  }
  else if (strcmp(cmd, "MODE,MONITOR") == 0) {
    mode = MODE_MONITOR;
    Serial.println(F("#ACK,MODE,MONITOR"));
  }
  else if (strcmp(cmd, "MODE,LOCAL") == 0) {
    mode = MODE_LOCAL;
    Serial.println(F("#ACK,MODE,LOCAL"));
  }
  else if (strcmp(cmd, "MODE,PYTHON") == 0) {
    mode = MODE_PYTHON;
    pythonRequest = coolingOn;            // no sudden change when entering PYTHON mode
    heartbeat(now);
    Serial.println(F("#ACK,MODE,PYTHON"));
  }
  else if (strcmp(cmd, "PING") == 0) {
    heartbeat(now);
    Serial.println(F("#PONG"));
  }
  else if (strcmp(cmd, "HELLO") == 0) {
    heartbeat(now);
    printInfo(F("#HELLO"));
  }
  else if (strcmp(cmd, "STATUS") == 0) {
    Serial.print(F("#STATUS,mode="));     printModeName();
    Serial.print(F(",cooling="));         Serial.print(coolingOn ? 1 : 0);
    Serial.print(F(",commLost="));        Serial.print(commLost ? 1 : 0);
    Serial.print(F(",warn="));            Serial.print(warnLatched ? 1 : 0);
    Serial.print(F(",max="));             Serial.println(maxLatched ? 1 : 0);
  }
  else {
    Serial.println(F("#ERR,BAD_CMD"));    // unknown or malformed -> rejected, nothing is switched
  }
}

// Non-blocking line reader.  Commands end with '\n'.  Case-insensitive.
void readSerialCommands(unsigned long now) {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      if (cmdOverflow)      Serial.println(F("#ERR,CMD_TOO_LONG"));
      else if (cmdLen > 0) { cmdBuf[cmdLen] = '\0'; handleCommand(cmdBuf, now); }
      cmdLen = 0;
      cmdOverflow = false;
      continue;
    }
    if (cmdOverflow) continue;
    if (cmdLen < CMD_BUF_LEN - 1) {
      if (c >= 'a' && c <= 'z') c -= 32;      // to upper case
      cmdBuf[cmdLen++] = c;
    } else {
      cmdOverflow = true;
    }
  }
}

// ============================================================================
// 8) LCD
// ============================================================================

void lcdLine(uint8_t row, const char *text) {
  char buf[LCD_COLS + 1];
  uint8_t i = 0;
  for (; i < LCD_COLS && text[i]; i++) buf[i] = text[i];
  for (; i < LCD_COLS; i++)            buf[i] = ' ';
  buf[LCD_COLS] = '\0';
  if (strcmp(buf, lcdShadow[row]) != 0) {     // redraw only when the text changed
    lcd.setCursor(0, row);
    lcd.print(buf);
    strcpy(lcdShadow[row], buf);
  }
}

void tempLine(char *out, size_t n, const char *label, const Channel &c, char mark) {
  if (c.ok) {
    char tb[12];
    dtostrf(c.tempC, 6, 1, tb);
    snprintf(out, n, "%s%sC%c", label, tb, mark);
  } else {
    snprintf(out, n, "%s ERROR", label);
  }
}

void updateLcd(unsigned long now) {
  if ((now - lastScreenMs) >= LCD_SCREEN_SWITCH_MS) {
    lastScreenMs = now;
    lcdScreen ^= 1;
  }
  if ((now - lastLcdMs) < LCD_REFRESH_MS) return;
  lastLcdMs = now;

  char l1[24], l2[24];
  if (lcdScreen == 0) {
    char mark = (maxLatched || warnLatched) ? '!' : ' ';
    tempLine(l1, sizeof(l1), "T1 Chm:", t1, mark);      // chamber
    tempLine(l2, sizeof(l2), "T2 Out:", t2, ' ');       // after the cooling system
  } else {
    const char *m = (mode == MODE_MONITOR) ? "MON" : (mode == MODE_LOCAL ? "LOC" : (commLost ? "FS " : "PY "));
    snprintf(l1, sizeof(l1), "Cool:%s M:%s", coolingOn ? "ON " : "OFF", m);
    const char *al = maxLatched ? "MAX" : (warnLatched ? "WRN" : "   ");
    snprintf(l2, sizeof(l2), "S1:%s S2:%s %s", t1.ok ? "OK" : "ER", t2.ok ? "OK" : "ER", al);
  }
  lcdLine(0, l1);
  lcdLine(1, l2);
}

// ============================================================================
// 9) SETUP / LOOP
// ============================================================================

void setup() {
  // The relay must be OFF from the very first moment.
  digitalWrite(PIN_RELAY, RELAY_ACTIVE_LOW ? HIGH : LOW);   // OFF level (set before the pin becomes an output)
  pinMode(PIN_RELAY, OUTPUT);
  coolingOn = false;

  Serial.begin(BAUD_RATE);

  lcdShadow[0][0] = '\0';
  lcdShadow[1][0] = '\0';
  lcd.init();
  lcd.backlight();
  lcdLine(0, "AeroTherm v2.0");
  lcdLine(1, "Starting...");

  delay(800);                                // MAX6675 power-up / first conversion (setup only)

  printCsvHeader();
  printInfo(F("#INFO"));

  unsigned long now = millis();
  bootRefMs     = now;
  lastSampleMs  = now - SAMPLE_INTERVAL_MS;  // first sample immediately
  lastCommandMs = now;
  lastScreenMs  = now;
  lastSwitchMs  = now - MIN_SWITCH_INTERVAL_MS;
}

void loop() {
  unsigned long now = millis();

  readSerialCommands(now);                   // always listening

  if ((now - lastSampleMs) >= SAMPLE_INTERVAL_MS) {
    lastSampleMs += SAMPLE_INTERVAL_MS;      // drift-free timing
    if ((now - lastSampleMs) > SAMPLE_INTERVAL_MS) lastSampleMs = now;   // resync after a long stall
    sampleSensors();
    runControl(now);
    sendCsvRow(now);
  } else {
    runControl(now);                         // react quickly to commands and to a lost connection
  }

  updateLcd(now);
}
