# AeroTherm - Arduino + Python thermal monitoring, prediction and simulation

A laboratory prototype system for the AeroTherm ISEF project: an **Arduino Uno** reads two thermocouples
and talks over USB to a **Python** program that records data, analyses it, trains a small model that
forecasts the chamber temperature 30 s ahead, and (optionally, only with a supervisor) lets that model
switch a low-voltage cooling relay.  It also keeps your **engine simulation** (`aerotherm_engine.py`,
unchanged) strictly separate from the measurements.

> **ابدأ بسرعة (بالعربي)**
> 1. ارفع `arduino/AeroTherm_Arduino/AeroTherm_Arduino.ino` على الـ Uno (محتاج مكتبتين: *MAX6675 library* من Adafruit و *LiquidCrystal I2C* من Frank de Brabander).
> 2. على اللابتوب: `pip install -r requirements.txt`
> 3. اقفل Serial Monitor (مينفعش يفضل مفتوح), وبعدين:
>    `python aerotherm.py ports` ثم `python aerotherm.py collect --port COM3 --label no_cooling`
> 4. بعد كذا تجربة: `python aerotherm.py analyze` ثم `python aerotherm.py train`
> 5. لوحة المتابعة: `python aerotherm.py dashboard`
> 6. تجرّب كل حاجة من غير هاردوير: `python aerotherm.py selftest`
>
> **T1** = السنسور اللي جوه غرفة الاحتراق في البروتوتايب. **T2** = السنسور اللي **بعد نظام التبريد**.
> الأردوينو **ما بيقفلش الغاز** - المشرف هو اللي يقفل الصمام لما يظهر إنذار الحرارة القصوى.

---------------------------------------------------------------------------------------------------

## 1. Three kinds of data - never mixed

| kind | where | what it is |
|---|---|---|
| **experimental** | `data/experimental_data.csv` | real Arduino measurements (`source = arduino`) |
| **simulated** | `data/simulated_data.csv` | output of `aerotherm_engine.py` with **assumed** parameters (`source = simulation`) |
| **virtual** | `data/virtual_test/` | made-up signals from the *virtual Arduino*, only to test the software (`source = virtual`) |

The loader only returns rows whose `source` is allowed, the logger refuses to write virtual rows into the
real file, a model trained on virtual data is marked *virtual* and cannot be exported or drive the real prototype.

## 2. What is in the folder

```
aerotherm.py            command line:  ports | collect | live | analyze | train | evaluate | export | simulate | compare | dashboard | selftest | test
config.py               every setting (limits, model gate, paths)
runtime.py              wires link + collector + predictor + controller (used by the CLI and the dashboard)
selftest.py             tests the whole system on the virtual Arduino (no hardware)
arduino/AeroTherm_Arduino/AeroTherm_Arduino.ino      firmware v2.0
hardware/               protocol.py  serial_communication.py  virtual_arduino.py  collect_data.py
simulation/             aerotherm_engine.py + test_aerotherm_engine.py (YOUR files, unchanged)  generate_simulated_data.py
analysis/               data_io.py  plotting.py  analyze_data.py  comparison.py
ai/                     features.py  metrics.py  model_io.py  train_model.py  evaluate_model.py  live_prediction.py  controller.py  export_model.py
dashboard/dashboard.py  Streamlit dashboard
data/   results/        outputs (created on demand)
tests/                  unit tests + a fake-Arduino rig for the sketch
```

## 3. Hardware and wiring

| part | pins on the Uno |
|---|---|
| MAX6675 #1 - **T1** (combustion chamber) | SCK D13, SO D12, **CS D10**, VCC 5V, GND |
| MAX6675 #2 - **T2** (after the cooling system) | SCK D13, SO D12, **CS D9**, VCC 5V, GND |
| LCD 16x2 with I2C backpack | SDA A4, SCL A5, VCC 5V, GND (address `0x27`, else `0x3F`) |
| Relay module IN1 | D7, VCC 5V, GND |

* **Relay:** low-voltage fan or small pump on its **own** supply, wired to COM + NO. **Never** gas, a valve, the igniter, the burner or any mains load. Put a diode across a DC motor load. Most relay boards are active-LOW; if yours clicks on at power-up set `RELAY_ACTIVE_LOW = false`.
* **Thermocouple placement.** Tell the supervisor and the judges exactly where each tip sits.
  * T1: do not push the tip into the flame core. Check the rating of the **tip and of the cable insulation** (many cheap probes: cable about 400-480 degC) and that the can material survives (aluminium melts at roughly 600-660 degC). The sketch limits below are placeholders - set them with your supervisor.
  * T2: put the tip on / in the coolant path right after the cooling system, in good thermal contact, shielded from the open air.
  * Keep thermocouple wires away from the igniter lead. If the two readings disturb each other when both tips touch the same metal part, isolate the tips or use insulated-junction probes.
  * Resolution is 0.25 degC; the real uncertainty is larger. Check both sensors once in ice water and in boiling water and write the offsets down.

## 4. Install

```
pip install -r requirements.txt          # Python 3.9+
```
Arduino IDE: open `AeroTherm_Arduino.ino` (the folder name must equal the file name), install the two libraries
(Tools > Manage Libraries), board *Arduino Uno*, upload. Serial Monitor at 115200 should show the CSV header, a `#INFO` line,
then one row per second. **Close the Serial Monitor** before using Python - only one program can hold the port.

## 5. Daily use

```
python aerotherm.py ports                                         # which port is the Arduino?
python aerotherm.py collect --port COM3 --label no_cooling        # record (Enter starts, Ctrl+C stops)
python aerotherm.py collect --port COM3 --label coil_only --duration 600
python aerotherm.py live    --port COM3                           # live T1 forecast, monitoring only
python aerotherm.py analyze                                       # graphs + statistics + fault report -> results/graphs
python aerotherm.py train                                         # forecast model (says NOT READY if data is too thin)
python aerotherm.py evaluate                                      # test the saved model on unseen runs
python aerotherm.py dashboard                                     # web dashboard
python aerotherm.py simulate                                      # engine simulation table (+ data/simulated_data.csv)
python aerotherm.py compare                                       # simulation vs experiment (kept apart)
python aerotherm.py selftest                                      # whole system on the virtual Arduino, ~30 s
python aerotherm.py test                                          # all unit tests + your golden tests
```
Add `--virtual` to `collect/live/analyze/train/evaluate/export/compare` to work on the virtual Arduino's separate test data.

**Good experiments:** use labels `no_cooling`, `coil_only`, `coil_plus_thermal_layer` (and later `local_thermostat`, `ai_control`),
repeat every condition **at least 3 times** with the same gas setting, the same duration and the same starting T1 (let it cool down in between),
and keep a notebook (date, ambient temperature, probe positions, anything unusual).

## 6. The firmware (v2.0) in short

* Boots in **MONITOR** with the relay **OFF**. Modes: `MONITOR` (log only) - `LOCAL` (simple thermostat, the baseline) - `PYTHON` (relay follows the laptop).
* **Safety layer in every mode, can never be overridden:** T1 invalid -> fan ON; T1 >= `TEMP_WARN_C` -> fan ON; T1 >= `TEMP_MAX_C` -> fan ON + `#EVENT,MAX_TEMP_ALARM_STOP_HEAT` (a human closes the gas). In PYTHON mode, no valid command for 5 s -> fan ON.
* A faulty thermocouple prints `nan` and `ERR` - never 0. An exact `0.00` reading is treated as a fault (unpowered module / loose wire).
* The limits in the sketch (`150/120/250/400 degC`) are **placeholders**. Set them with your supervisor; Python reads them back from the `#INFO` line, so both sides always agree.

Serial protocol (115200 baud):

| Arduino -> Python | meaning |
|---|---|
| `time_ms,T1_C,T2_C,cooling_state,sensor1_status,sensor2_status` | header, once after every reset |
| `12000,512.25,201.50,0,OK,OK` | one row per second (`cooling_state` = the **real** relay state) |
| `#INFO / #HELLO` | identity + limits.  `#EVENT / #ACK / #WARN / #ERR / #PONG / #STATUS` - everything else starts with `#` |

| Python -> Arduino (nothing else is ever sent) | |
|---|---|
| `HELLO` `PING` `STATUS` | identity / heartbeat / report |
| `MODE,MONITOR` `MODE,LOCAL` `MODE,PYTHON` | choose the mode |
| `COOLING,1` `COOLING,0` | relay request (PYTHON mode only) |

What changed from your first sketch: three modes (MONITOR is the default), `HELLO` + a limits line, the LCD warning flag is no longer cut off at 16 characters,
exact-zero readings count as faults, chamber-appropriate placeholder limits, `T1 Chm` / `T2 Out` labels.

## 7. The AI part

**Task:** predict T1 (chamber) 30 s ahead. **Model:** linear regression (small enough for an Uno). **Inputs, in this order:**

| # | feature | unit |
|---|---|---|
| 0 | `T1_C` current chamber temperature | degC |
| 1 | `T2_C` current temperature after the cooling | degC |
| 2 | `dT1_dt_C_per_s` (T1 now - T1 5 s ago) / 5 | degC/s |
| 3 | `dT2_dt_C_per_s` same for T2 | degC/s |
| 4 | `cooling_state` relay on/off | 0 / 1 |

* Windows are built only from **consecutive rows with both sensors valid**; a fault or a lost row ends the run. Nothing is interpolated.
* **Chronological** split: oldest 60 % train, next 20 % validation, newest 20 % test; windows that overlap a neighbouring set are removed (no leakage). The split points are saved, so runs recorded later count as fresh unseen data in `evaluate`.
* **READY only if:** at least 3 sessions, 300/60/60 train/val/test windows, T1 really varies, and the model beats the trivial guess "T1 stays the same" by at least 10 % on the test set. Otherwise it says **NOT READY**, saves no model, and tells you what is missing (`train --force` makes an *EXPLORATORY* model, clearly marked).
* Metrics: MAE, RMSE, R2, next to two baselines and a small decision tree (a tree can follow curves a line cannot, but it needs far more memory than 5 numbers).
* **Live prediction** logs every forecast and compares it with the real T1 when its time arrives (`results/predictions_log.csv`). A forecast is not a result until then.
* **AI control** is **off by default**. `live --enable-control` (or the dashboard) needs a typed supervisor confirmation and a READY model; the AI only switches the relay, the Arduino's safety layer still wins, and if forecasts stop the Arduino's own thermostat takes over.
* **Export to the Arduino:** `python aerotherm.py export` writes `AeroTherm_Model.h` (coefficients + ring buffer, same feature maths), a check sketch and the expected numbers. It compares scikit-learn, float32 arithmetic and the generated C++ compiled on your PC. To check on the real board: upload `AeroTherm_ModelCheck.ino`, paste its Serial output into a file and run `python aerotherm.py export --compare that_file.txt`.

## 8. Simulation (your model, unchanged) - limits worth knowing

`aerotherm_engine.py` is a lumped wall model with **assumed** parameters. It is a good teaching model, but: one node (no temperature differences in the wall);
constant heat flux (in reality it falls as the wall heats, so the no-cooling curve is pessimistic); constant heat-exchange effectiveness (normally it changes with flow);
constant properties; the ceramic layer, 3D channels and PCM are not modelled; "Hybrid" uses the same air properties as "Standard". The prototype's T1/T2 (degC, two points, a relay that only switches on/off)
are **not** the model's wall temperature (K) or hydrogen mass flow (g/s), so absolute values are never compared. `compare` shows the model and the measurement side by side and allows only a normalised heating-curve *shape* comparison for a run without cooling.

## 9. Dashboard

`python aerotherm.py dashboard` -> tabs: **Live monitoring** (T1, T2, relay, sensor status, link, limits, events) - **AI prediction** (forecast, rolling error, model evaluation, train button) -
**Experimental data** (start/stop, recent rows, sessions, CSV download, analysis) - **Simulation** (scenario, load, cooling, assumptions, curves, risk) - **Simulation vs experiment**.

## 10. Testing - and what is NOT proven

`python aerotherm.py test` runs 120+ unit tests plus your seven golden-number tests (`simulation/test_aerotherm_engine.py`, unchanged, they pass).
`python aerotherm.py selftest` runs the whole chain on the virtual Arduino.

Not covered, be honest about it: the sketch was compiled and run against a **fake Arduino core on a PC** (g++), **not** with the AVR toolchain / Arduino IDE and not on a board;
`pyserial` was tested with a fake module, the dashboard with a fake Streamlit; nothing was tested with real thermocouples, gas or flame. Run the Arduino IDE compile and the first real session under supervision.

## 11. Troubleshooting

| symptom | cause / fix |
|---|---|
| `Cannot open COM3 ... busy` | Serial Monitor / Plotter / another program holds the port - close it |
| `No AeroTherm data received` | sketch not uploaded, wrong port, baud not 115200 |
| LCD blank | try `0x3F`, turn the contrast screw, check SDA/SCL |
| all `nan` / `ERR` | MAX6675 wiring (SO, SCK, CS), VCC, probe not connected (red = negative, yellow = positive) |
| relay ON at power-up | set `RELAY_ACTIVE_LOW = false` |
| the Uno restarts when Python connects | normal - Python waits for the header |
| `NOT READY` | read the reasons: usually fewer than 3 runs or too little data - record more |
| `TIMING_MISMATCH` | rows are not one per sample period; if you changed `SAMPLE_INTERVAL_MS` change `config.SAMPLE_PERIOD_S` and retrain |

## 12. What you may and may not claim

You may say the prototype shows how the cooling coil changes T1/T2 **in your measured runs**, how large the run-to-run scatter is, and how well the forecast did **on unseen runs**.
Do **not** claim the prototype validates an aircraft engine, that the model's absolute temperatures match it, or that the AI saves fuel - that needs measured evidence.
Cite AB Tech Gexpo as the inspiration for the prototype design.
