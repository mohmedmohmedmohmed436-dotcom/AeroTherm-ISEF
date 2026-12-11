Three kinds of data live in this project and are NEVER mixed:

  experimental_data.csv   REAL measurements from the Arduino (source = arduino).  Created by the first
                          "python aerotherm.py collect".  Nothing is ever written here by a simulation.
  simulated_data.csv      Output of the engine model aerotherm_engine.py with ASSUMED parameters
                          (source = simulation).  Regenerate with "python aerotherm.py simulate".
  virtual_test/           Made-up signals from the VIRTUAL Arduino, used only to test the software
                          (source = virtual).  Safe to delete at any time.

events_log.csv            Arduino messages (#EVENT, #WARN ...) and collection start/stop, with laptop time.
rejected_lines.log        Lines that were not valid data rows (kept for debugging, never saved as data).
