import subprocess
import tempfile
import unittest
from pathlib import Path

from ai.export_model import compiler

HOST = Path(__file__).resolve().parent / "firmware_host"


@unittest.skipIf(compiler() is None, "no C++ compiler on this machine (needs g++ or clang++)")
class FirmwareOnAFakeArduino(unittest.TestCase):
    def test_the_sketch_compiles_and_behaves(self):
        """Compiles AeroTherm_Arduino.ino against a FAKE Arduino core and drives it with a fake clock,
        thermocouples and serial input.  It does not prove AVR compilation, timing or memory use."""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "fw.exe"
            build = subprocess.run([compiler(), "-std=c++11", "-I", str(HOST), "-o", str(exe), str(HOST / "harness.cpp")],
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
            self.assertIn("ALL FIRMWARE TESTS PASSED", run.stdout, run.stdout)


if __name__ == "__main__":
    unittest.main()
