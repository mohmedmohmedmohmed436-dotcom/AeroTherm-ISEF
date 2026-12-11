import logging
import math
import sys
import time
import types
import unittest
from unittest import mock

import config
from hardware.serial_communication import (ArduinoLink, HandshakeError, LinkState, PySerialMissing,
                                           SerialTransport, list_serial_ports)
from hardware.virtual_arduino import VirtualArduino
from tests.helpers import fake_modules, wait_for


class LinkCase(unittest.TestCase):
    def make_link(self, speed=50.0, virtual_kwargs=None, **kw):
        vkw = virtual_kwargs or {}
        link = ArduinoLink("VIRTUAL", transport_factory=lambda: VirtualArduino(speed=speed, **vkw), **kw)
        link.readings, link.messages, link.states, link.rejects = [], [], [], []
        link.on_reading = link.readings.append
        link.on_message = link.messages.append
        link.on_state = lambda s, d: link.states.append(s)
        link.on_rejected = lambda line, reason: link.rejects.append((line, reason))
        self.addCleanup(link.stop)
        return link

    @staticmethod
    def has_event(link, text):
        return any(m.tag == "EVENT" and text in m.fields for m in list(link.messages))


class VirtualLinkTests(LinkCase):
    def test_handshake_reads_identity_and_limits(self):
        link = self.make_link()
        link.connect()
        self.assertEqual(link.state, LinkState.CONNECTED)
        self.assertEqual(link.info["device"], "AeroTherm-VIRTUAL")
        self.assertEqual(link.limits()["warn_c"], 250.0)
        self.assertEqual(link.limits()["timeout_ms"], 5000.0)

    def test_rows_arrive_complete_and_in_order(self):
        link = self.make_link()
        link.connect()
        link.start()
        self.assertTrue(wait_for(lambda: len(link.readings) >= 15))
        times = [r.time_ms for r in link.readings]
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(b - a == 1000 for a, b in zip(times, times[1:])))
        self.assertTrue(all(r.pc_epoch_s > 0 for r in link.readings))
        self.assertEqual(link.rows_rejected, 0)

    def test_command_roundtrip_and_relay_follows_in_python_mode(self):
        link = self.make_link()
        link.connect()
        link.start()
        link.set_heartbeat(0.2)
        self.assertTrue(link.send("MODE,PYTHON"))
        self.assertTrue(wait_for(lambda: any(m.tag == "ACK" and m.fields == ("MODE", "PYTHON") for m in link.messages)))
        link.send("COOLING,1")
        self.assertTrue(wait_for(lambda: link.readings and link.readings[-1].cooling_state == 1))
        link.send("COOLING,0")
        self.assertTrue(wait_for(lambda: link.readings and link.readings[-1].cooling_state == 0))

    def test_cooling_commands_are_ignored_outside_python_mode(self):
        link = self.make_link()
        link.connect()
        link.start()
        link.send("COOLING,1")
        self.assertTrue(wait_for(lambda: any(m.tag == "WARN" for m in link.messages)))
        time.sleep(0.2)
        self.assertEqual(link.readings[-1].cooling_state, 0)

    def test_unknown_commands_are_never_sent(self):
        link = self.make_link()
        link.connect()
        link.start()
        for bad in ("GAS,OPEN", "COOLING,2", "FAN,ON"):
            with self.assertRaises(ValueError):
                link.send(bad)
        time.sleep(0.3)
        self.assertFalse(any(m.tag == "ERR" for m in link.messages))

    def test_failsafe_when_the_laptop_goes_quiet(self):
        link = self.make_link(speed=20.0, virtual_kwargs={"comm_timeout_s": 0.4})
        link.connect()
        link.start()
        link.send("MODE,PYTHON")
        link.send("COOLING,0")
        self.assertTrue(wait_for(lambda: self.has_event(link, "COMM_LOST_FAILSAFE")))
        self.assertTrue(wait_for(lambda: link.readings[-1].cooling_state == 1))

    def test_heartbeat_keeps_python_mode_alive(self):
        link = self.make_link(speed=20.0, virtual_kwargs={"comm_timeout_s": 0.4})
        link.connect()
        link.start()
        link.send("MODE,PYTHON")
        link.send("COOLING,0")
        link.set_heartbeat(0.1)
        time.sleep(1.6)
        self.assertFalse(self.has_event(link, "COMM_LOST_FAILSAFE"))
        self.assertEqual(link.readings[-1].cooling_state, 0)

    def test_sensor_fault_flows_through_and_triggers_the_safe_state(self):
        link = self.make_link()
        link.connect()
        link.start()
        self.assertTrue(wait_for(lambda: len(link.readings) >= 3))
        link._transport.set_fault(1, True)
        self.assertTrue(wait_for(lambda: not link.readings[-1].s1_ok))
        bad = link.readings[-1]
        self.assertTrue(math.isnan(bad.t1_c) and bad.s2_ok and not math.isnan(bad.t2_c))
        self.assertTrue(wait_for(lambda: link.readings[-1].cooling_state == 1))
        self.assertTrue(self.has_event(link, "T1_SENSOR_FAULT_FAILSAFE"))
        self.assertGreater(link.rows_fault, 0)
        link._transport.set_fault(1, False)
        self.assertTrue(wait_for(lambda: link.readings[-1].s1_ok))

    def test_over_temperature_forces_cooling_even_when_python_says_off(self):
        link = self.make_link(speed=100.0, virtual_kwargs={"burner": "on"})
        link.connect()
        link.start()
        link.set_heartbeat(0.2)
        link.send("MODE,PYTHON")
        link.send("COOLING,0")
        self.assertTrue(wait_for(lambda: self.has_event(link, "WARN_TEMP_COOLING_FORCED"), timeout=10))
        self.assertTrue(wait_for(lambda: link.readings[-1].cooling_state == 1))


class FailureModes(LinkCase):
    def test_reconnect_after_the_cable_is_pulled(self):
        class Flaky:
            def __init__(self, inner, fail_after):
                self.inner, self.n, self.fail_after, self.is_open = inner, 0, fail_after, True

            def read(self):
                self.n += 1
                if self.n > self.fail_after:
                    raise OSError("device disconnected")
                return self.inner.read()

            def write(self, data):
                return self.inner.write(data)

            def close(self):
                self.is_open = False
                self.inner.close()

        calls = []

        def factory():
            calls.append(1)
            inner = VirtualArduino(speed=50.0)
            return Flaky(inner, 30) if len(calls) == 1 else inner

        with mock.patch.object(config, "RECONNECT_DELAYS_S", (0.05,)):
            link = ArduinoLink("VIRTUAL", transport_factory=factory)
            states = []
            link.on_state = lambda s, d: states.append(s)
            self.addCleanup(link.stop)
            link.connect()
            link.start()
            self.assertTrue(wait_for(lambda: link.reconnects >= 1, timeout=10))
            self.assertIn(LinkState.DISCONNECTED, states)
            before = link.rows_total
            self.assertTrue(wait_for(lambda: link.rows_total > before + 10))
            self.assertEqual(link.state, LinkState.CONNECTED)

    def test_silence_gives_a_clear_handshake_error(self):
        class Silent:
            is_open = True

            def read(self):
                time.sleep(0.01)
                return b""

            def write(self, d):
                return len(d)

            def close(self):
                pass

        link = ArduinoLink("COM9", transport_factory=Silent, startup_timeout_s=0.4)
        with self.assertRaises(HandshakeError) as ctx:
            link.connect()
        self.assertIn("No AeroTherm data", str(ctx.exception))
        self.assertEqual(link.state, LinkState.ERROR)

    def test_open_errors_are_explained(self):
        def missing():
            raise OSError("could not open port 'COM9': FileNotFoundError(2, 'No such file')")

        def busy():
            raise PermissionError(13, "Access is denied")

        with self.assertRaises(ConnectionError) as ctx:
            ArduinoLink("COM9", transport_factory=missing).connect()
        self.assertIn("port not found", str(ctx.exception))
        with self.assertRaises(ConnectionError) as ctx:
            ArduinoLink("COM9", transport_factory=busy).connect()
        self.assertIn("busy", str(ctx.exception))

    def test_garbage_is_counted_and_never_fatal(self):
        class Scripted:
            is_open = True

            def __init__(self, chunks):
                self.chunks = list(chunks)

            def read(self):
                if self.chunks:
                    return self.chunks.pop(0)
                time.sleep(0.01)
                return b""

            def write(self, d):
                return len(d)

            def close(self):
                pass

        chunks = [config.CSV_HEADER.encode() + b"\r\n",
                  b"100,20.00,21.00,0,OK,OK\r\n", b"???\xff garbage\r\n", b"1,2,3\r\n",
                  b"200,2", b"1.00,22.00,0,OK,OK\r\n", b"300,nan,22.00,1,ERR,OK\r\n", b"400,9999,1,0,OK,OK\r\n"]
        link = ArduinoLink("X", transport_factory=lambda: Scripted(chunks), reconnect=False)
        got, rejected = [], []
        link.on_reading = got.append
        link.on_rejected = lambda line, reason: rejected.append(reason)
        self.addCleanup(link.stop)
        link.connect()
        link.start()
        self.assertTrue(wait_for(lambda: len(got) >= 3 and len(rejected) >= 3))
        self.assertEqual([r.time_ms for r in got], [100, 200, 300])
        self.assertEqual(link.rows_rejected, 3)
        self.assertTrue(math.isnan(got[2].t1_c))

    def test_a_crashing_callback_does_not_kill_the_reader(self):
        logger = logging.getLogger("aerotherm.link")
        logger.disabled = True                      # the traceback is expected here - keep the test output clean
        self.addCleanup(setattr, logger, "disabled", False)
        link = self.make_link()
        n = []

        def boom(_r):
            n.append(1)
            raise RuntimeError("bug in a callback")

        link.on_reading = boom
        link.connect()
        link.start()
        self.assertTrue(wait_for(lambda: len(n) >= 5))


class FakePySerial(unittest.TestCase):
    def setUp(self):
        class FakeSerial:
            def __init__(self, port=None, baudrate=None, timeout=None, write_timeout=None):
                self.port, self.baudrate, self.timeout = port, baudrate, timeout
                self.is_open, self.in_waiting, self.written, self._data = True, 0, [], bytearray()

            def read(self, n=1):
                data = bytes(self._data[:n])
                del self._data[:n]
                self.in_waiting = len(self._data)
                return data

            def write(self, d):
                self.written.append(d)
                return len(d)

            def flush(self):
                pass

            def close(self):
                self.is_open = False

        class P:
            def __init__(self, device, description, vid=None):
                self.device, self.description, self.vid, self.hwid = device, description, vid, ""

        serial = types.ModuleType("serial")
        serial.Serial = FakeSerial
        tools = types.ModuleType("serial.tools")
        lp = types.ModuleType("serial.tools.list_ports")
        lp.comports = lambda: [P("COM1", "Communications Port"), P("COM7", "Arduino Uno (COM7)", 0x2341),
                               P("COM5", "USB-SERIAL CH340 (COM5)", 0x1A86)]
        tools.list_ports = lp
        serial.tools = tools
        ctx = fake_modules({"serial": serial, "serial.tools": tools, "serial.tools.list_ports": lp})
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def test_port_listing_puts_arduinos_first(self):
        ports = list_serial_ports()
        self.assertEqual([p.device for p in ports], ["COM5", "COM7", "COM1"])
        self.assertEqual([p.likely_arduino for p in ports], [True, True, False])

    def test_serial_transport_reads_and_writes(self):
        t = SerialTransport("COM7", 115200)
        self.assertEqual((t._ser.port, t._ser.baudrate), ("COM7", 115200))
        t._ser._data.extend(b"abc\n")
        t._ser.in_waiting = 4
        self.assertEqual(t.read(), b"abc\n")
        t.write(b"PING\n")
        self.assertEqual(t._ser.written, [b"PING\n"])
        t.close()
        self.assertFalse(t.is_open)


class MissingPySerial(unittest.TestCase):
    def test_clear_message(self):
        with fake_modules({"serial": None, "serial.tools": None, "serial.tools.list_ports": None}):
            with self.assertRaises(PySerialMissing):
                list_serial_ports()
            with self.assertRaises(PySerialMissing):
                SerialTransport("COM1", 115200)


if __name__ == "__main__":
    unittest.main()
