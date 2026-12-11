import math
import unittest

from hardware.protocol import (HEADER, LineAssembler, ProtocolError, build_command, classify_line,
                               parse_data_line, parse_message)


class ParseDataRows(unittest.TestCase):
    def test_valid_row(self):
        r = parse_data_line("12000,512.25,201.50,1,OK,OK")
        self.assertEqual((r.time_ms, r.t1_c, r.t2_c, r.cooling_state), (12000, 512.25, 201.5, 1))
        self.assertTrue(r.all_ok)

    def test_sensor_fault_is_nan_never_zero(self):
        r = parse_data_line("13000,nan,201.50,1,ERR,OK")
        self.assertTrue(math.isnan(r.t1_c))
        self.assertFalse(r.s1_ok)
        self.assertTrue(r.s2_ok)
        self.assertFalse(r.all_ok)

    def test_error_status_wins_over_a_number(self):
        r = parse_data_line("1,55.0,20.0,0,ERR,OK")
        self.assertTrue(math.isnan(r.t1_c))

    def test_both_sensors_faulty(self):
        r = parse_data_line("5,nan,nan,1,ERR,ERR")
        self.assertTrue(math.isnan(r.t1_c) and math.isnan(r.t2_c))

    def test_invalid_rows_are_rejected_with_a_reason(self):
        cases = {
            "1,2,3": "wrong_field_count",
            "1,2,3,0,OK,OK,extra": "wrong_field_count",
            "x,1,2,0,OK,OK": "bad_time_ms",
            "-5,1,2,0,OK,OK": "bad_time_ms",
            "1.5,1,2,0,OK,OK": "bad_time_ms",
            "1,abc,2,0,OK,OK": "bad_temperature",
            "1,nan,2,0,OK,OK": "nonfinite_temperature_with_OK_status",
            "1,inf,2,0,OK,OK": "nonfinite_temperature_with_OK_status",
            "1,5000,2,0,OK,OK": "temperature_out_of_range",
            "1,10,-80,0,OK,OK": "temperature_out_of_range",
            "1,10,20,2,OK,OK": "bad_cooling_state",
            "1,10,20,0,MAYBE,OK": "bad_sensor_status",
        }
        for line, reason in cases.items():
            with self.subTest(line=line):
                with self.assertRaises(ProtocolError) as ctx:
                    parse_data_line(line)
                self.assertEqual(ctx.exception.reason, reason)

    def test_status_is_case_insensitive_and_spaces_are_trimmed(self):
        r = parse_data_line(" 7 , 20.5 , 21.0 , 0 , ok , Ok ")
        self.assertTrue(r.all_ok and r.t1_c == 20.5)


class Classify(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(classify_line("")[0], "blank")
        self.assertEqual(classify_line(HEADER)[0], "header")
        self.assertEqual(classify_line("100,20.0,21.0,0,OK,OK")[0], "data")
        kind, msg = classify_line("#INFO,AeroTherm,fw=2.0,warn_c=250.0")
        self.assertEqual(kind, "message")
        self.assertEqual((msg.tag, msg.fields[0], msg.kv["fw"], msg.kv["warn_c"]), ("INFO", "AeroTherm", "2.0", "250.0"))
        self.assertEqual(classify_line("garbage")[0], "malformed")
        self.assertEqual(classify_line("time_ms,T1,T2")[0], "malformed")

    def test_event_message(self):
        _, msg = classify_line("#EVENT,MAX_TEMP_ALARM_STOP_HEAT")
        self.assertEqual((msg.tag, msg.fields), ("EVENT", ("MAX_TEMP_ALARM_STOP_HEAT",)))

    def test_parse_message_lowercases_keys(self):
        self.assertEqual(parse_message("#STATUS,Mode=LOCAL,cooling=1").kv, {"mode": "LOCAL", "cooling": "1"})


class Commands(unittest.TestCase):
    def test_allowed(self):
        for cmd in ("HELLO", "PING", "STATUS", "MODE,MONITOR", "MODE,LOCAL", "MODE,PYTHON", "COOLING,0", "COOLING,1"):
            self.assertEqual(build_command(cmd), (cmd + "\n").encode())

    def test_normalised(self):
        self.assertEqual(build_command(" cooling,1 "), b"COOLING,1\n")

    def test_arbitrary_text_never_leaves_python(self):
        for bad in ("FAN,ON", "COOLING,2", "COOLING,1;MODE,LOCAL", "", "GAS,OPEN", "COOLING,1\nCOOLING,0", "rm -rf /"):
            with self.subTest(cmd=bad):
                with self.assertRaises(ValueError):
                    build_command(bad)


class Assembler(unittest.TestCase):
    def test_partial_chunks(self):
        a = LineAssembler()
        self.assertEqual(a.feed(b"12,3"), [])
        self.assertEqual(a.feed(b"4\r\n56\n7"), ["12,34", "56"])
        self.assertEqual(a.feed(b"8\n"), ["78"])

    def test_blank_lines_skipped_and_bad_bytes_survive(self):
        a = LineAssembler()
        out = a.feed(b"\r\n\n\xff\xfeabc\n")
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].endswith("abc"))

    def test_overlong_line_is_discarded_once(self):
        a = LineAssembler(max_len=20)
        out = a.feed(b"A" * 100 + b"\nOK\n")
        self.assertEqual(out, ["OK"])
        self.assertEqual(a.overflows, 1)


if __name__ == "__main__":
    unittest.main()
