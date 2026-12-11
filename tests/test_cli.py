import contextlib
import io
import unittest

import aerotherm


class CommandLine(unittest.TestCase):
    def test_every_command_parses(self):
        p = aerotherm.build_parser()
        cases = [
            ["ports"], ["collect", "--port", "COM3", "--label", "coil_only", "--duration", "60"],
            ["collect", "--virtual", "--speed", "50", "--yes"], ["live", "--port", "COM3"],
            ["live", "--virtual", "--enable-control"], ["analyze", "--session", "20261204_101500"], ["train"],
            ["train", "--virtual", "--force"], ["evaluate"], ["export"], ["export", "--compare", "out.txt"],
            ["simulate"], ["compare"], ["dashboard"], ["selftest", "--minutes", "5"], ["test"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                self.assertTrue(callable(p.parse_args(argv).fn))

    def test_ai_control_is_off_unless_asked_for(self):
        self.assertFalse(aerotherm.build_parser().parse_args(["live"]).enable_control)

    def test_a_command_is_required(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            aerotherm.build_parser().parse_args([])


if __name__ == "__main__":
    unittest.main()
