#!/usr/bin/env python3
"""
AeroTherm - command-line entry point.

  python aerotherm.py ports                              list the serial ports
  python aerotherm.py collect --port COM3 --label coil_only      record real data (Ctrl+C stops)
  python aerotherm.py live --port COM3                   live T1 forecast (monitoring + prediction only)
  python aerotherm.py analyze                            graphs, statistics, fault report
  python aerotherm.py train                              train the T1 forecaster (needs enough real data)
  python aerotherm.py evaluate                           test the saved model on unseen data
  python aerotherm.py export                             write the model as an Arduino header
  python aerotherm.py simulate                           run the engine simulation (assumed parameters)
  python aerotherm.py compare                            simulation vs experiment (kept separate)
  python aerotherm.py dashboard                          open the web dashboard (Streamlit)
  python aerotherm.py selftest                           test everything WITHOUT hardware (virtual Arduino)
  python aerotherm.py test                               run all unit tests + the engine's golden tests

Add --virtual to collect / live / analyze / train / evaluate / export / compare to use the virtual
Arduino's separate software-test data instead of real data.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402


def _need(pkg: str, pip_name: str | None = None) -> bool:
    try:
        __import__(pkg)
        return True
    except ImportError:
        print(f"Missing package '{pkg}'.  Install everything with:  pip install -r requirements.txt")
        return False


def cmd_ports(a) -> int:
    from hardware.serial_communication import PySerialMissing, list_serial_ports
    try:
        ports = list_serial_ports()
    except PySerialMissing as exc:
        print(exc)
        return 2
    if not ports:
        print("No serial ports found.  Plug in the Arduino (USB cable) and try again.")
        return 1
    for p in ports:
        print(p.label())
    return 0


def cmd_collect(a) -> int:
    from hardware.collect_data import run_collect
    return run_collect(port=a.port, label=a.label, duration_s=a.duration, virtual=a.virtual, speed=a.speed,
                       baud=a.baud, prompt=not a.yes)


def cmd_live(a) -> int:
    if not (_need("pandas") and _need("sklearn")):
        return 2
    from ai.live_prediction import run_live
    return run_live(port=a.port, virtual=a.virtual, speed=a.speed, enable_control=a.enable_control, baud=a.baud)


def cmd_analyze(a) -> int:
    if not (_need("pandas") and _need("matplotlib")):
        return 2
    from analysis.analyze_data import main
    from analysis.data_io import NoDataError
    try:
        return main(session=a.session, virtual=a.virtual)
    except (NoDataError, ValueError) as exc:
        print(exc)
        return 2


def cmd_train(a) -> int:
    if not (_need("pandas") and _need("sklearn") and _need("matplotlib")):
        return 2
    from ai.train_model import main
    return main(virtual=a.virtual, force=a.force)


def cmd_evaluate(a) -> int:
    if not (_need("pandas") and _need("sklearn")):
        return 2
    from ai.evaluate_model import main
    return main(virtual=a.virtual)


def cmd_export(a) -> int:
    if not (_need("pandas") and _need("sklearn")):
        return 2
    from ai.export_model import main
    return main(virtual=a.virtual, force=a.force, compare=a.compare)


def cmd_simulate(a) -> int:
    import aerotherm_engine as eng
    import generate_simulated_data as gen
    path = gen.write_csv()
    print("ENGINE SIMULATION - model output from ASSUMED parameters, NOT experimental data\n")
    print(f"{'id':3} {'scenario':40} {'cooling needed':>14} {'peak (K)':>9} {'to limit (s)':>12} {'risk':>7} {'fail-safe':>9}")
    for r in eng.run_experiments():
        ttl = "never" if r["t_to_limit"] is None else str(r["t_to_limit"])
        print(f"{r['id']:3} {r['name']:40} {r['req_pct']:13.1f}% {r['t_peak']:9.1f} {ttl:>12} {r['risk']:>7} "
              f"{'yes' if r['fail_safe'] else 'no':>9}")
    print(f"\nFull temperature curves written to {path}")
    return 0


def cmd_compare(a) -> int:
    if not (_need("pandas") and _need("matplotlib")):
        return 2
    from analysis.comparison import main
    return main(virtual=a.virtual)


def cmd_dashboard(a) -> int:
    if not _need("streamlit"):
        return 2
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard" / "dashboard.py")])


def cmd_selftest(a) -> int:
    if not (_need("pandas") and _need("sklearn") and _need("matplotlib")):
        return 2
    import selftest
    return selftest.run(speed=a.speed, minutes=a.minutes, keep=a.keep)


def cmd_test(a) -> int:
    import unittest
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    print("\nEngine golden-number tests:")
    golden = subprocess.call([sys.executable, "test_aerotherm_engine.py"], cwd=str(ROOT / "simulation"))
    return 0 if (result.wasSuccessful() and golden == 0) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aerotherm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(fn=fn)
        return sp

    def virt(sp):
        sp.add_argument("--virtual", action="store_true", help="use the virtual Arduino / virtual test data (software test only)")

    add("ports", cmd_ports, "list serial ports")

    sp = add("collect", cmd_collect, "record data from the Arduino")
    sp.add_argument("--port", help="e.g. COM3 or /dev/ttyACM0 (asked interactively if omitted)")
    sp.add_argument("--label", default="unlabeled", help=f"experiment label, e.g. {', '.join(config.EXPERIMENT_LABELS[:3])}")
    sp.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds of data (0 = until Ctrl+C)")
    sp.add_argument("--baud", type=int, default=config.BAUD_RATE)
    sp.add_argument("--speed", type=float, default=1.0, help="virtual Arduino only: run faster than real time")
    sp.add_argument("--yes", action="store_true", help="do not wait for Enter before logging")
    virt(sp)

    sp = add("live", cmd_live, "live monitoring + T1 forecast")
    sp.add_argument("--port")
    sp.add_argument("--baud", type=int, default=config.BAUD_RATE)
    sp.add_argument("--speed", type=float, default=1.0)
    sp.add_argument("--enable-control", action="store_true",
                    help="let the AI switch the cooling relay (asks for supervisor confirmation; OFF by default)")
    virt(sp)

    sp = add("analyze", cmd_analyze, "graphs, statistics and fault report")
    sp.add_argument("--session", help="session id for graphs 03-05 (default: newest)")
    virt(sp)
    sp = add("train", cmd_train, "train the T1 forecaster")
    sp.add_argument("--force", action="store_true", help="train even if the data is insufficient (result is marked EXPLORATORY)")
    virt(sp)
    sp = add("evaluate", cmd_evaluate, "evaluate the saved model on unseen data")
    virt(sp)
    sp = add("export", cmd_export, "export the model to an Arduino header")
    sp.add_argument("--force", action="store_true", help="export a model that is not READY (marked NOT VALIDATED)")
    sp.add_argument("--compare", metavar="FILE", help="compare the real Arduino's printed predictions with Python")
    virt(sp)
    add("simulate", cmd_simulate, "run the engine simulation (assumed parameters)")
    sp = add("compare", cmd_compare, "simulation vs experiment (kept separate)")
    virt(sp)
    add("dashboard", cmd_dashboard, "open the Streamlit dashboard")
    sp = add("selftest", cmd_selftest, "test the whole system on the virtual Arduino")
    sp.add_argument("--speed", type=float, default=100.0)
    sp.add_argument("--minutes", type=float, default=10.0, help="virtual minutes per session")
    sp.add_argument("--keep", action="store_true", help="keep earlier virtual data")
    add("test", cmd_test, "run all tests")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
