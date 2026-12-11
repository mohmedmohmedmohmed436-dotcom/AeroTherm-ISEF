"""
Smoke test of dashboard/dashboard.py against a FAKE Streamlit (Streamlit itself is not needed to run
this test).  It proves the page code runs end to end and draws its figures; it cannot prove that every
Streamlit call is used correctly - run `python aerotherm.py dashboard` for that.
"""
import importlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import config
from ai.train_model import train_from_frame
from runtime import Runtime
from tests.helpers import fake_modules, temp_paths, wait_for
from tests.synthetic import make_dataset


class FakeContainer:
    def __init__(self, st):
        self._st = st

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        return getattr(self._st, name)


class FakeStreamlit(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.session_state = {}
        self.pyplot_calls = 0
        self.error_calls = []
        self.metrics = []
        self.sidebar = FakeContainer(self)

    def __getattr__(self, name):                     # any other Streamlit call is a harmless no-op
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None

    # decorators
    def cache_resource(self, func=None, **kw):
        def deco(f):
            cache = {}

            def wrapper(*a, **k):
                if "v" not in cache:
                    cache["v"] = f(*a, **k)
                return cache["v"]
            return wrapper
        return deco(func) if callable(func) else deco

    def fragment(self, func=None, run_every=None):
        return (lambda f: f) if func is None else func

    # layout
    def columns(self, spec, **kw):
        n = spec if isinstance(spec, int) else len(spec)
        return [FakeContainer(self) for _ in range(n)]

    def tabs(self, labels):
        return [FakeContainer(self) for _ in labels]

    def expander(self, *a, **k):
        return FakeContainer(self)

    # inputs (return their default, like a page nobody has touched)
    def button(self, *a, **k):
        return False

    def checkbox(self, *a, **k):
        return False

    def text_input(self, *a, **k):
        return ""

    def selectbox(self, label, options, index=0, **k):
        return list(options)[index]

    def slider(self, label, min_value=None, max_value=None, value=None, **k):
        return value

    def number_input(self, label, min_value=None, max_value=None, value=None, **k):
        return value

    # outputs we want to observe
    def pyplot(self, fig, *a, **k):
        assert hasattr(fig, "savefig"), "st.pyplot needs a matplotlib figure"
        self.pyplot_calls += 1

    def error(self, *a, **k):
        self.error_calls.append(a)

    def metric(self, label, value, *a, **k):
        self.metrics.append((label, value))


class DashboardSmoke(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.paths = temp_paths(self.tmp, virtual=True)
        p = mock.patch.object(config, "paths_for", lambda virtual: self.paths)
        p.start()
        self.addCleanup(p.stop)
        self.fake = FakeStreamlit()
        q = fake_modules({"streamlit": self.fake})
        q.__enter__()
        self.addCleanup(q.__exit__, None, None, None)
        sys.modules.pop("dashboard.dashboard", None)
        self.addCleanup(lambda: sys.modules.pop("dashboard.dashboard", None))
        self.mod = importlib.import_module("dashboard.dashboard")
        self.rt = Runtime()
        self.addCleanup(self.rt.disconnect)
        self.mod.get_runtime = lambda: self.rt

    def test_page_renders_when_nothing_is_connected(self):
        self.mod.main()
        self.assertEqual(self.fake.pyplot_calls, 2)                  # simulation tab + comparison tab (no live data)
        self.assertEqual(self.fake.error_calls, [])

    def test_page_renders_while_connected_to_the_virtual_arduino(self):
        train_from_frame(make_dataset(4, 600), out_dir=self.paths.models_dir, graphs_dir=self.paths.graphs_dir,
                         data_source="virtual")
        self.rt.connect("VIRTUAL", virtual_speed=100)
        self.assertTrue(wait_for(lambda: self.rt.snapshot()["model_state"] == "OK", timeout=10))
        self.rt.start_collection("smoke")
        self.assertTrue(wait_for(lambda: self.rt.snapshot()["collector"]["rows_saved"] >= 40, timeout=10))
        self.fake.pyplot_calls = 0
        self.mod.main()
        self.assertGreaterEqual(self.fake.pyplot_calls, 5)           # live, forecast, simulation, comparison x2
        self.assertEqual(self.fake.error_calls, [])
        labels = [m[0] for m in self.fake.metrics]
        for needed in ("T1 - combustion chamber", "T2 - after cooling system", "Cooling relay", "Serial link",
                       f"Predicted T1 in {self.rt.horizon_s} s", "Cooling flow needed"):
            self.assertIn(needed, labels)
        self.rt.stop_collection()
        self.mod.main()                                              # with recorded sessions on disk

    def test_a_sensor_fault_is_shown_as_a_fault_not_a_number(self):
        self.rt.connect("VIRTUAL", virtual_speed=50)
        self.assertTrue(wait_for(lambda: self.rt.snapshot()["latest"] is not None))
        self.rt.link._transport.set_fault(1, True)
        self.assertTrue(wait_for(lambda: not self.rt.snapshot()["latest"].s1_ok))
        self.mod.main()
        t1_metric = [v for k, v in self.fake.metrics if k == "T1 - combustion chamber"][-1]
        self.assertEqual(t1_metric, "FAULT")
        self.assertGreaterEqual(len(self.fake.error_calls), 1)       # the red banner about the T1 fault


if __name__ == "__main__":
    unittest.main()
