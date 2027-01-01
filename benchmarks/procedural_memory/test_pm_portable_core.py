"""Smoke-test the opt-in package outside the source checkout and virtual environment."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

BUILDER = Path(__file__).resolve().parents[2] / "packaging/procedural_memory/build_pilot.py"

SMOKE = """
import sys
sys.path.insert(0,sys.argv[1])
from skydive_pm_pilot.dispatch_advisor import DispatchAdvisor, HostFacts, Shelf
from skydive_pm_pilot.induction import Source, Fragment, Scope, induce
def key(n):
    return f"{n:032x}"
origins=frozenset(Source(key(i),key(8),key(i+10),"demo") for i in (1,2))
rows=[Fragment(s,key(20),"valid","invoke","confirmed",True) for s in origins]
(rule,)=induce(rows,scope=Scope("demo",origins),model=key(4),tools=key(5))
store=Shelf((rule,),frozenset({(rule.id,rule.version)}))
advisor=DispatchAdvisor("program",store)
facts=HostFacts(key(20),key(8),key(3),key(6),key(7),key(4),key(5),"valid",frozenset({"invoke"}),True,True,True,True,True,True)
p=advisor.suggest(facts)
assert p.kind=="PROPOSE"
assert store.withdraw(key(1)) and advisor.recheck(p,facts).kind=="STOP"
assert not {"freefall","win32api","procedural_memory","screen_control"}.intersection(sys.modules)
"""


class Standalone(unittest.TestCase):
    def test_reproducible_private_free_zip(self):
        with tempfile.TemporaryDirectory() as folder:

            def make(name):
                path = Path(folder) / name
                subprocess.run([sys.executable, "-I", "-B", "-S", str(BUILDER), str(path)], cwd=folder, check=True)
                return path

            package = make("core.zip")
            self.assertEqual(package.read_bytes(), make("second.zip").read_bytes())
            with zipfile.ZipFile(package) as z:
                self.assertEqual(
                    set(z.namelist()),
                    {
                        "LICENSE",
                        *(
                            f"skydive_pm_pilot/{name}.py"
                            for name in ("__init__", "symbols", "induction", "dispatch_advisor")
                        ),
                    },
                )
            subprocess.run([sys.executable, "-I", "-B", "-S", "-c", SMOKE, str(package)], cwd=folder, check=True)
