import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from salmonpy import crystal_symmetry as cs
from salmonpy._hse_assets import _mesh, _weights
from salmonpy.errors import InputError
from salmonpy.fast_hse_mpi import _symmetry_preflight


def silicon():
    sites = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
    return """&system
 yn_periodic='y',yn_symmetry='yyy',al=3*10.26,natom=8,nelem=1
/
&rgrid
 num_rgrid=3*12
/
&kgrid
 num_kgrid=3*4
/
&pseudo
 izatom(1)=14
/
&atomic_red_coor
""" + "".join(f"'Si' {x+d} {y+d} {z+d} 1\n" for d in (0, .25)
              for x, y, z in sites) + "/\n"


class CrystalTest(unittest.TestCase):
    def test_catalog(self):
        materials = json.loads((cs._DATA.parent / "optical_data/catalog.json").read_text(
            encoding="utf8"))["materials"]
        self.assertEqual(cs.catalog()["models"], {m["id"]: m["symbol"] for m in materials})
        for m in materials:
            entry = cs.candidates(m["id"])
            self.assertTrue(entry["templates"])
            self.assertEqual(entry["proxy_only"], m["symbol"] in ("ITO", "SiN"))

    def test_groups(self):
        for key, value in cs.catalog()["templates"].items():
            with self.subTest(key=key):
                file = cs._DATA / (key + ".dat")
                self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), value["sha256"])
                self.assertEqual(len(_symmetry_preflight(file, "yyy")), value["retained"])
                self.assertEqual(len(_symmetry_preflight(file, "nnn")), value["translations"])

    def test_si(self):
        with tempfile.TemporaryDirectory() as d:
            inp = Path(d) / "rt.inp"
            inp.write_text(silicon(), encoding="utf-8")
            for mode, count in (("translations", 4), ("retained", 192)):
                out = Path(d) / mode
                self.assertEqual(cs.prepare("diamond", inp, out, mode=mode)["operations"], count)
                ops = _symmetry_preflight(out, "yyy")
                self.assertEqual(len(ops), count)
                if mode == "translations":
                    self.assertEqual(_weights(*_mesh({"kgrid": "num_kgrid=3*4"}, ops), 64, 8),
                                     [1/64]*64)
                    with self.assertRaises(FileExistsError):
                        cs.prepare("diamond", inp, out, mode=mode)

    def test_incompatible(self):
        with tempfile.TemporaryDirectory() as d:
            inp, out = Path(d) / "rt.inp", Path(d) / "sym.dat"
            for key, text in [
                ("diamond-origin2", silicon()), ("identity", silicon()),
                ("diamond", silicon().replace("3*12", "3*10")),
                ("diamond", silicon().replace("3*4", "2,4,4")),
                ("diamond", silicon().replace("0.25", "0.26", 1)),
                ("diamond", silicon().replace("yyy", "nnn")),
            ]:
                inp.write_text(text, encoding="utf-8")
                with self.assertRaises(InputError):
                    cs.prepare(key, inp, out, mode="retained")
                self.assertFalse(out.exists())

    def test_rutile(self):
        text = """&system
 yn_periodic='y',yn_symmetry='yyy',al=8,8,6,natom=6,nelem=2
/
&rgrid
 num_rgrid=12,12,8
/
&kgrid
 num_kgrid=4,4,2
/
&pseudo
 izatom(1)=22,izatom(2)=8
/
&atomic_red_coor
'Ti' 0 0 0 1
'Ti' .5 .5 .5 1
'O' .305 .305 0 2
'O' .695 .695 0 2
'O' .805 .195 .5 2
'O' .195 .805 .5 2
/
"""
        with tempfile.TemporaryDirectory() as d:
            inp, out = Path(d) / "rt.inp", Path(d) / "sym.dat"
            inp.write_text(text.replace(".305 .305 0 2", ".305 .305 0 1"), encoding="utf-8")
            with self.assertRaises(InputError):
                cs.prepare("rutile", inp, out, mode="retained")
            inp.write_text(text, encoding="utf-8")
            self.assertEqual(cs.prepare("rutile", inp, out, mode="retained")["operations"], 16)
