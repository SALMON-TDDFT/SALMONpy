import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

class NativeMaterialCatalogTests(unittest.TestCase):
    def load(self,folder,materials):
        from salmonpy.examples._tddft_materials import load_materials
        path=Path(folder)/'materials.json'
        path.write_text(json.dumps({'schema':'salmonpy.native-tddft-materials/1','materials':materials}), encoding='utf-8')
        return load_materials(path)

    def test_material_local_settings_and_paths(self):
        with TemporaryDirectory() as d:
            values=self.load(d,{'oxide':{'bundle':'oxide-gs','input_file':'response.inp',
                'decomposition':[1,2,1,1,1],'points_per_group':2},'metal':{'bundle':'metal-gs'}})
            self.assertEqual(values['oxide'].bundle,Path(d).resolve()/'oxide-gs')
            self.assertEqual(values['oxide'].ranks,2)
            self.assertEqual(values['oxide'].points_per_group,2)
            self.assertEqual(values['metal'].input_file,'rt.inp')
            self.assertEqual(values['metal'].decomposition,(1,1,1,1,1))
            with self.assertRaises(AttributeError):values['oxide'].points_per_group=3

    def test_invalid_entries_and_duplicate_ids_fail_before_native_work(self):
        from unittest.mock import patch
        from salmonpy.examples._tddft_materials import load_materials

        with TemporaryDirectory() as folder:
            path = Path(folder) / 'materials.json'
            valid = {'schema': 'salmonpy.native-tddft-materials/1',
                     'materials': {'oxide': {'bundle': 'oxide-gs'}}}
            invalid = []
            for field, value in (
                ('schema', 'salmonpy.native-tddft-materials/0'),
                ('materials', []),
                ('unknown', 1),
            ):
                data = dict(valid)
                data[field] = value
                invalid.append(json.dumps(data))
            for entry in (
                {'bundle': 'gs', 'typo': 2},
                {'bundle': 'gs', 'decomposition': [1, True, 1, 1, 1]},
                {'bundle': 'gs', 'decomposition': [1, 0, 1, 1, 1]},
                {'bundle': 'gs', 'decomposition': [1, 2**31, 1, 1, 1]},
                {'bundle': 'gs', 'decomposition': [1, 1]},
                {'bundle': 'gs', 'input_file': '../rt.inp'},
                {'bundle': 'gs', 'input_file': '/rt.inp'},
                {'bundle': 'gs', 'input_file': 'rt\n.inp'},
                {'bundle': 'gs', 'input_file': r'\rt.inp'},
                {'bundle': 'gs', 'input_file': r'C:\rt.inp'},
                {'bundle': 'gs', 'input_file': r'..\rt.inp'},
                {'bundle': 'gs', 'points_per_group': 0},
                {'bundle': 'gs', 'points_per_group': True},
                {'bundle': ''},
                {'bundle': 'bad\x00path'},
            ):
                invalid.append(json.dumps({'schema': valid['schema'], 'materials': {'oxide': entry}}))
            for name in ('sbe-point', 'hse-point', 'drude', 'lorentz', ' '):
                invalid.append(json.dumps({'schema': valid['schema'], 'materials': {name: {'bundle': 'gs'}}}))
            invalid.extend((
                '{"schema":"salmonpy.native-tddft-materials/1","materials":{"oxide":{"bundle":"a"},"oxide":{"bundle":"b"}}}',
                '{"schema":"salmonpy.native-tddft-materials/1","materials":{"oxide":{"bundle":"a","bundle":"b"}}}',
            ))
            with patch('subprocess.Popen', side_effect=AssertionError('must not launch')):
                for text in invalid:
                    with self.subTest(text=text):
                        path.write_text(text, encoding='utf-8')
                        with self.assertRaises(ValueError):
                            load_materials(path)
                        self.assertEqual(path.read_text(encoding='utf-8'), text)
                path.write_text(json.dumps(valid), encoding='utf-8')
                repaired = load_materials(path)
                self.assertEqual(repaired['oxide'].bundle, Path(folder).resolve() / 'oxide-gs')
                self.assertFalse(repaired['oxide'].bundle.exists())
                self.assertEqual(repaired['oxide'].ranks, 1)
                self.assertEqual(repaired['oxide'].input_file, 'rt.inp')
                self.assertEqual(sorted(item.name for item in Path(folder).iterdir()), ['materials.json'])
