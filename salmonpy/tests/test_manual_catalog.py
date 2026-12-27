"""Refuse ambiguous task catalogs without launching calculation machinery."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
from importlib.resources import files

from salmonpy.manual import _load_catalog, load, task_details


class CatalogStorageTests(unittest.TestCase):
    def fixture(self, root):
        source = files('salmonpy')
        shutil.copytree(source.joinpath('manual_catalog'), root / 'manual_catalog')
        shutil.copyfile(source.joinpath('contracts.json'), root / 'contracts.json')
        for name in load()['documents']:
            target = root.joinpath(*name.split('/'))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.joinpath(*name.split('/')).read_bytes())
        return root / 'manual_catalog/tasks/dft.json'

    def test_refuses_invalid_order_id_json_and_resource_references(self):
        mutations = (
            ('missing order', lambda t: t.pop('order')),
            ('boolean order', lambda t: t.update(order=True)),
            ('duplicate order', lambda t: t.update(order=0)),
            ('wrong id', lambda t: t.update(id='another_task')),
            ('missing guide', lambda t: t.update(guides={'ja': 'MISSING.md'})),
            ('escape', lambda t: t.update(guides={'ja': '../outside.md'})),
            ('absolute', lambda t: t.update(guides={'ja': '/outside.md'})),
            ('missing section', lambda t: t.update(guide_section={'ja': 'NONEXISTENT'})),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_path = self.fixture(root)
            original = task_path.read_text(encoding='utf-8')
            for label, mutate in mutations:
                with self.subTest(case=label):
                    task = json.loads(original)
                    mutate(task)
                    task_path.write_text(json.dumps(task), encoding='utf-8')
                    with self.assertRaises(ValueError):
                        _load_catalog(root)
                    task_path.write_text(original, encoding='utf-8')
            task_path.write_text(original.replace('"id": "dft"', '"id": "dft", "id": "dft"'), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
                _load_catalog(root)
            task_path.write_text(original, encoding='utf-8')
            extra = root / 'manual_catalog/catalog.json'
            extra.write_text(extra.read_text(encoding='utf-8').replace('"schema_version":', '"schema_version": "duplicate", "schema_version":'), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
                _load_catalog(root)

    def test_reads_offline_with_independent_results_and_common_guidance(self):
        with patch('subprocess.Popen', side_effect=AssertionError('launched process')), \
                patch('ctypes.CDLL', side_effect=AssertionError('loaded library')):
            first = load()
            first['tasks'][0]['id'] = 'caller-modified'
            second = load()
            self.assertNotEqual(second['tasks'][0]['id'], 'caller-modified')
            for task in second['tasks']:
                for lang in ('ja', 'en'):
                    with self.subTest(task=task['id'], lang=lang):
                        result = task_details(task['id'], lang=lang)
                        self.assertEqual(result['global_advisory'], second['global_advisory'])
                        self.assertIn('human confirmation', ' '.join(result['global_advisory']['notes']))
                        self.assertTrue(result['instructions'][0]['text'])
                        self.assertTrue(result['instruction_sections'])
                        self.assertTrue(result['translation_available'])
                        self.assertEqual(result['instruction_language'], lang)


class CatalogExportTests(unittest.TestCase):
    def test_dump_json_and_reject_mixed_modes(self):
        import contextlib
        import io
        from salmonpy.manual import main
        output = io.StringIO()
        with patch('sys.argv', ['manual', '--dump-json']), contextlib.redirect_stdout(output):
            main()
        self.assertEqual(json.loads(output.getvalue()), load())
        for args in (['query'], ['--task', 'dft'], ['--section', '0'], ['--full']):
            with self.subTest(args=args), patch('sys.argv', ['manual', '--dump-json', *args]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)


class CompactSearchTests(unittest.TestCase):
    def run_cli(self, *args):
        import contextlib
        import io
        from salmonpy.manual import main
        output = io.StringIO()
        with patch('sys.argv', ['manual', *args]), contextlib.redirect_stdout(output):
            main()
        return output.getvalue()

    def test_cli_search_is_compact_and_all_fields_keeps_previous_output(self):
        from salmonpy.manual import search
        query = 'TDDFTとFDTDをつなぎたい'
        full = search(query)
        compact_text = self.run_cli(query)
        compact = json.loads(compact_text)
        self.assertEqual(json.loads(self.run_cli('--all-fields', query)), full)
        self.assertEqual(compact, search(query, compact=True))
        self.assertLess(len(compact_text), len(json.dumps(full, ensure_ascii=False, indent=2)) / 3)
        self.assertEqual([t['id'] for t in compact['tasks']], [t['id'] for t in full['tasks']])
        self.assertEqual(compact['matches'], full['matches'])
        self.assertEqual(compact['beginner_intake'], full['beginner_intake'])
        for task in compact['tasks']:
            self.assertFalse({'advisory', 'contract_bindings', 'environment'} & set(task))
            self.assertIn('intent', task)
        for key in ('task_catalog', 'global_advisory', 'sources', 'getting_started', 'environment'):
            self.assertNotIn(key, compact)
            self.assertIn(key, compact['omitted']['catalog_fields'])
        self.assertIn('--all-fields', compact['omitted']['all_fields_command'])
        with self.assertRaises(ValueError):
            search(query, compact='yes')

    def test_all_fields_requires_a_query(self):
        import contextlib
        import io
        for args in (['--all-fields'], ['--all-fields', '--task', 'dft']):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                self.run_cli(*args)
            self.assertEqual(error.exception.code, 2)


class CatalogConversionTests(unittest.TestCase):
    @unittest.skipUnless((Path(__file__).resolve().parents[2] / 'tools/split_manual.py').is_file(),
                         'developer conversion tool requires source checkout')
    def test_conversion_is_deterministic_and_refuses_unreviewed_changes(self):
        import importlib.util
        tool = Path(__file__).resolve().parents[2] / 'tools/split_manual.py'
        spec = importlib.util.spec_from_file_location('split_manual_test', tool)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.json'
            source.write_text(json.dumps(load()), encoding='utf-8')
            target = root / 'catalog'
            module.split(source, target)
            before = {p.relative_to(target): p.read_bytes() for p in target.rglob('*') if p.is_file()}
            module.split(source, target)
            self.assertEqual(before, {p.relative_to(target): p.read_bytes() for p in target.rglob('*') if p.is_file()})
            extra = target / 'tasks/extra.json'
            extra.write_text('{}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'refusing overwrite'):
                module.split(source, target)
            self.assertEqual(extra.read_text(encoding='utf-8'), '{}')
