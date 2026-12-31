"""Editable sample conditions, including preparation without a solver launch."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
import contextlib
import io
import runpy
import sys
from unittest.mock import patch


class ExampleInputTests(unittest.TestCase):
    def test_export_without_required_runtime_and_external_override(self):
        from salmonpy.examples._inputs import example_args
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'conditions.json'
            parser=argparse.ArgumentParser();parser.add_argument('runtime');parser.add_argument('output');parser.add_argument('--execution-mode')
            with self.assertRaises(SystemExit) as result:
                example_args(parser,'sbe_response',['--write-input',str(path)])
            self.assertEqual(result.exception.code,0)
            raw=json.loads(path.read_text(encoding='utf-8'));raw['parameters']['time']['dt']=.01
            path.write_text(json.dumps(raw), encoding='utf-8')
            parser=argparse.ArgumentParser();parser.add_argument('runtime');parser.add_argument('output');parser.add_argument('--execution-mode')
            args,cfg=example_args(parser,'sbe_response',['engine','new-output','--input',str(path)])
            self.assertEqual(cfg['time']['dt'],.01);self.assertEqual(args.runtime,'engine')
            with self.assertRaises(FileExistsError):
                example_args(argparse.ArgumentParser(),'sbe_response',['--write-input',str(path)])

    def test_molecular_batch_templates_export_without_computation(self):
        from salmonpy.examples.prepare_molecular_batch import main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch('ctypes.CDLL', side_effect=AssertionError('export loaded a solver')), \
                    patch('subprocess.Popen', side_effect=AssertionError('export launched a process')), \
                    patch('salmonpy.batch_molecular.prepare_from_file',
                          side_effect=AssertionError('export inspected GS or prepared calculation')):
                for flag, field_key in (('--write-input', 'drive_file'),
                                        ('--write-grid-input', 'grid_file')):
                    path = root/(field_key+'.json')
                    argv = ['prepare_molecular_batch', flag, str(path)]
                    with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaises(SystemExit) as result:
                            main()
                    self.assertEqual(result.exception.code, 0)
                    saved = path.read_bytes()
                    config = json.loads(saved)
                    for case in config['cases'].values():
                        self.assertEqual(set(case), {field_key, 'dt'})
                    with patch.object(sys, 'argv', argv), self.assertRaises(FileExistsError):
                        main()
                    self.assertEqual(path.read_bytes(), saved)
                with patch.object(sys, 'argv', ['prepare_molecular_batch',
                        '--write-input', str(root/'uniform.json'),
                        '--write-grid-input', str(root/'grid.json')]), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                    main()
                self.assertEqual(result.exception.code, 2)
                self.assertFalse((root/'uniform.json').exists())
                self.assertFalse((root/'grid.json').exists())

    def test_wrong_example_nonfinite_and_cli_precedence(self):
        from salmonpy.examples._inputs import example_args,read_example
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'conditions.json'
            doc=read_example('sbe_response');doc['example']='ld_response';path.write_text(json.dumps(doc), encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'example'):
                example_args(argparse.ArgumentParser(),'sbe_response',['--input',str(path)])
            path.write_text('{"schema":"salmonpy.example/1","example":"sbe_response","parameters":{"x":NaN}}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'finite'):
                example_args(argparse.ArgumentParser(),'sbe_response',['--input',str(path)])
            parser=argparse.ArgumentParser();parser.add_argument('--execution-mode')
            args,cfg=example_args(parser,'sbe_response',['--execution-mode','performance'])
            self.assertEqual(args.execution_mode,'performance')
            doc=read_example('fdtd_waveplate');doc['parameters']['cli']['run']=True
            path.write_text(json.dumps(doc), encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'explicit --run'):
                example_args(argparse.ArgumentParser(),'fdtd_waveplate',['--input',str(path)])

            for text in (
                '{"schema":"salmonpy.example/0","example":"sbe_response","parameters":{}}',
                '{"schema":"salmonpy.example/1","example":"sbe_response","parameters":[]}',
                '{"schema":"salmonpy.example/1","example":"sbe_response","parameters":{"x":Infinity}}',
                '{"schema":"salmonpy.example/1","example":"sbe_response","parameters":{"x":-Infinity}}',
                '{"schema":"salmonpy.example/1","example":"sbe_response","parameters":{"x":1,"x":2}}',
                '{"schema":"salmonpy.example/1","schema":"salmonpy.example/1","example":"sbe_response","parameters":{}}',
            ):
                with self.subTest(text=text), patch('subprocess.Popen', side_effect=AssertionError('must not start')):
                    path.write_text(text, encoding='utf-8')
                    with self.assertRaises(ValueError):
                        read_example('sbe_response', path)
                    self.assertEqual(path.read_text(encoding='utf-8'), text)
            doc = read_example('sbe_response')
            doc['parameters']['cli'] = {'unknown_option': 1}
            path.write_text(json.dumps(doc), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'unknown CLI'):
                example_args(argparse.ArgumentParser(), 'sbe_response', ['--input', str(path)])
            doc['parameters']['cli'] = {'execution_mode': 'checked'}
            doc['parameters']['user_notes'] = {'purpose': 'custom extension'}
            path.write_text(json.dumps(doc), encoding='utf-8')
            parser = argparse.ArgumentParser()
            parser.add_argument('--execution-mode')
            args, cfg = example_args(parser, 'sbe_response',
                                     ['--input', str(path), '--execution-mode', 'performance'])
            self.assertEqual(args.execution_mode, 'performance')
            self.assertEqual(cfg['user_notes']['purpose'], 'custom extension')
            cfg['user_notes']['purpose'] = 'changed'
            self.assertEqual(read_example('sbe_response', path)['parameters']['user_notes']['purpose'],
                             'custom extension')

    def test_export_all_templates_without_runtime_or_calculation(self):
        from salmonpy.examples import _inputs
        templates=Path(_inputs.__file__).with_name('inputs')
        entrypoints = {'prepare_molecular_grid_batch': ('prepare_molecular_batch', '--write-grid-input')}
        with tempfile.TemporaryDirectory() as directory:
            from salmonpy.examples.external_solver_sample import NAMES, main
            bundle = Path(directory) / 'external'
            with patch('subprocess.Popen', side_effect=AssertionError('export launched a process')):
                self.assertEqual(main(['--write-inputs', str(bundle)]), 0)
            for path in templates.glob('*.json'):
                if path.stem in NAMES:
                    self.assertEqual(json.loads((bundle / path.name).read_text(encoding='utf-8')),
                                     json.loads(path.read_text(encoding='utf-8')))
                    continue
                with self.subTest(example=path.stem):
                    output = Path(directory) / path.name
                    document = json.loads(path.read_text(encoding='utf-8'))
                    module, flag = entrypoints.get(path.stem, (document.get('example', path.stem), '--write-input'))
                    argv = [module, flag, str(output)]
                    if path.stem not in entrypoints and module != path.stem:
                        argv.extend(['--input', str(path)])
                    with patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()),patch('subprocess.Popen',side_effect=AssertionError('export launched a process')):
                        if path.stem=='local_fdtd_grid':
                            runpy.run_module('salmonpy.examples.'+module,run_name='__main__')
                        else:
                            with self.assertRaises(SystemExit) as done:
                                runpy.run_module('salmonpy.examples.'+module,run_name='__main__')
                            self.assertEqual(done.exception.code,0)
                    self.assertEqual(json.loads(output.read_text(encoding='utf-8')), document)

    def test_changed_conditions_reach_models_and_scalar_tensor_materials(self):
        from salmonpy.examples._inputs import read_example,fdtd_model,sbe_model
        from salmonpy.fields import AcosPulse
        import numpy as np
        cfg=read_example('fdtd_layers')['parameters']['calculation']
        cfg['dt']=.002;cfg['steps']=8;cfg['source']['axis']=1
        cfg['source']['pulse']['polarization']=[1.,0.,0.]
        cfg['materials'][0]['parameters']['damping']=[3.]
        model=fdtd_model(cfg)
        self.assertEqual(model.dt,.002);self.assertEqual(model.steps,8)
        self.assertEqual(model.source.axis,1);self.assertEqual(model.materials[0].damping[0],3.)
        original=read_example('sbe_response')['parameters']
        original['model']['electrons']=4;initial=sbe_model(original['model'])
        self.assertEqual(initial.electrons,4)
        omega=.3;original['pulse']['omega']=omega
        self.assertEqual(AcosPulse(**original['pulse']).omega,omega)
