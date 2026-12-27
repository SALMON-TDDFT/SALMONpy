"""Execution-mode contracts without MPI, libraries, workers or numerical updates."""
import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from salmonpy import crystal, maxwell
from salmonpy.coordinate_coupling import CoordinateEHField
from salmonpy.coupled import NativeEHField, CoupledStepper
from salmonpy.embedded_tddft import NativeTDDFTBackend
from salmonpy.examples._inputs import read_example
from salmonpy.fast_hse import FastHSEResponseBackend
from salmonpy.fast_hse_mpi import NativeFastHSEBackend
from salmonpy.ld import LorentzDrude, _checked_state
from salmonpy.material_response import ResponseSession, TDDFTResponseBackend, LDResponseBackend
from salmonpy.sbe import SBEInitialState
from salmonpy.tddft import TDDFTInitialState


class ExecutionDefaults(unittest.TestCase):
    def test_ordinary_apis(self):
        for entry in (CoordinateEHField, NativeEHField, CoupledStepper.from_multiscale,
                      ResponseSession, NativeTDDFTBackend, TDDFTResponseBackend,
                      NativeFastHSEBackend, FastHSEResponseBackend, LorentzDrude.new_state,
                      SBEInitialState.new_state, TDDFTInitialState.new_state,
                      crystal.respond, maxwell.couple):
            with self.subTest(entry=entry):
                self.assertEqual(inspect.signature(entry).parameters['execution_mode'].default,
                                 'performance')

    def test_explicit_audit_is_forwarded(self):
        class Factory:
            def new_state(self, *, execution_mode='performance'):
                return SimpleNamespace(execution_mode=execution_mode)
        self.assertEqual(_checked_state(Factory()).execution_mode, 'checked')
        self.assertEqual(maxwell._performance_state(Factory()).execution_mode, 'performance')
        self.assertEqual(_checked_state(SimpleNamespace(new_state=lambda: 1)), 1)

    def test_default_and_checked_reach_nested_model(self):
        # Stop at construction, before any model can run.
        import numpy as np
        drive = crystal.FieldSamples(np.arange(3.), np.zeros((3, 3)), 'A')
        for mode in ('checked', 'performance'):
            kwargs = {} if mode == 'performance' else {'execution_mode': mode}
            for entry in (crystal.respond, maxwell.couple):
                factory = Mock(side_effect=RuntimeError('stop before state creation'))
                model = SimpleNamespace(new_state=factory, backend='test')
                with self.assertRaisesRegex(RuntimeError, 'stop before state creation'):
                    if entry is crystal.respond:
                        entry(model, drive, **kwargs)
                    else:
                        entry(None, model, dt=1., steps=1, **kwargs)
                self.assertEqual(factory.call_args.kwargs['execution_mode'], mode)

    def test_endpoint_adapters(self):
        for backend in (LDResponseBackend, TDDFTResponseBackend):
            self.assertEqual(backend().execution_mode, 'performance')
            self.assertEqual(backend(execution_mode='checked').execution_mode, 'checked')

    def test_packaged_defaults(self):
        for name in ('field_coupling', 'ld_response', 'sbe_response', 'tddft_response'):
            self.assertEqual(read_example(name)['parameters']['cli']['execution_mode'], 'performance')
