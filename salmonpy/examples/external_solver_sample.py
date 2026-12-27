"""Export or validate a three-JSON external solver sample without launching a solver."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ._inputs import read_example
from ..external_response import Completion, EndpointResponse, InitialResponse, bind_external

NAMES = ('external_solver', 'external_validation', 'external_onepoint')
STAGES = ('official_regression', 'ground_state', 'zero_field', 'weak_field',
          'prescribed_live', 'bidirectional', 'energy')


def load_inputs(directory=None):
    return {name: read_example(name, Path(directory)/f'{name}.json' if directory else None)
            for name in NAMES}


def export_inputs(documents, directory):
    directory = Path(directory)
    directory.mkdir()
    for name in NAMES:
        with (directory/f'{name}.json').open('x', encoding='utf-8') as stream:
            json.dump(documents[name], stream, indent=2, allow_nan=False)
            stream.write('\n')


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            sha.update(block)
    return sha.hexdigest()


def verify_files(records, root):
    """Verify recorded evidence and use only paths inside the selected archive."""
    if not isinstance(records, dict):
        raise ValueError('evidence must be a role-to-file mapping')
    resolved = {}
    for role, record in records.items():
        if not isinstance(record, dict) or set(record) != {'path', 'sha256'}:
            raise ValueError(f'invalid evidence record: {role}')
        relative = Path(record['path'])
        path = (root/relative).resolve(strict=True)
        if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'evidence outside archive: {role}')
        if digest(path) != record['sha256']:
            raise ValueError(f'evidence SHA256 mismatch: {role}')
        resolved[role] = path
    return resolved


def _number(value, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError('invalid finite numeric parameter')
    return value


def validate_inputs(documents):
    if set(documents) != set(NAMES):
        raise ValueError('three sample documents required')
    for name in NAMES:
        if documents[name].get('schema') != 'salmonpy.example/1' or documents[name].get('example') != name:
            raise ValueError('sample schema or identity mismatch')
    solver, validation, point = (documents[name]['parameters'] for name in NAMES)
    if not isinstance(solver.get('records', {}), dict):
        raise ValueError('external record bindings must be an object')
    if solver['mode'] not in ('mock', 'saved'):
        raise ValueError('sample supports only mock or saved observations')
    if any(not isinstance(solver[key], str) or not solver[key].strip()
           for key in ('solver', 'version', 'adapter', 'material_id')):
        raise ValueError('solver and material identity required')
    if solver['physical'].get('gauge') != 'velocity' or solver['physical'].get('A_unit') != 'A/c:au' or solver['physical'].get('J_unit') != 'charge-current-density:au' or solver['physical'].get('axes') != ['x', 'y', 'z']:
        raise ValueError('incompatible A/J physical contract')
    _number(solver['dt_au'], positive=True)
    if type(solver['steps']) is not int or solver['steps'] < 1:
        raise ValueError('positive step count required')
    resources = solver['resources']
    if any(type(resources[key]) is not int or resources[key] <= 0 for key in ('field_ranks', 'matter_ranks', 'threads')) or resources['matter_ranks'] != 1:
        raise ValueError('sample requires positive resources and one matter rank')
    if validation['stages'] != list(STAGES):
        raise ValueError('validation stages missing or reordered')
    for key in ('absolute_AJ_au', 'linearity_relative_L2', 'transverse_relative'):
        _number(validation['criteria'][key], positive=True)
    if type(point['point_id']) is not int or point['point_id'] < 0:
        raise ValueError('nonnegative point ID required')
    if solver['mode'] == 'mock':
        if solver['fixed_files'] or validation['evidence'] or point['evidence']:
            raise ValueError('mock input cannot claim saved evidence')
        if point['field']['kind'] != 'synthetic_recurrence':
            raise ValueError('mock field must be synthetic')
        coefficient = _number(solver['mock_response_coefficient'])
        feedback = _number(point['field']['feedback_coefficient'])
        if coefficient == 0 or feedback == 0:
            raise ValueError('mock bidirectional sample requires nonzero response and feedback')
        if type(point['field']['uses_J0']) is not bool:
            raise ValueError('initial current policy required')
        a = np.asarray(point['field']['incident_A_over_c_au'], dtype=float)
        if a.shape != (solver['steps']+1, 3) or not np.isfinite(a).all() or np.any(a[0]) or not np.any(a[1:-1]):
            raise ValueError('mock requires finite endpoints, zero initial A and a drive before the last step')
    return solver, validation, point


class MockWorker:
    """Linear algebraic response only; no electronic or electromagnetic solver."""
    def __init__(self, solver):
        self.dt = solver['dt_au']
        self.steps = solver['steps']
        self.coefficient = solver['mock_response_coefficient']
        self.closed = False

    def initialize(self, timeout):
        return InitialResponse(self.dt, self.steps, 0., (0., 0., 0.))

    def advance(self, request, timeout):
        return EndpointResponse(request.step, request.start, request.end,
                                tuple(self.coefficient * a for a in request.A_end))

    def finish(self, timeout):
        return Completion(self.steps, 0)

    def close(self):
        self.closed = True


def mock_report(solver, validation, point):
    field = point['field']
    incident = np.asarray(field['incident_A_over_c_au'], dtype=float)
    coefficient = solver['mock_response_coefficient']
    tolerance = validation['criteria']['absolute_AJ_au']

    def run(drive, feedback):
        binding = bind_external(key=solver['material_id'], identity='synthetic-fixture',
                                backend_identity=solver['adapter'], worker_factory=lambda point_id: MockWorker(solver))
        state = binding.backend.create_state(binding.provider.prepare(None), point['point_id'], solver['dt_au'], None)
        a = [np.zeros(3)]
        j = [np.asarray(state.initial_current)]
        try:
            for index in range(1, solver['steps']+1):
                correction = feedback * j[-1] if index > 1 or field['uses_J0'] else 0.
                a.append(drive[index]-correction)
                j.append(np.asarray(state.step(a[-1])))
            if state.accepted_step != solver['steps']:
                raise ValueError('incomplete mock exchange')
            return np.asarray(a), np.asarray(j)
        finally:
            state.close()

    _, zero = run(np.zeros_like(incident), 0.)
    _, full = run(incident, 0.)
    _, half = run(incident/2, 0.)
    _, minus = run(-incident, 0.)
    a, j = run(incident, field['feedback_coefficient'])
    expected = incident.copy()
    for index in range(2, len(expected)):
        expected[index] -= field['feedback_coefficient']*coefficient*expected[index-1]
    prescribed = float(np.max(np.abs(full-coefficient*incident)))
    weak = max(float(np.max(np.abs(full-2*half))),float(np.max(np.abs(full+minus))))
    feedback_error = max(float(np.max(np.abs(a-expected))),
                         float(np.max(np.abs(j-coefficient*expected))))
    if np.array_equal(a, incident):
        raise ValueError('mock feedback did not affect the accepted field')
    metrics = {'zero_max': float(np.max(np.abs(zero))), 'weak_max_error': weak,
               'prescribed_max_error': prescribed, 'feedback_max_error': feedback_error}
    if max(metrics.values()) > tolerance:
        raise ValueError('mock acceptance tolerance exceeded')
    return {'schema':'salmonpy.external-sample-report/1','basis':'synthetic algebraic response',
            'calculation_started':False,'accepted_intervals':solver['steps'],
            'stages':{'official_regression':'inapplicable','ground_state':'inapplicable',
                      'zero_field':'mock_passed','weak_field':'mock_passed','prescribed_live':'mock_passed',
                      'bidirectional':'mock_passed','energy':'inapplicable'}, 'metrics':metrics,
            'A_over_c_au':a.tolist(),'J_charge_au':j.tolist(),'prescribed_J_charge_au':full.tolist()}


def main(argv=None):
    from salmonpy.config import _configure_cli_streams
    _configure_cli_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--write-inputs', type=Path, help='create a new directory with three JSON templates')
    parser.add_argument('--inputs', type=Path, help='directory of edited sample JSONs')
    parser.add_argument('--archive', type=Path, help='existing archive root for saved or bound mock mode')
    parser.add_argument('--output', type=Path, help='new report JSON; default prints report')
    action.add_argument('--mock-harness', type=Path, help='new offline synthetic study with pinned GS/runtime and harness reports')
    args = parser.parse_args(argv)
    documents = load_inputs(args.inputs)
    if args.write_inputs:
        export_inputs(documents, args.write_inputs)
        return 0
    solver, validation, point = validate_inputs(documents)
    if args.mock_harness:
        if args.archive or solver['mode'] != 'mock':
            parser.error('--mock-harness requires mock inputs and no archive')
        from ..research_external import mock_harness
        report = mock_harness(args.mock_harness, documents)
    elif solver['mode'] == 'mock':
        if bool(args.archive) != bool(solver.get('records')):
            parser.error('bound mock records require --archive; unbound mock inputs do not use an archive')
        inventory = None
        if args.archive:
            from ..research_external import verify_records
            inventory = verify_records(args.archive, solver)
        report = mock_report(solver, validation, point)
        if inventory is not None:
            report['external_records'] = inventory
    else:
        if not args.archive:
            parser.error('saved mode requires --archive')
        from .exciting_si_sample import saved_report
        report = saved_report(solver, validation, point, args.archive.resolve(strict=True))
    text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(text)
    else:
        print(text, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
