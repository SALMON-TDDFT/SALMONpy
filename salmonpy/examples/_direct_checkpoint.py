"""Direct driver checkpoints with explicit layout migration."""
from copy import copy
from hashlib import sha256
import json

import numpy as np

from salmonpy import _coupled_checkpoint as cp
from salmonpy.coupled import CoupledStepper
from salmonpy.errors import InputError
from ._field_history import _ScheduledSave


class RepartitionStepper(CoupledStepper):
    """One field step per response. No extrapolation or preceding J."""
    field_steps = 1

    def __init__(self, response, field):
        super().__init__(response, field)
        self._initial_E = None if field is None else self._sample(field.E)
        self._previous_J = None

    def export_history(self):
        rows = getattr(self.field, 'current_rows', None)
        return dict(schema='salmonpy.single-step-history/1', step=self.step_index,
                    field_owner=self.field is not None,
                    current_rows=None if rows is None else rows.tolist(),
                    J_accepted=None if self.field is None else self.J.tolist(),
                    initial_E=None if self.field is None else self._initial_E.tolist(),
                    J_preceding=None)

    def _prepare_history(self, saved, *, response_step, field_step=None):
        expected = self.export_history()
        n = saved['step']
        if (type(n) is not int or n < 0 or n != response_step or
                any(saved[key] != expected[key] for key in
                    ('schema', 'field_owner', 'current_rows', 'J_preceding'))):
            raise InputError('invalid single-step checkpoint history')
        if self.field is None:
            if saved['J_accepted'] is not None or saved['initial_E'] is not None:
                raise InputError('unexpected field history on material rank')
            return n, None, None, None
        if field_step != n:
            raise InputError('field and response clocks differ')

        def vector(key):
            value = np.asarray(saved[key], dtype=float)
            rows = self.current_rows
            if rows is not None and value.shape != self.J.shape:
                if value.shape == (len(self.response.context.plan.point_ids), 3):
                    value = value[rows]
                elif not len(rows) and value.shape == (0,):
                    value = value.reshape(0, 3)
            if value.shape != self.J.shape or not np.isfinite(value).all():
                raise InputError('invalid checkpoint vector ' + key)
            return value
        return n, vector('J_accepted'), None, vector('initial_E')


class DirectCheckpoints:
    def __init__(self, world, coupled, signature, repartition):
        self.world, self.coupled = world, coupled
        self.signature, self.repartition = signature, repartition

    def _signature(self, saving):
        if not self.repartition:
            return self.signature
        # The distributed signature binds field input, point identities and
        # decompositions separately. Keep driver assets in its invariant part.
        fixed = {k: v for k, v in self.signature.items() if k not in (
            'assembly', 'input', 'field_grid', 'tddft_ranks', 'hse_ranks',
            'material_grouping', 'standard_material_inputs')}
        if 'standard_material_inputs' in self.signature:
            fixed['standard_material_inputs'] = {
                name: {k: v for k, v in spec.items() if k != 'decomposition'}
                for name, spec in self.signature['standard_material_inputs'].items()}
        digest = sha256(json.dumps(fixed, sort_keys=True, allow_nan=False).encode()).hexdigest()
        view = copy(self.coupled)
        view._timing = dict(view._timing, driver_sha256=digest)
        return cp.subcycled_signature(self.world, view, saving=saving, local_repartition=not saving)

    def restore(self, path, *, before=None):
        return cp.checkpoint(self.world, self.coupled, path, self._signature(False),
                             restore=True, protected=True, repartition=self.repartition, restore_before=before)

    def save(self, path, frames):
        return cp.checkpoint(self.world, self.coupled, path, self._signature(True),
                             frames=frames, repartition=self.repartition)

    def scheduled(self, output, history):
        return _ScheduledSave(self.world, self.coupled, output, self._signature(True), history,
                              repartition=self.repartition)
