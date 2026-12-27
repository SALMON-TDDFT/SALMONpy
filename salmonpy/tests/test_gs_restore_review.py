import unittest
from types import SimpleNamespace
from salmonpy.examples.gs_restore_review import review_restore


class RestoreReviewTests(unittest.TestCase):
    def test_collective_review(self):
        ref = dict(energy_hartree=-31.771116671050443, residual=1e-9, tolerance=1e-8,
                   iterations=45, converged=True, atoms=8, bands=16)

        def check(comm, **changes):
            state = SimpleNamespace(info=SimpleNamespace(**dict(ref, **changes)),
                                    scf_status={'executed_iterations': 0})
            return review_restore(comm, state, ref, energy_atol_ha=1e-12, residual_atol=1e-14)

        local = SimpleNamespace(rank=2, allgather=lambda row: [row])
        report = check(local, energy_hartree=-31.771116671050436)
        self.assertTrue(report['ok'])
        self.assertGreater(report['ranks'][0]['differences']['energy_hartree'], 0)
        for bad in (dict(residual=float('nan')), dict(energy_hartree=float('inf')),
                    dict(tolerance=1.000001e-8), dict(converged=1), dict(iterations=46),
                    dict(energy_hartree=-31.7), dict(residual=2e-9)):
            self.assertFalse(check(local, **bad)['ok'])
            remote = check(local, **bad)['ranks'][0]
            comm = SimpleNamespace(rank=0, allgather=lambda row: [row, remote])
            self.assertFalse(check(comm)['ok'])

    def test_criteria_and_local_failure(self):
        ref = dict(energy_hartree=-1., residual=0., tolerance=1e-8,
                   iterations=1, converged=True, atoms=1, bands=1)
        state = SimpleNamespace(info=SimpleNamespace(**ref), scf_status={'executed_iterations': 0})
        for change in (dict(criteria='different'), dict(errors=['local error'])):
            comm = SimpleNamespace(rank=0, allgather=lambda row: [row, dict(row, rank=1, **change)])
            report = review_restore(comm, state, ref, energy_atol_ha=0, residual_atol=0)
            self.assertFalse(report['ok'])
            self.assertEqual(report['criteria_agree'], 'criteria' not in change)
