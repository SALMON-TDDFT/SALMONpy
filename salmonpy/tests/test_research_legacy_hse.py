"""Read-only legacy GS/2 conversion checks, without MPI or a solver."""
import hashlib
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from salmonpy import research_gs
from salmonpy.errors import InputError
from salmonpy.examples._tddft_materials import MaterialInput
from salmonpy.gs_archive import save_ground_state


class LegacyHseTests(unittest.TestCase):
    def test_restart_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pp = root / 'pseudo.dat'
            pp.write_bytes(b'synthetic')
            waves = np.arange(96, dtype=float).reshape(2, 2, 2, 3, 4).astype(complex)
            waves.imag = -waves.real
            occ = np.full((2, 2), 2.)
            save_ground_state(root / 'gs', wavefunctions=waves, density=np.ones((2, 3, 4)),
                              eigenvalues=np.zeros((2, 2)), occupations=occ,
                              kpoints=[[-.25, 0, 0], [.25, 0, 0]], weights=[.5, .5],
                              cell_bohr=np.eye(3)*8, fractional_positions=[[0, 0, 0]],
                              atomic_numbers=[14], electrons=4., energy_hartree=-1., xc='hse06',
                              pseudopotentials=[dict(atomic_number=14, filename=pp.name,
                                  sha256=hashlib.sha256(pp.read_bytes()).hexdigest(), source='test')],
                              provenance=dict(schema='salmonpy.retained-gs-export/1',
                                  material_id='test', converged=True, iterations=2, state_identity='mock',
                                  target_sha256='a'*64, density_source='reconstructed_from_native_orbitals',
                                  local_channels=[dict(atomic_number=14, local_channel=2)]))
            groups = dict(system="yn_periodic='y',al=8,8,8,natom=1,nelem=1,nstate=2,nelec=4",
                          control="directory_read_data='data_for_restart/'",
                          pseudo="izatom(1)=14,lloc_ps(1)=2,file_pseudo(1)='pseudo.dat'",
                          rgrid='num_rgrid=4,3,2', kgrid='num_kgrid=2,1,1',
                          atomic_red_coor="'Si' 0 0 0 1")
            def check(material='test', **changes):
                return research_gs._legacy_hse_restart(dict(directory=root / 'gs'), MaterialInput(root),
                                                       dict(groups, **changes), material)['artifacts']

            with patch('salmonpy._hse_assets.preflight'):
                out = check()
                for name, payload in [('wfn', waves.tobytes()), ('occupation', struct.pack('=i4di', 32, 2, 2, 2, 2, 32)),
                                      ('info', b''.join(struct.pack('=iii', 4, n, 4) for n in (2, 2, 0, 1, 0)))]:
                    self.assertEqual(out['restart/' + name + '.bin'],
                                     dict(size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
                for changes in [dict(material='wrong'), dict(kgrid='num_kgrid=1,2,1'),
                                dict(atomic_red_coor="'Si' .1 0 0 1"), dict(rgrid='num_rgrid=2,3,4'),
                                dict(pseudo=groups['pseudo'].replace('=2,', '=1,'))]:
                    with self.subTest(changes=changes), self.assertRaises(InputError):
                        check(**changes)
                pp.write_bytes(b'changed')
                with self.assertRaises(InputError):
                    check()
