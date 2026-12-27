"""Offline, licensed source integrity and reusable material records."""
import unittest
import numpy as np

class OpticalMaterialsTests(unittest.TestCase):
    def test_adopted_gaas_cp171_without_source_table(self):
        from salmonpy.optical_materials import list_materials, load_material, wavelength_to_frequency

        material_id = 'gaas-room-temperature-cp171'
        name = 'cp171-gaas-800-1030nm'
        row = next(row for row in list_materials() if row['id'] == material_id)
        self.assertEqual(row['usage']['fdtd']['validated_wavelength_nm'], [800, 1030])
        material = load_material(material_id)
        self.assertEqual(material.nk.shape, (0, 2))
        with self.assertRaisesRegex(ValueError, 'no tabulated optical source'):
            _ = material.source_path
        with self.assertRaisesRegex(ValueError, 'no tabulated optical source'):
            _ = material.epsilon
        model, report = material.model()
        self.assertEqual(model.config, material.cp_model(name)[0].config)
        self.assertEqual(len(model.config.terms), 171)
        omega, _ = wavelength_to_frequency([1.03, 1.0, 0.8])
        self.assertEqual(model.config.valid_frequency_range, (omega[0], omega[2]))
        self.assertTrue(np.all(model.permittivity(omega).imag >= 0))
        validation = report['fdtd_validation']
        self.assertEqual(validation['film_thickness_nm'], 100)
        self.assertEqual(validation['observation_windows_fs'], [160, 240])
        self.assertAlmostEqual(validation['power_at_1000_nm_percent']['TMM'][2], 0.00581026167)

    def test_adopted_gaas_cp258_broadband(self):
        from salmonpy.optical_materials import list_materials, load_material

        material_id = 'gaas-room-temperature-cp258'
        row = next(row for row in list_materials() if row['id'] == material_id)
        self.assertEqual(row['usage']['fdtd']['validated_wavelength_nm'], [200, 1700])
        material = load_material(material_id)
        model, report = material.cp_model('cp258-gaas-200-1700nm')
        self.assertEqual(material.model()[0].config, model.config)
        self.assertEqual(len(model.config.terms), 258)
        self.assertTrue(report['passive'])
        validation = report['fdtd_validation']
        self.assertEqual(validation['film_thickness_nm'], 100)
        self.assertEqual(validation['surroundings'], 'vacuum on both sides')
        self.assertEqual(validation['observation_windows_fs'], [240, 360])
        self.assertEqual(validation['mpi_grid'], [4, 1, 1])
        self.assertEqual(set(validation['weak_absorption_percent_at_nm']), {'1310', '1550', '1700'})
        self.assertLess(validation['weak_absorption_percent_at_nm']['1700']['uniform_360fs'], 0)
        self.assertIn('unresolved', report['weak_absorption_advisory'])

    def test_adopted_tin_cp5_from_beliaev_sputtered_film(self):
        from salmonpy.optical_materials import load_material, wavelength_to_frequency

        material = load_material('tin-beliaev-sputtering-2023')
        model, report = material.cp_model('cp5-tin-beliaev-sputtering-2023')
        self.assertEqual(material.model()[0].config, model.config)
        self.assertEqual(len(model.config.terms), 5)
        self.assertEqual(sum(term.resonance == 0 for term in model.config.terms), 1)
        self.assertTrue(model.passivity()['passive'])
        omega, _ = wavelength_to_frequency([0.49305882190049357])
        self.assertAlmostEqual(model.permittivity(omega)[0].real, 0.)
        self.assertEqual(material.metadata['usage']['fdtd']['validated_wavelength_nm'], [211.4, 1688.16])
        validation = report['fdtd_validation']
        self.assertEqual(validation['film_thickness_nm'], 50)
        self.assertEqual(validation['observation_windows_fs'], [120, 180])
        self.assertEqual(validation['mpi_grid'], [4, 1, 1])
        self.assertAlmostEqual(validation['power_at_493_nm_percent']['TMM'][2], 55.7056563)

    def test_adopted_chromium_shortband_ld9(self):
        from salmonpy.optical_materials import load_material, wavelength_to_frequency

        material = load_material('cr-johnson-1974')
        model, report = material.model()
        self.assertEqual(model.config, material.model(poles=9)[0].config)
        self.assertEqual(len(model.config.strength), 9)
        self.assertEqual(model.config.resonance.count(0.), 1)
        omega, _ = wavelength_to_frequency([1., .2])
        np.testing.assert_array_equal(model.config.valid_frequency_range, omega)
        self.assertEqual(material.metadata['usage']['fdtd']['validated_wavelength_nm'], [200, 1000])
        self.assertAlmostEqual(report['maximum_absorptance_error_vs_source_pp'], 2.34922031)
        validation = report['fdtd_validation']
        self.assertEqual(validation['film_thickness_nm'], 30)
        self.assertEqual(validation['observation_windows_fs'], [120, 180])
        self.assertEqual(validation['mpi_grid'], [4, 1, 1])
        self.assertAlmostEqual(validation['power_at_1000_nm_percent']['uniform_180fs'][2], 42.12649723)

    def test_adopted_ti_models_have_separate_frequency_bands(self):
        from salmonpy.optical_materials import load_material, wavelength_to_frequency

        cases = (
            ('ti-johnson-1974-shortband-ld5', (200, 800), [205, 780], 5, 7, 0.5291383931578741, 0.13759801),
            ('ti-johnson-1974-longband-ld3', (800, 1700), [820, 1650], 3, 2, 0.580076272619906, 0.01440950),
        )
        for material_id, band, verified_band, poles, holdout_points, max_error, graded_error in cases:
            with self.subTest(material_id=material_id):
                material = load_material(material_id)
                model, report = material.model()
                self.assertEqual(len(model.config.strength), poles)
                self.assertEqual(tuple(material.metadata['usage']['calibration_wavelength_nm']), band)
                omega, _ = wavelength_to_frequency(np.asarray(band[::-1]) / 1000)
                np.testing.assert_array_equal(model.config.valid_frequency_range, omega)
                validation = report['holdout_validation']
                self.assertEqual(validation['points'], holdout_points)
                self.assertEqual(validation['film_thickness_nm'], 30)
                self.assertAlmostEqual(validation['film_RTA_max_abs_error_pp']['A'], max_error)
                limits = material.metadata['usage']['fdtd']
                self.assertEqual(limits['validated_wavelength_nm'], verified_band)
                self.assertEqual(material.metadata['quality'], 'user_adopted_ld_for_fdtd')
                evidence = report['fdtd_validation']
                self.assertEqual(evidence['wavelength_nm'], verified_band)
                self.assertEqual(evidence['observation_windows_fs'], [120, 180])
                self.assertEqual(set(evidence['meshes']), {'uniform', 'region'})
                self.assertAlmostEqual(
                    evidence['meshes']['region']['error_vs_transfer_matrix_by_window_fs']['180']['A']['max_abs_pp'],
                    graded_error,
                )
                for mesh in evidence['meshes'].values():
                    self.assertEqual(set(mesh['error_vs_transfer_matrix_by_window_fs']), {'120', '180'})
                    self.assertEqual(set(mesh['error_vs_transfer_matrix_by_window_fs']['120']), set('RTA'))
                    self.assertEqual(set(mesh['change_120_to_180_fs']), set('RTA'))
                self.assertIn('single causal material model', limits['constraints'])

    def test_adopted_nickel_and_platinum_ld5_have_broadband_fdtd_evidence(self):
        from salmonpy.optical_materials import load_material, wavelength_to_frequency

        cases = (
            ('ni-johnson-1974', 1, 0.11753327618134746, 4.719553364784801e-06),
            ('pt-tselin-2024', 2, 0.15572015787327365, 5.134982983268088e-06),
        )
        omega, _ = wavelength_to_frequency([1.7, 0.2])
        for material_id, drude_terms, graded_a_error, uniform_a_change in cases:
            with self.subTest(material_id=material_id):
                material = load_material(material_id)
                model, report = material.model()
                self.assertEqual(len(model.config.strength), 5)
                self.assertEqual(model.config.resonance.count(0.), drude_terms)
                np.testing.assert_array_equal(model.config.valid_frequency_range, omega)
                self.assertEqual(material.metadata['usage']['fdtd']['validated_wavelength_nm'], [200, 1700])
                evidence = report['fdtd_validation']
                self.assertEqual(evidence['film_thickness_nm'], 30)
                self.assertEqual(evidence['observation_windows_fs'], [120, 180])
                self.assertEqual(evidence['time_step_fs'], 0.0024)
                self.assertAlmostEqual(
                    evidence['meshes']['region']['error_vs_transfer_matrix_by_window_fs']['180']['A']['max_abs_pp'],
                    graded_a_error,
                )
                self.assertAlmostEqual(
                    evidence['meshes']['uniform']['change_120_to_180_fs']['A']['max_abs_pp'],
                    uniform_a_change,
                    places=12,
                )
                if material_id.startswith('ni-'):
                    check = evidence['ni_cfl_check']
                    self.assertEqual(check['rejected_time_step_as'], 3.750)
                    self.assertEqual(check['verified_time_step_as'], 2.400)
                    self.assertEqual(set(check['by_mesh']), {'uniform', 'region'})
                    for mesh in check['by_mesh'].values():
                        self.assertAlmostEqual(mesh['ni_cfl_fs'], 0.0027606442996540082)
                        self.assertEqual(mesh['time_steps_advanced'], 0)

    def test_hbn_catalog_tensor(self):
        import shutil
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from salmonpy import optical_materials as api

        row=next(row for row in api.list_materials() if row['id']=='hbn-grudinin-2023')
        data=api.load_material(row['id'])
        self.assertIsInstance(data,api.OpticalTensorMaterial)
        self.assertEqual(data.refractive_index.shape,(1451,3))
        self.assertFalse(data.refractive_index.flags.writeable)
        np.testing.assert_array_equal(data.refractive_index[:,0],data.refractive_index[:,1])
        model,report=data.model(poles=1)
        self.assertEqual(report['poles_per_axis'],1)
        self.assertEqual(model.config.representation,'diagonal')
        self.assertEqual(model.config.damping,(0.,0.))
        response=model.permittivity_tensor(data.omega)
        np.testing.assert_array_equal(response.imag,0.)
        np.testing.assert_array_equal(response[:,0,0],response[:,1,1])
        self.assertTrue(np.all(response[:,0,0].real>response[:,2,2].real))
        with self.assertRaisesRegex(ValueError,'pole count'):
            data.model(poles=2)
        with TemporaryDirectory() as tmp:
            copied=Path(tmp)/'optical_data'
            shutil.copytree(api._root(),copied)
            path=copied/row['tensor_sources']['extraordinary']['raw_file']
            path.write_bytes(path.read_bytes()+b'corrupt')
            with patch.object(api,'_root',return_value=copied):
                with self.assertRaisesRegex(ValueError,'checksum'):
                    api.load_material(row['id'])

    def test_mgf2_catalog_tensor(self):
        from salmonpy.optical_materials import list_materials, load_material

        material = load_material('mgf2-dodge-1984')
        model, report = material.model(poles=3)
        self.assertEqual(len(model.config.resonance), 6)
        self.assertEqual(model.config.damping, (0.,) * 6)
        self.assertEqual(report['poles_per_axis'], 3)
        self.assertEqual(material.refractive_index.shape, (1501, 3))
        epsilon = model.permittivity_tensor(material.omega)
        np.testing.assert_allclose(
            np.diagonal(epsilon.real, axis1=-2, axis2=-1), material.refractive_index**2,
            rtol=0, atol=2e-15,
        )
        np.testing.assert_array_equal(epsilon.imag, 0)
        self.assertEqual(report['fdtd_validation']['film_thickness_nm'], 500)
        self.assertEqual(report['fdtd_validation']['observation_windows_fs'], [56.0, 72.0])
        row = next(row for row in list_materials() if row['id'] == 'mgf2-dodge-1984')
        self.assertEqual(row['usage']['fdtd']['validated_wavelength_nm'], [200, 1700])

    def test_gap_bulk_three_component_frequency_reference(self):
        from salmonpy.errors import InputError
        from salmonpy.optical_materials import load_material, wavelength_to_frequency

        material = load_material('gap-bulk-three-component')
        response, report = material.model()
        omega, _ = wavelength_to_frequency([0.2, 0.45, 0.55, 1.7])
        epsilon = response.permittivity(omega)
        self.assertTrue(np.all(epsilon.imag >= 0.))
        self.assertAlmostEqual(epsilon[1].imag, 0.4817997162, places=8)
        self.assertAlmostEqual(np.sqrt(epsilon[2]).imag, 5.089332733e-5, places=12)
        np.testing.assert_array_equal(
            response.permittivity_tensor(omega), epsilon[:, None, None] * np.eye(3),
        )
        self.assertEqual(report['fit_samples'], 67)
        with self.assertRaisesRegex(InputError, 'outside.*calibration'):
            response.permittivity(wavelength_to_frequency([1.701])[0])

    def test_gap_bulk_cp243_fdtd_reference(self):
        from salmonpy.errors import InputError
        from salmonpy.examples.optical_materials import usage
        from salmonpy.optical_materials import load_material, wavelength_to_frequency

        material = load_material('gap-bulk-three-component')
        model, report = material.fdtd_cp_model('isotropic')
        self.assertEqual(report['name'], 'CP243')
        self.assertEqual(len(model.config.terms), 243)
        self.assertTrue(model.passivity()['passive'])
        omega, _ = wavelength_to_frequency([1.7, 0.2])
        np.testing.assert_allclose(model.config.valid_frequency_range, omega, rtol=1e-12)
        omega, _ = wavelength_to_frequency([0.55])
        self.assertAlmostEqual(np.sqrt(model.permittivity(omega)[0]).imag, 5.511140390e-5, places=12)
        validation = report['validation']
        self.assertEqual(validation['observation_windows_fs'], [240, 360])
        self.assertEqual(validation['x_cell_widths_nm'], [2.5, 1.25])
        self.assertEqual(validation['wavelength_nm_of_max_fine_fdtd_minus_frequency_reference_TMM'][0],
                         399.)
        guidance = usage(material.metadata)
        self.assertEqual(guidance['fdtd_loader'], 'material.fdtd_cp_model(axis)')
        self.assertEqual(guidance['fdtd_verified_wavelength_nm'], [200, 1700])
        shg = material.metadata['nonlinear_optics']['shg_d14_1313_nm']
        self.assertEqual((shg['abs_d14_pm_per_v'], shg['fundamental_nm'], shg['second_harmonic_nm']),
                         (36.8, 1313., 656.5))
        self.assertEqual(shg['orientation']['signed_d_zyy_pm_per_v'], -36.8)
        self.assertEqual(shg['coefficient_source']['doi'], 'https://doi.org/10.1364/JOSAB.14.002268')
        shg_validation = shg['fdtd_validation']
        self.assertEqual(shg_validation['observation_windows_fs'], [[84., 108.], [108., 132.]])
        self.assertEqual(shg_validation['harmonic_high_over_low_by_grid'], {'2.5': 16., '5.0': 16.})
        self.assertEqual(shg_validation['polarization_control']['output_W_cm2_by_window'], [0., 0.])
        self.assertAlmostEqual(
            shg_validation['output_W_cm2_by_grid_at_later_window']['2.5']['high']['harmonic_W_cm2'],
            5.20944765, places=7,
        )
        with self.assertRaisesRegex(InputError, 'axis must be one of'):
            material.fdtd_cp_model('ordinary')

    def test_gap_difference_frequency_metadata(self):
        from salmonpy.optical_materials import load_material, wavelength_to_frequency

        material = load_material('gap-bulk-three-component')
        dfg = material.metadata['nonlinear_optics']['dfg_d14_800_1550_nm']
        pumps = np.asarray(dfg['pump_wavelengths_nm'])
        np.testing.assert_array_equal(pumps, [800., 1550.])
        self.assertAlmostEqual(dfg['difference_frequency_wavelength_nm'],
                               1. / (1. / pumps[0] - 1. / pumps[1]), places=10)

        scaling = dfg['coefficient_source_and_scaling']
        self.assertEqual(scaling['external_source']['doi'], 'https://doi.org/10.1364/JOSAB.14.002268')
        reference, _ = material.model()
        omega, _ = wavelength_to_frequency(np.asarray(scaling['target_wavelengths_nm']) / 1000)
        target = np.prod(reference.permittivity(omega).real - 1.)
        baseline, alternate = (scaling[key] for key in ('baseline_anchor', 'sensitivity_anchor'))
        for anchor in (baseline, alternate):
            omega, _ = wavelength_to_frequency(np.asarray(anchor['wavelengths_nm']) / 1000)
            susceptibility = np.prod(reference.permittivity(omega).real - 1.)
            self.assertAlmostEqual(anchor['scaled_abs_d14_pm_per_v'],
                                   anchor['measured_abs_d14_pm_per_v'] * target / susceptibility,
                                   places=10)
        expected = (alternate['scaled_abs_d14_pm_per_v'] / baseline['scaled_abs_d14_pm_per_v'])**2
        self.assertAlmostEqual(scaling['alternate_to_baseline_output_ratio_at_equal_pumps'], expected)
        self.assertEqual(dfg['orientation']['signed_d_zyy_pm_per_v'],
                         -baseline['scaled_abs_d14_pm_per_v'])

        validation = dfg['fdtd_validation']
        self.assertEqual(validation['propagation_spacing_nm'], [2.5, 5.])
        self.assertEqual(validation['observation_windows_fs'], [[84., 132.], [132., 180.]])
        self.assertEqual(len(validation['cases']), 8)
        self.assertAlmostEqual(validation['one_pump_raised_over_fine_baseline']['800_nm'], 3.99905,
                               places=5)
        self.assertAlmostEqual(validation['one_pump_raised_over_fine_baseline']['1550_nm'], 4.00048,
                               places=5)
        self.assertLess(validation['controls']['1550_nm_only']['output_W_cm2_by_window'][-1], 1e-16)
        self.assertEqual(validation['controls']['001_polarization']['output_W_cm2_by_window'], [0., 0.])

    def test_ln_frequency_tensors_and_band_limits(self):
        from salmonpy.errors import InputError
        from salmonpy.optical_materials import load_material, wavelength_to_frequency

        omega, _ = wavelength_to_frequency([0.4, 1.55, 1.7])
        outside, _ = wavelength_to_frequency([0.399, 1.701])
        for material_id, indices in (
            ('linbo3-zelmon-1997', [2.2111110087, 2.1375600032]),
            ('linbo3-kovalevich-2016-xcut', [2.197700592, 2.143841164]),
        ):
            with self.subTest(material_id=material_id):
                material = load_material(material_id)
                model, report = material.model()
                epsilon = model.permittivity_tensor(omega)
                self.assertEqual(epsilon.shape, (3, 3, 3))
                n_o, n_e = indices
                np.testing.assert_allclose(epsilon[1], np.diag([n_o**2, n_o**2, n_e**2]),
                                           rtol=0, atol=3e-6)
                np.testing.assert_array_equal(epsilon.imag, 0)
                self.assertEqual(material.metadata['tensor_axes'], ['x', 'y', 'z'])
                shg = material.metadata['nonlinear_optics']['type0_shg_d33']
                self.assertEqual((shg['abs_d33_pm_per_v'], shg['fundamental_nm'],
                                  shg['second_harmonic_nm']), (25.2, 1064, 532))
                self.assertAlmostEqual(report['birefringence_comparison_1550_nm']['film_minus_bulk'],
                                       0.01969175, places=6)
                for w in outside:
                    with self.assertRaisesRegex(InputError, 'outside.*calibration'):
                        model.permittivity_tensor(w)
                with self.assertRaisesRegex(InputError, 'no stored FDTD'):
                    material.fdtd_cp_model('ordinary')

    def test_ln_fdtd_tensor_matches_reference_and_exports_assets(self):
        from salmonpy.errors import InputError
        from salmonpy.fdtd import Boundaries, FDTD, PlaneWave
        from salmonpy.fields import AcosPulse
        from salmonpy.geometry import Geometry, Grid, Shape
        from salmonpy.optical_materials import load_material, wavelength_to_frequency

        omega, _ = wavelength_to_frequency(np.linspace(0.4, 1.7, 1301))
        geometry = Geometry(Grid((4, 4, 32), (10., 10., 10.)), (Shape('box', (40., 40., 60.)),))
        source = PlaneWave(AcosPulse(omega=omega[750], duration=300., amplitude=0.01,
                                     polarization=(0., 1., 0.)), 2, -100.)
        for material_id, poles, drude in (
            ('linbo3-zelmon-1997', 6, 0),
            ('linbo3-kovalevich-2016-xcut', 3, 1),
        ):
            material = load_material(material_id)
            reference, _ = material.model()
            crystal = reference.permittivity_tensor(omega)
            for axis, asset in (
                ((0., 1., 0.), 'salmonpy-ld-diagonal.dat'),
                ((0., 0.6, 0.8), 'salmonpy-ld-tensor.dat'),
            ):
                with self.subTest(material_id=material_id, axis=axis):
                    model, report = material.fdtd_ld_model(optic_axis=axis)
                    expected = (
                        crystal[:, 0, 0, None, None] * np.eye(3)
                        + (crystal[:, 2, 2] - crystal[:, 0, 0])[:, None, None] * np.outer(axis, axis)
                    )
                    epsilon = model.permittivity_tensor(omega)
                    np.testing.assert_allclose(epsilon, expected, rtol=0., atol=2e-14)
                    np.testing.assert_array_equal(epsilon.imag, 0.)
                    self.assertEqual(model.config.valid_frequency_range, (omega[-1], omega[0]))
                    self.assertEqual(report['tensor_poles'], poles)
                    self.assertEqual(model.config.resonance.count(0.), drude)
                    self.assertEqual(model.config.damping, (0.,) * poles)
                    self.assertGreaterEqual(np.linalg.eigvalsh(model.config.strength).min(), -1e-15)
                    with self.assertWarnsRegex(RuntimeWarning, 'finite-pulse spectral tails'):
                        calculation = FDTD(
                            geometry, materials=(model,), dt=0.01, steps=12,
                            boundaries=Boundaries(('periodic',) * 6), source=source,
                        )
                    self.assertIn(asset, calculation.input_assets())
                    self.assertIn("'ld-diagonal'" if axis[2] == 0. else "'ld-tensor'",
                                  calculation.input_text())
            with self.assertRaisesRegex(InputError, 'unit vector'):
                material.fdtd_ld_model(optic_axis=(0., 0., 0.))
        with self.assertRaisesRegex(InputError, 'no stored FDTD Lorentz-Drude'):
            load_material('aln-feneberg-2013').fdtd_ld_model()

    def test_usage_command_lists_every_entry_without_loading_models(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import json
        from unittest.mock import patch
        from salmonpy.examples import optical_materials as cli
        from salmonpy.optical_materials import list_materials

        rows = list_materials()
        with patch.object(cli, 'load_material', side_effect=AssertionError('unexpected model load')):
            with patch('sys.argv', ['optical_materials', '--usage']), redirect_stdout(StringIO()) as out:
                cli.main()
            summaries = json.loads(out.getvalue())
            self.assertEqual([r['material_id'] for r in summaries], [r['id'] for r in rows])
            self.assertTrue(all(r['fit_wavelength_nm'] for r in summaries))
            for summary in summaries:
                if summary['material_id'].startswith('linbo3-'):
                    self.assertEqual(summary['fdtd_loader'], 'material.fdtd_ld_model(optic_axis=...)')
                    self.assertEqual(summary['fit_wavelength_nm'], [400, 1700])
                    self.assertEqual(summary['fdtd_verified_wavelength_nm'], [400, 1700])
            with patch('sys.argv', ['optical_materials', '--material', 'aln-feneberg-2013', '--usage']):
                with redirect_stdout(StringIO()) as out:
                    cli.main()
            info = json.loads(out.getvalue())['usage']
            self.assertEqual(info['fit_wavelength_nm'], [200, 1700])
            self.assertEqual(info['fdtd_loader'], 'material.fdtd_cp_model(axis)')
            self.assertIsNone(info['fdtd_verified_wavelength_nm'])

    def test_sources_catalog_and_models(self):
        from salmonpy.optical_materials import list_materials, load_material
        from unittest.mock import patch
        with patch('urllib.request.urlopen',side_effect=AssertionError('network on listing')):
            items=tuple(row for row in list_materials() if 'raw_file' in row)
        self.assertEqual(
            {row['symbol'] for row in items},
            {'Au', 'Ag', 'Cu', 'Al', 'Si', 'SiO2', 'Al2O3', 'TiO2', 'Ta2O5', 'HfO2', 'SiN', 'ITO', 'TiN', 'Cr', 'W', 'Ti', 'Ni', 'Pt'},
        )
        for row in items:
            material=load_material(row['id'])
            self.assertEqual(material.metadata['license'],'CC0-1.0')
            self.assertEqual(len(material.metadata['source_sha256']),64)
            self.assertTrue(material.metadata['doi'].startswith('https://doi.org/'))
            self.assertTrue(np.all(np.diff(material.omega)>0))
            self.assertTrue(np.all(material.nk>=0))
            with self.assertRaises(ValueError):material.nk.setflags(write=True)
            model,report=material.model()
            self.assertGreater(model.config.epsilon_infinity,0)
            if material.metadata.get('recommended_response'):
                self.assertTrue(model.passivity()['passive'])
            else:
                self.assertTrue(all(x>=0 for x in (*model.config.strength,*model.config.resonance,*model.config.damping)))
            self.assertEqual(report['source_sha256'],material.metadata['source_sha256'])
            self.assertEqual(model.config.valid_frequency_range,tuple(report['valid_frequency_range']))
        with self.assertRaises(KeyError):load_material('unknown-material')
        # Corruption is checked on a private copy, never by editing original data.
        import tempfile,shutil
        from pathlib import Path
        from salmonpy import optical_materials as api
        with tempfile.TemporaryDirectory() as tmp:
            copied=Path(tmp)/'data';shutil.copytree(api._root(),copied)
            import json, hashlib, copy
            entry=items[0];raw=copied/entry['raw_file']
            original_raw = raw.read_bytes()
            raw.write_bytes(original_raw+b'corrupt')
            catalog_path = copied/'catalog.json'
            original_catalog = catalog_path.read_text(encoding='utf-8')
            catalog = json.loads(original_catalog)
            with patch.object(api,'_root',return_value=copied):
                with self.assertRaisesRegex(ValueError,'checksum'):load_material(entry['id'])
                raw.write_bytes(original_raw)
                for key, value in (('schema', 'unknown'), ('license', 'unknown'),
                                   ('license_sha256', '0'*64)):
                    changed = copy.deepcopy(catalog)
                    changed[key] = value
                    catalog_path.write_text(json.dumps(changed), encoding='utf-8')
                    with self.subTest(field=key), self.assertRaises(ValueError):
                        list_materials()
                catalog_path.write_text(original_catalog, encoding='utf-8')
                changed = copy.deepcopy(catalog)
                row = next(v for v in changed['materials'] if v['id'] == entry['id'])
                row['raw_file'] = '../outside.yml'
                catalog_path.write_text(json.dumps(changed), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'unsafe'):
                    load_material(entry['id'])
                for rows in ('0.5 1 0\n        0.6 nan 0',
                             '0.5 1 0\n        0.6 inf 0',
                             '0.6 1 0\n        0.5 1 0',
                             '0.5 1 0\n        0.6 -1 0'):
                    raw.write_text('DATA:\n  - type: tabulated nk\n    data: |\n        '+rows+'\n', encoding='utf-8')
                    changed = copy.deepcopy(catalog)
                    row = next(v for v in changed['materials'] if v['id'] == entry['id'])
                    row['source_sha256'] = hashlib.sha256(raw.read_bytes()).hexdigest()
                    catalog_path.write_text(json.dumps(changed), encoding='utf-8')
                    with patch.object(api, 'wavelength_to_frequency') as convert:
                        with self.assertRaises(ValueError):
                            load_material(entry['id'])
                        convert.assert_not_called()
                raw.write_bytes(original_raw)
                changed = copy.deepcopy(catalog)
                row = next(v for v in changed['materials'] if v['id'] == entry['id'])
                fit = next(v for v in row['fits'] if v['parameters'] is not None)
                fit['parameters_sha256'] = '0'*64
                catalog_path.write_text(json.dumps(changed), encoding='utf-8')
                material = load_material(entry['id'])
                with patch.object(api, 'LorentzDrude') as construct:
                    with self.assertRaisesRegex(ValueError, 'checksum'):
                        material.model(poles=fit['poles'])
                    construct.assert_not_called()
                catalog_path.write_text(original_catalog, encoding='utf-8')
                repaired = load_material(entry['id'])
                reference = next(v for v in items if v['id'] == entry['id'])
                self.assertEqual(repaired.metadata['source_sha256'], reference['source_sha256'])
                repaired_model, report = repaired.model()
                self.assertEqual(report['source_sha256'], reference['source_sha256'])
                self.assertGreater(repaired_model.config.epsilon_infinity, 0.)

    def test_wavelength_units_and_offline_import(self):
        from salmonpy.optical_materials import wavelength_to_frequency
        omega,energy=wavelength_to_frequency([1.0,.5])
        np.testing.assert_allclose(energy,[1.239841984,2.479683968],rtol=1e-8)
        np.testing.assert_allclose(omega,[.0455633525,.091126705],rtol=1e-8)
        with self.assertRaises(ValueError):wavelength_to_frequency([0.])


    def test_isotropic_tensor_layout_and_independence(self):
        from salmonpy.ld import LorentzDrude
        from salmonpy.optical_materials import load_material
        model=LorentzDrude(plasma_frequency=1.,strength=[.1],resonance=[.4],damping=[.03],epsilon_infinity=2.)
        omega=np.array([[.1,.2],[.25,.3]])
        tensor=model.permittivity_tensor(omega)
        self.assertEqual(tensor.shape,(2,2,3,3))
        scalar=model.permittivity(omega)
        for i in range(3):
            for j in range(3):
                np.testing.assert_array_equal(tensor[...,i,j],scalar if i==j else np.zeros_like(scalar))
        with self.assertRaises(ValueError):tensor.setflags(write=True)
        with self.assertRaises(ValueError):model.permittivity_tensor([float('nan')])
        with self.assertRaises(ValueError):model.permittivity_tensor([float('inf')])
        no_loss=LorentzDrude(plasma_frequency=1.,strength=[.1],resonance=[.4],damping=[0.])
        with self.assertRaises(ValueError):no_loss.permittivity_tensor([.4])
        source=load_material('sio2-rodriguez-2016')
        measured=source.epsilon_tensor
        self.assertEqual(measured.shape,(len(source.omega),3,3))
        self.assertEqual(source.metadata['tensor_representation'],'isotropic_diagonal_assumption')
        np.testing.assert_array_equal(measured[:,0,0],source.epsilon)
        with self.assertRaises(ValueError):measured.setflags(write=True)


CP_CANDIDATES={'au-johnson-1972':'drude+3cp-free-phase','cu-johnson-1972':'drude+3cp-free-phase',
               'ag-johnson-1972':'cp8-im_rel','si-aspnes-1983':'cp6-im_rel','tio2-siefke-2016':'tl2-cp4'}
# sha256 of repr(model.config) of .model(), captured before the CP candidates were added
DEFAULT_CONFIG_SHA256={
    'au-johnson-1972':'b17b5065f3b5e73783b5c8b4f7c5cfe1e33c17e611e5d9611f042513f4d5c9ec',
    'cu-johnson-1972':'62d6228da1c3ed10ba367b458aca4f62d50d9730f5bcf1d05bc0176ba711854c',
    'ag-johnson-1972':'773bd837b91f883a891d3ce4ec139de9434593253c64a31b576aac96fa57d948',
    'si-aspnes-1983':'eed403564168e99b201a08d922ba4d469a31215638343ce0523cfbdccc61784a',
    'tio2-siefke-2016':'fc6b8be6f71e16823ed252c2623e691fcc5e4c7c2f5e1c3d1f225415a4fff7bc'}


class CPCandidateTests(unittest.TestCase):
    def test_cp_candidates_load_and_match_record(self):
        from salmonpy.critical_point import CriticalPoint
        from salmonpy.optical_materials import load_material
        for mid,name in CP_CANDIDATES.items():
            with self.subTest(mid):
                material=load_material(mid)
                cp,report=material.cp_model(name)
                self.assertIsInstance(cp,CriticalPoint)
                self.assertEqual(report['name'],name)
                self.assertEqual(report['units'],'atomic_gaussian')
                lo, hi = cp.config.valid_frequency_range
                band = (material.omega >= lo - 1e-12) & (material.omega <= hi + 1e-12)
                eps=material.epsilon[band]
                model=cp.permittivity(material.omega[band])
                rms=float(np.linalg.norm(model-eps)/np.linalg.norm(eps))
                self.assertAlmostEqual(rms,report['rms'],delta=1e-6)
                self.assertTrue(report['passive'])
                self.assertGreaterEqual(cp.passivity()['min_imag'],-1e-12)
                self.assertEqual(len(report['provenance']['script_sha256']),64)
                self.assertEqual(len(report['provenance']['results_sha256']),64)
                self.assertIs(cp.config.valid_frequency_range is not None,True)
                self.assertEqual(material.cp_model(name)[1]['name'],name)

    def test_default_model_unchanged(self):
        import hashlib,warnings
        from salmonpy.optical_materials import load_material
        for mid,digest in DEFAULT_CONFIG_SHA256.items():
            if mid in ('tio2-siefke-2016', 'ag-johnson-1972', 'si-aspnes-1983'):
                continue
            with self.subTest(mid),warnings.catch_warnings():
                warnings.simplefilter('ignore')
                model,_=load_material(mid).model()
                self.assertEqual(hashlib.sha256(repr(model.config).encode()).hexdigest(),digest)

    def test_cp_summary_and_selection_errors(self):
        from salmonpy.errors import InputError
        from salmonpy.optical_materials import list_materials,load_material
        rows={r['id']:r for r in list_materials()}
        for mid,name in CP_CANDIDATES.items():
            self.assertIn(name, [c['name'] for c in rows[mid]['cp_fits']])
            self.assertEqual(len(rows[mid]['cp_fits']), 3 if mid in ('tio2-siefke-2016', 'ag-johnson-1972', 'si-aspnes-1983') else 2)
            self.assertIn('rms',rows[mid]['cp_fits'][0])
        self.assertEqual(rows['al-mcpeak-2015'].get('cp_fits',[]),[])
        with self.assertRaises(InputError):load_material('al-mcpeak-2015').cp_model()
        with self.assertRaises(InputError):load_material('au-johnson-1972').cp_model('nonexistent')
        with self.assertRaisesRegex(InputError, 'several critical-point candidates'):
            load_material('au-johnson-1972').cp_model()
        for mid in CP_CANDIDATES:
            material = load_material(mid)
            name = material.cp_fits[1]['name']
            fitted, report = material.cp_model(name)
            self.assertGreaterEqual(fitted.config.epsilon_infinity, 1.0)
            self.assertTrue(report['passive'])
            if mid == 'tio2-siefke-2016':
                self.assertIn('transparent-region', report['advisory'])

    def test_cp_checksum_mismatch_rejected(self):
        import dataclasses,json
        from salmonpy.errors import InputError
        from salmonpy.optical_materials import load_material
        material=load_material('au-johnson-1972')
        fits=json.loads(material._cp_fits_json)
        fits[0]['terms'][0]['a']*=1.001
        bad=dataclasses.replace(material,_cp_fits_json=json.dumps(fits))
        with self.assertRaises(InputError):bad.cp_model(fits[0]['name'])
        fits=json.loads(material._cp_fits_json)
        fits[0]['epsilon_infinity']+=0.01
        with self.assertRaises(InputError):dataclasses.replace(material,_cp_fits_json=json.dumps(fits)).cp_model(fits[0]['name'])


class WaveplateDiagnosticTests(unittest.TestCase):
    def test_native_phasor_and_stokes(self):
        from salmonpy.analysis import waveplate_diagnostic
        t=np.linspace(0.,20*np.pi,4001)
        field=np.column_stack((np.cos(t),np.sin(t),np.zeros_like(t)))
        result=waveplate_diagnostic(t,field,omega=1.,indices=(1.5,2.),thickness=430.,units='atomic_gaussian')
        np.testing.assert_allclose(result['stokes_normalized'],[0.,0.,-1.],atol=1e-12)
        same=np.column_stack((np.cos(t),np.cos(t),np.zeros_like(t)))
        result=waveplate_diagnostic(t,same,omega=1.,indices=(1.5,1.5),thickness=430.,units='atomic_gaussian')
        np.testing.assert_allclose(result['stokes_normalized'],result['analytic_stokes_normalized'],atol=1e-12)
        bad=same.copy();bad[4,1]=float('nan')
        with self.assertRaises(ValueError):waveplate_diagnostic(t,bad,omega=1.,indices=(1.5,2.),thickness=430.,units='atomic_gaussian')


class AdoptedBandEdgeTests(unittest.TestCase):
    def test_tio2_adopted_reference_and_fdtd_model(self):
        from salmonpy.optical_materials import load_material
        from salmonpy.critical_point import CriticalPoint
        material = load_material('tio2-siefke-2016')
        reference, report = material.band_edge_model()
        model, converted = material.model()
        self.assertIsInstance(model, CriticalPoint)
        self.assertEqual(reference.config.model, 'cl')
        self.assertGreater(reference.config.urbach_energy, 0.)
        self.assertEqual(converted['name'], 'cl4-urbach-20261209')
        self.assertLess(report['relative_rms'], 0.00035)
        omega = np.linspace(1.51, 2., 40) / 27.211386245988
        self.assertLess(np.max(np.abs((model.permittivity(omega) - reference.permittivity(omega)).imag)), 2e-10)
        with self.assertRaises(ValueError):
            material.band_edge_model('unknown')

    def test_adopted_reference_rejects_modified_coefficients(self):
        import dataclasses
        import json
        from salmonpy.optical_materials import load_material
        material = load_material('tio2-siefke-2016')
        metadata = material.metadata
        metadata['band_edge_fits'][0]['parameters']['gap'] *= 1.1
        modified = dataclasses.replace(material, _metadata_json=json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            modified.band_edge_model()

    def test_adopted_oxides_and_unchanged_silica(self):
        from salmonpy.optical_materials import load_material
        from salmonpy.critical_point import CriticalPoint
        from salmonpy.ld import LorentzDrude
        cases = (
            ('al2o3-zhukovsky-2015', 42, 2e-9),
            ('ta2o5-rodriguez-2016', 71, 1e-7),
            ('hfo2-franta-2015', 79, 1e-7),
        )
        for material_id, terms, tolerance in cases:
            with self.subTest(material=material_id):
                data = load_material(material_id)
                model, report = data.model()
                reference, _ = data.band_edge_model()
                self.assertIsInstance(model, CriticalPoint)
                self.assertEqual(len(model.config.terms), terms)
                self.assertEqual(report['source_sha256'], data.metadata['source_sha256'])
                self.assertTrue(model.passivity()['passive'])
                omega = np.linspace(1.51, 5.97, 101) / 27.211386245988
                delta = model.permittivity(omega) - reference.permittivity(omega)
                self.assertLess(np.max(np.abs(delta.imag)), tolerance)
        silica = load_material('sio2-rodriguez-2016')
        self.assertIsInstance(silica.model()[0], LorentzDrude)
        self.assertNotIn('recommended_response', silica.metadata)

    def test_adopted_silver_cp8(self):
        from salmonpy.optical_materials import load_material
        from salmonpy.critical_point import CriticalPoint
        data = load_material('ag-johnson-1972')
        model, report = data.model()
        self.assertIsInstance(model, CriticalPoint)
        self.assertEqual(report['name'], 'cp8-refit-20261209')
        self.assertEqual(len(model.config.terms), 8)
        self.assertEqual(sum(t.resonance == 0 for t in model.config.terms), 1)
        self.assertTrue(model.passivity()['passive'])
        self.assertGreaterEqual(model.config.epsilon_infinity, 1.)
        self.assertAlmostEqual(report['rms'], 0.023248196617049067)
        self.assertGreater(report['pt'], 0.26)
        explicit, _ = data.cp_model('cp8-refit-20261209')
        np.testing.assert_array_equal(model.permittivity([0.1]), explicit.permittivity([0.1]))

    def test_adopted_silicon_cp5_selection(self):
        from salmonpy.optical_materials import load_material
        from salmonpy.critical_point import CriticalPoint
        from salmonpy.ld import LorentzDrude
        material = load_material('si-aspnes-1983')
        model, report = material.model()
        self.assertIsInstance(model, CriticalPoint)
        self.assertEqual(report['name'], 'cp5-refit-20261209')
        self.assertEqual(len(model.config.terms), 5)
        self.assertTrue(all(term.resonance > 0 for term in model.config.terms))
        explicit, _ = material.cp_model('cp5-refit-20261209')
        self.assertEqual(model.config, explicit.config)
        retained, _ = material.model(poles=6)
        self.assertIsInstance(retained, LorentzDrude)

    def test_hafnia_two_edge_reference_selection_and_checksum(self):
        import dataclasses
        import json
        from salmonpy.optical_materials import load_material
        material = load_material('hfo2-franta-2015')
        reference, report = material.band_edge_model()
        self.assertEqual([len(c.oscillators) for c in reference.config.components], [2, 6])
        self.assertEqual(material.model()[1]['name'], 'cl2-cl6-urbach-10ev-20261209')
        self.assertGreater(report['band_eV_actual'][1], 9.9)
        response = reference.permittivity([0.1, 0.2])
        self.assertEqual(response.shape, (2,))
        self.assertFalse(response.flags.writeable)
        metadata = material.metadata
        entry = next(row for row in metadata['band_edge_fits'] if row['name'] ==
                     'cl2-cl6-urbach-10ev-20261209')
        entry['parameters']['components'][0]['gap'] *= 1.01
        modified = dataclasses.replace(material, _metadata_json=json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            modified.band_edge_model()
