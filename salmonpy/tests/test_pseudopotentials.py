import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from salmonpy.errors import InputError, RuntimeFailure
from salmonpy.pseudopotentials import PseudopotentialReference, download, silicon_reference, _HTTPSRedirect


class Response(io.BytesIO):
    def geturl(self):
        return 'https://example.org/Si_rps.dat'


class PseudopotentialTests(unittest.TestCase):
    def reference(self, content=b'potential'):
        return PseudopotentialReference('Si_rps.dat', 14, 'https://example.org/Si_rps.dat',
                                       hashlib.sha256(content).hexdigest(), 'Apache-2.0', 'pinned upstream')

    def test_download_permission_identity_and_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp, patch('salmonpy.pseudopotentials.build_opener') as opener:
            target = Path(tmp)/'new'
            for permission in (False, None, 1, 'yes'):
                with self.subTest(permission=permission), self.assertRaises(InputError):
                    download(self.reference(), target, allow_download=permission)
                opener.assert_not_called()
                self.assertFalse(target.exists())
            opener.return_value.open.return_value = Response(b'potential')
            path = download(self.reference(), target, allow_download=True)
            self.assertEqual(path.read_bytes(), b'potential')
            receipt = json.loads((target/'download.json').read_text(encoding='utf-8'))
            self.assertEqual(receipt['sha256'], self.reference().sha256)
            with self.assertRaises(FileExistsError):
                download(self.reference(), target, allow_download=True)
            self.assertEqual(opener.call_count, 1)

    def test_rejected_download_does_not_publish_directory(self):
        for content, url in ((b'wrong', 'https://example.org/Si_rps.dat'),
                             (b'potential', 'http://example.org/Si_rps.dat')):
            with self.subTest(url=url, content=content), tempfile.TemporaryDirectory() as tmp, patch('salmonpy.pseudopotentials.build_opener') as opener:
                response = Response(content)
                response.geturl = lambda: url
                opener.return_value.open.return_value = response
                target = Path(tmp)/'new'
                with self.assertRaises((RuntimeFailure, InputError)):
                    download(self.reference(), target, allow_download=True)
                self.assertFalse(target.exists())
                self.assertEqual(list(Path(tmp).iterdir()), [])
        with patch('salmonpy.pseudopotentials._MAX_BYTES', 3), tempfile.TemporaryDirectory() as tmp, patch('salmonpy.pseudopotentials.build_opener') as opener:
            opener.return_value.open.return_value = Response(b'potential')
            with self.assertRaisesRegex(RuntimeFailure, 'limit'):
                download(self.reference(), Path(tmp)/'new', allow_download=True)

        from dataclasses import replace
        valid = b'<UPF><PP_HEADER pseudo_type="NC" element="Si" functional="PBE" has_so="F" core_correction="F" z_valence="4"/></UPF>'
        cases = [valid.replace(b'pseudo_type="NC"', b'pseudo_type="US"'),
                 valid.replace(b'element="Si"', b'element="C"'),
                 valid.replace(b'functional="PBE"', b'functional="PZ"'),
                 valid.replace(b'has_so="F"', b'has_so="T"'),
                 valid.replace(b'z_valence="4"', b'z_valence="2"')]
        with tempfile.TemporaryDirectory() as tmp, patch('salmonpy.pseudopotentials.build_opener') as opener:
            destination = Path(tmp)/'selected'
            for data in cases:
                reference = replace(self.reference(data), filename='Si.upf', file_format='UPF2',
                                    element='Si', xc='PBE', valence_electrons=4,
                                    has_so=False, nlcc=False)
                opener.return_value.open.return_value = Response(data)
                with self.assertRaises(InputError):
                    download(reference, destination, allow_download=True)
                self.assertFalse(destination.exists())
                self.assertEqual(list(Path(tmp).iterdir()), [])
            reference = replace(self.reference(valid), filename='Si.upf', file_format='UPF2',
                                element='Si', xc='PBE', valence_electrons=4,
                                has_so=False, nlcc=False)
            opener.return_value.open.return_value = Response(valid)
            path = download(reference, destination, allow_download=True)
            self.assertEqual(path.read_bytes(), valid)
            receipt = json.loads((destination/'download.json').read_text(encoding='utf-8'))
            self.assertEqual(receipt['reference']['valence_electrons'], 4)
            self.assertEqual(receipt['sha256'], reference.sha256)

    def test_reference_validation_and_https_redirect(self):
        fields = vars(self.reference())
        for changes in ({'filename': '../escape'}, {'filename': 'download.json'}, {'filename': 'DOWNLOAD.JSON'}, {'sha256': '0'},
                        {'url': 'http://example.org/p'}, {'url': 'https://user:secret@example.org/p'},
                        {'license': ''}, {'atomic_number': True}):
            with self.subTest(changes=changes), self.assertRaises(InputError):
                PseudopotentialReference(**(fields | changes))
        with self.assertRaises(InputError):
            _HTTPSRedirect().redirect_request(None, None, 302, '', {}, 'http://example.org/p')
        from dataclasses import asdict, replace
        from salmonpy.pseudopotentials import list_references, catalog_reference
        reference = replace(self.reference(), catalog_id='fixture', provider='fixture',
                            element='Si', xc='PBE', relativity='scalar-relativistic',
                            has_so=False, valence_electrons=4)
        valid = {'schema': 'salmonpy.pseudopotential-catalog/1',
                 'references': [asdict(reference)]}
        with patch('salmonpy.pseudopotentials.build_opener') as opener:
            for change in ({'sha256': 'bad'}, {'atomic_number': True}, {'license': ''},
                           {'url': 'http://example.org/p'}, {'has_so': True}):
                invalid = json.loads(json.dumps(valid))
                invalid['references'][0].update(change)
                with patch.object(Path, 'read_text', return_value=json.dumps(invalid)):
                    with self.subTest(change=change), self.assertRaises(InputError):
                        list_references()
                opener.assert_not_called()
            invalid = dict(valid, schema='unknown')
            with patch.object(Path, 'read_text', return_value=json.dumps(invalid)):
                with self.assertRaises(InputError):
                    list_references()
            duplicate = dict(valid, references=valid['references']*2)
            with patch.object(Path, 'read_text', return_value=json.dumps(duplicate)):
                with self.assertRaises(InputError):
                    catalog_reference('fixture')
            with patch.object(Path, 'read_text', return_value=json.dumps(valid)):
                self.assertEqual(catalog_reference('fixture'), reference)
                self.assertEqual(list_references(element='Si', xc='PZ'), ())
                self.assertEqual(list_references(relativity='fully-relativistic'), ())
                with self.assertRaises(InputError):
                    catalog_reference('missing')
            opener.assert_not_called()
        reference = silicon_reference()
        content = Path(__file__).parents[1]/'examples/si_intro_data/Si_rps.dat'
        self.assertEqual(hashlib.sha256(content.read_bytes()).hexdigest(), reference.sha256)


class CutoffRadiusTests(unittest.TestCase):
    def inspect(self, text, suffix='.upf'):
        from salmonpy.pseudopotentials import cutoff_radius_candidates
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ('potential' + suffix)
            data = text.encode()
            path.write_bytes(data)
            result = cutoff_radius_candidates(path)
            self.assertEqual(result['pp_sha256'], hashlib.sha256(data).hexdigest())
            self.assertEqual(path.read_bytes(), data)
            self.assertIsNone(result['selected_candidate'])
            return result

    def test_candidates_preserve_channel_definition_without_selecting(self):
        result = self.inspect('''<UPF version="2.0.1"><PP_NONLOCAL>
        <PP_BETA.1 angular_momentum="0" cutoff_radius="1.8D+00"/>
        <PP_BETA.2 angular_momentum="1" cutoff_radius="2.1"/>
        </PP_NONLOCAL><PP_PSWFC><PP_CHI.1 cutoff_radius="9"/>
        </PP_PSWFC></UPF>''')
        self.assertEqual(result['status'], 'candidates')
        self.assertEqual([c['radius_bohr'] for c in result['candidates']], [1.8, 2.1])
        self.assertEqual(result['candidates'][0]['source_attribute'], 'cutoff_radius')
        self.assertEqual(result['candidates'][1]['angular_momentum'], '1')
        self.assertIn('PP_BETA.2', result['candidates'][1]['definition'])

    def test_unknown_never_uses_mesh_extent_or_core_radius(self):
        for text, suffix in [
            ('Si header\n6.2 1.0 0.0 rchrg fchrg qchrg', '.psp8'),
            ('KY radial mesh ends at 20', '_rps.dat'),
            ('<UPF version="2.0.1"><PP_MESH rmax="20"/></UPF>', '.upf'),
            ('<UPF version="2.0.1"><PP_NONLOCAL><PP_BETA.1 cutoff_radius="0"/>'
             '<PP_BETA.2 cutoff_radius="NaN"/><PP_BETA.3 cutoff_radius="inf"/>'
             '</PP_NONLOCAL></UPF>', '.upf'),
        ]:
            with self.subTest(suffix=suffix, text=text):
                result = self.inspect(text, suffix)
                self.assertEqual(result['status'], 'unknown')
                self.assertEqual(result['candidates'], [])
                self.assertTrue(result['notes'])

    def test_malformed_upf_is_not_reported_as_missing_metadata(self):
        with self.assertRaises(InputError):
            self.inspect('<UPF version="2.0.1"><PP_NONLOCAL>')

    def test_oncv_channel_radii_have_distinct_provenance(self):
        body = """# lmax
1
# l, rc, ep, ncon, nbas, qcut
0 1.6D+00 -0.4 4 9 6.4
1 1.71 -0.15 4 9 6.4
# LOCAL POTENTIAL
# lloc, lpopt, rc(5), dvloc0
4 5 9.0 0
"""
        xml = ('<UPF version="2.0.1"><PP_INFO>ONCVPSP 3.3.0'
               '<PP_INPUTFILE>' + body + '</PP_INPUTFILE></PP_INFO>'
               '<PP_NONLOCAL><PP_BETA.1 cutoff_radius="2.0"/></PP_NONLOCAL></UPF>')
        result = self.inspect(xml)
        self.assertEqual(result['status'], 'candidates')
        self.assertEqual([c['radius_bohr'] for c in result['candidates']], [2.0, 1.6, 1.71])
        channels = result['candidates'][1:]
        self.assertEqual([c['angular_momentum'] for c in channels], ['0', '1'])
        self.assertEqual(channels[0]['source_attribute'], 'rc')
        self.assertEqual(channels[0]['source_tag'], 'PP_INFO/PP_INPUTFILE')
        self.assertEqual(channels[0]['source_line_number'], 4)
        self.assertEqual(channels[0]['source_line'], '0 1.6D+00 -0.4 4 9 6.4')
        self.assertIn('pseudization', channels[0]['definition'])
        annotated = xml.replace('qcut\n', "qcut (lmax+1 lines, l's must be in order)\n")
        self.assertEqual(self.inspect(annotated)['candidates'], result['candidates'])

    def test_ambiguous_oncv_metadata_is_not_used(self):
        good = '# lmax\n1\n# l, rc, ep, ncon, nbas, qcut\n0 1.6 -0.4 4 9 6.4\n1 1.7 0 4 9 6.4\n'
        cases = [
            ('other generator', good),
            ('ONCVPSP', good.replace('rc, ep', 'unknown, ep')),
            ('ONCVPSP', good.replace('1 1.7', '0 1.7')),
            ('ONCVPSP', good.replace('1 1.7 0 4 9 6.4\n', '')),
            ('ONCVPSP', good.replace('1.7', 'NaN')),
            ('ONCVPSP', good.replace('1.7', '-1')),
            ('ONCVPSP', good.replace('1.7', 'inf')),
            ('ONCVPSP', good.replace('1 1.7', '1 garbage')),
            ('ONCVPSP', good + good),
            ('ONCVPSP', good + '2 2.0 0 4 9 6.4\n'),
        ]
        for generator, body in cases:
            with self.subTest(generator=generator, body=body):
                result = self.inspect('<UPF version="2.0.1"><PP_INFO>' + generator +
                    '<PP_INPUTFILE>' + body + '</PP_INPUTFILE></PP_INFO></UPF>')
                self.assertEqual(result['status'], 'unknown')
                self.assertEqual(result['candidates'], [])
                with_attribute = ('<PP_NONLOCAL><PP_BETA.1 cutoff_radius="2.0"/>'
                                  '</PP_NONLOCAL>')
                mixed = self.inspect('<UPF version="2.0.1"><PP_INFO>' + generator +
                    '<PP_INPUTFILE>' + body + '</PP_INPUTFILE></PP_INFO>' +
                    with_attribute + '</UPF>')
                self.assertEqual([c['radius_bohr'] for c in mixed['candidates']], [2.0])
        result = self.inspect('<UPF version="2.0.1"><PP_INFO>ONCVPSP' +
            '<PP_INPUTFILE>' + good +
            '</PP_INPUTFILE><PP_INPUTFILE>' + good + '</PP_INPUTFILE></PP_INFO></UPF>')
        self.assertEqual(result['candidates'], [])
