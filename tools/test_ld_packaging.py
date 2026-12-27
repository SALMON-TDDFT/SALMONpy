import base64
import csv
import hashlib
import io
import re
import shutil
from unittest.mock import patch
from pathlib import Path
import tempfile
import unittest
import zipfile
from repair_ld_wheel import refresh_hashes, main as repair
from test_wheel_native_hash import check


def installed_modules(cmake):
    # LD lists top-level package files explicitly. Ignore comments and SDK copies.
    text = re.sub(r'#.*', '', cmake)
    modules = set()
    for files, destination in re.findall(
            r'install\(\s*FILES\s+([^()]*?)\s+DESTINATION\s+([^\s)]+)\s*\)', text):
        if destination.strip('"') == 'salmonpy':
            modules.update(re.findall(r'"\$\{ROOT\}/salmonpy/([^"/]+\.py)"', files))
    return modules


class ModuleInventoryTests(unittest.TestCase):
    def test_top_level_modules(self):
        root = Path(__file__).resolve().parents[1]
        # build_native builds into a source checkout only.
        expected = {p.name for p in (root / 'salmonpy').glob('*.py')} - {'build_native.py'}
        cmake = (root / 'packaging/ld/CMakeLists.txt').read_text(encoding='utf-8')
        self.assertSetEqual(expected, installed_modules(cmake))

    def test_comment_and_wrong_destination_do_not_count(self):
        command = 'install(FILES "${ROOT}/salmonpy/sample.py" DESTINATION salmonpy)'
        self.assertEqual(installed_modules(command), {'sample.py'})
        self.assertEqual(installed_modules('# ' + command), set())
        self.assertEqual(installed_modules(command.replace('salmonpy)', 'salmonpy/sdk)')), set())


class RepairTests(unittest.TestCase):
    def test_wheel_version_pair_and_repair(self):
        for python_version,metadata_version,binary_version in [('0.1','0.1','0.1'),('0.1','0.2','0.1'),('0.1','0.1','0.2')]:
            with self.subTest(versions=(python_version,metadata_version,binary_version)),tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'sample.whl';name='salmonpy/_native/libsalmonpy_ld.so'
                with zipfile.ZipFile(path,'w') as z:
                    z.writestr('salmonpy/_version.py',f"__version__ = '{python_version}'\n")
                    z.writestr('salmonpy-0.1.dist-info/METADATA',f'Name: salmonpy\nVersion: {metadata_version}\n')
                    z.writestr('salmonpy-0.1.dist-info/RECORD','')
                    z.writestr(name,b'not executable')
                    z.writestr(name+'.sha256','old')
                    z.writestr(name+'.version',binary_version+'\n')
                refresh_hashes(path)
                if python_version==metadata_version==binary_version:check(path)
                else:
                    with self.assertRaisesRegex(AssertionError,'versions differ'):check(path)
                def relocate(command,**kwargs):
                    shutil.copy2(path,Path(command[command.index('-w')+1])/path.name)
                destination=Path(tmp)/'repaired'
                with patch('sys.argv',['repair',str(path),str(destination)]),patch('sys.platform','darwin'),patch('subprocess.run',side_effect=relocate):
                    if python_version==metadata_version==binary_version:
                        repair();check(destination/path.name)
                        self.assertEqual((destination/(path.name+'.sha256')).read_text(encoding='utf-8').strip(),hashlib.sha256((destination/path.name).read_bytes()).hexdigest())
                    else:
                        with self.assertRaisesRegex(AssertionError,'versions differ'):repair()
                        self.assertFalse((destination/path.name).exists())


    def test_relocated_binary_and_record(self):
        for suffix in ('.dll','.so','.dylib'):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'sample.whl'
                name='salmonpy/_native/libsalmonpy_ld'+suffix
                with zipfile.ZipFile(path,'w') as z:
                    z.writestr(name,b'relocated native binary')
                    z.writestr(name+'.sha256',b'obsolete hash')
                    z.writestr('salmonpy-0.1.dist-info/RECORD','')
                refresh_hashes(path)
                with zipfile.ZipFile(path) as z:
                    self.assertEqual(z.read(name+'.sha256').decode().strip(),hashlib.sha256(z.read(name)).hexdigest())
                    rows=csv.reader(io.StringIO(z.read('salmonpy-0.1.dist-info/RECORD').decode()))
                    for file,digest,size in rows:
                        if digest:
                            self.assertEqual(int(size),len(z.read(file)))
                            actual=base64.urlsafe_b64encode(hashlib.sha256(z.read(file)).digest()).rstrip(b'=').decode()
                            self.assertEqual(digest,'sha256='+actual)

if __name__=='__main__': unittest.main()
