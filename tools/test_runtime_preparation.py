"""Check pinned bundled-source preparation; no build, download or GS job."""
from pathlib import Path
import subprocess
import json
from unittest.mock import patch
import tempfile
import unittest
from prepare_salmon_runtime import prepare


class PreparationTests(unittest.TestCase):
    def test_nested_unrelated_git_repository(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            subprocess.run(['git','init','-q',str(root)],check=True)
            dest=prepare(root/'runtime')
            self.assertTrue((dest/'src/rt/tddft_worker.f90').is_file())
            self.assertTrue((dest/'src/maxwell/lorentz_drude.f90').is_file())
            self.assertFalse((root/'src').exists())
            self.assertFalse((dest/'.git').exists())

    def test_packaged_runtime_name_identifies_version_and_contents(self):
        import package_salmon_runtime as packer
        from salmonpy._version import __version__
        host={'system':'linux','machine':'x86_64','libc':'glibc','version':'2.35'}
        expected=json.loads((Path(__file__).resolve().parents[1]/'runtime/source.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';build=root/'build'
            source.mkdir();build.mkdir()
            (source/'salmonpy-runtime-source.json').write_text(json.dumps(expected), encoding='utf-8')
            for name in ('LICENSE','LICENSE.THIRD-PARTY','ACKNOWLEDGEMENTS'):
                (source/name).write_text('synthetic packaging fixture', encoding='utf-8')
            (build/'CMakeCache.txt').write_text('USE_MPI:BOOL=OFF\nUSE_LIBXC:BOOL=OFF\n', encoding='utf-8')
            binary=bytearray(20);binary[:4]=b'\x7fELF';binary[5]=1;binary[18:20]=(62).to_bytes(2,'little')
            names=[]
            for number in range(2):
                (build/'salmon').write_bytes(binary+bytes([number]))
                (build/'salmon').chmod(0o700)
                (root/'build.json').write_text(json.dumps({'build_configuration':{'mpi_enabled':False},
                    'status':'built-and-audited','source':expected,'executable':str(build/'salmon'),
                    'sha256':packer.digest(build/'salmon')}), encoding='utf-8')
                dest=root/str(number)
                # No application is built/executed; only dependency relocation and
                # the external audit invocation are mocked for this file-format test.
                with patch.object(packer.sys,'platform','linux'),patch.object(packer,'host_platform',return_value=host),patch('salmonpy.runtime.host_platform',return_value=host),patch.object(packer,'linux_dependencies',return_value=[]),patch.object(packer.subprocess,'run') as commands:
                    packer.package(build,source,dest)
                self.assertIn('--object-tree',commands.call_args_list[0].args[0])
                meta=json.loads((dest/'runtime/runtime.json').read_text(encoding='utf-8'))
                entry=json.loads((dest/'catalog.json').read_text(encoding='utf-8'))['artifacts'][0]
                self.assertEqual(meta['packaged_with'],__version__)
                self.assertEqual(entry['packaged_with'],__version__)
                self.assertEqual(entry['id'],f"salmonpy-runtime-{__version__}-linux-x86_64-"+packer.digest(dest/'runtime/runtime.json'))
                archive=dest/(entry['id']+'.zip')
                self.assertEqual(entry['sha256'],packer.digest(archive))
                names.append(archive.name)
            self.assertNotEqual(*names)

    def test_existing_destination_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'runtime';dest.mkdir();(dest/'keep').write_text('existing data', encoding='utf-8')
            with self.assertRaises(FileExistsError):prepare(dest)
            self.assertEqual((dest/'keep').read_text(encoding='utf-8'),'existing data')


if __name__=='__main__':unittest.main()
