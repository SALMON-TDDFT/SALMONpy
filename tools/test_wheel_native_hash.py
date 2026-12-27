"""Check native hashes in a wheel, before or after dependency repair."""
import ast
from email.parser import Parser
import hashlib
from pathlib import Path
import sys
import zipfile


def check(wheel):
    with zipfile.ZipFile(wheel) as archive:
        tree=ast.parse(archive.read('salmonpy/_version.py').decode())
        version=next(ast.literal_eval(node.value) for node in tree.body
                     if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='__version__' for t in node.targets))
        metadata,=[name for name in archive.namelist() if name.endswith('.dist-info/METADATA')]
        if Parser().parsestr(archive.read(metadata).decode())['Version']!=version:
            raise AssertionError('wheel metadata and Python versions differ')
        names = [n for n in archive.namelist()
                 if n.startswith('salmonpy/_native/') and n.endswith(('.so', '.dylib', '.dll'))]
        if not names:
            raise AssertionError('wheel contains no native library')
        for name in names:
            if archive.read(name+'.version').decode().strip()!=version:
                raise AssertionError('bundled library and Python versions differ: '+name)
            expected = archive.read(name + '.sha256').decode().strip()
            actual = hashlib.sha256(archive.read(name)).hexdigest()
            if expected != actual:
                raise AssertionError('installed native checksum mismatch: ' + name)
    print(Path(wheel).name, 'native hashes PASS')


if __name__ == '__main__':
    for wheel in sys.argv[1:]:
        check(wheel)
