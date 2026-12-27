"""Build the optional, separate exciting sodium process on Linux (also WSL2)."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ARCHIVE = 'ae0e6e608da211317cf8100a3a901f80be746acfe9b74be102138631a9a1c69a'
PATCH = '5bd33630537e0330f7700f20995a46bdbc32f6613412bba7f15044c24188f4ab'
RADIAL = 'c5ad5767436dc86f8a565ab11a8b00e8f302a76d8603a599e7d4e41844f27fb3'
OPTIONS = ['-DMPI=OFF', '-DOMP=ON', '-DOPENBLAS=ON', '-DSPGLIB=OFF',
           '-DIDIEL=OFF', '-DCMAKE_BUILD_TYPE=Release']
TOOLS = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def require(path, expected):
    if digest(path) != expected:
        raise ValueError(f'SHA256 mismatch: {path}')


def output(*args):
    return subprocess.check_output(args, text=True)


def dependencies(program):
    libs = {}
    for line in output('ldd', program).splitlines():
        name = line.split('=>')[-1].strip().split(' (')[0]
        if name == 'not found':
            raise ValueError(line)
        if name.startswith('/'):
            libs[name] = digest(Path(name))
    if not libs:
        raise ValueError('No dynamic loader inventory')
    return libs


def verify(root, pin):
    manifest = root / 'sodium.json'
    require(manifest, pin)
    record = json.loads(manifest.read_text(encoding='utf-8'))
    program = root / 'build/src/exciting_smp'
    require(program, record['sha256'])
    if str(program) != record['executable']:
        raise ValueError('Install path changed')
    if dependencies(program) != record['libraries']:
        raise ValueError('Loader inventory changed')
    return program


def audit(build, checker):
    subprocess.run([sys.executable, checker, '--object-tree', build], check=True)
    for lib in build.rglob('*.a'):
        for line in output('nm', '-u', lib).splitlines():
            if line.split() and line.split()[-1].lower().strip('_') == 'pzheev':
                raise ValueError(f'Forbidden symbol in {lib}')


def install(root, archive, checker, jobs):
    if jobs < 1 or platform.system() != 'Linux':
        raise ValueError('Linux and a positive build parallelism required')
    root.mkdir(parents=True, exist_ok=False)
    prepare(root, archive, checker)
    src, build = root / 'source', root / 'build'
    subprocess.run(['cmake', '-S', src, '-B', build, *OPTIONS], check=True)
    subprocess.run(['cmake', '--build', build, '-j', str(jobs), '--target', 'exciting_smp'], check=True)
    finalize(root, build, checker)


def prepare(root, archive, checker):
    src = root / 'source'
    src.mkdir()
    package = root / 'exciting-sodium.tar.gz'
    patch = root / 'exciting_sodium_live.patch'
    shutil.copyfile(archive, package)
    shutil.copyfile(TOOLS / patch.name, patch)
    require(package, ARCHIVE)
    require(patch, PATCH)
    radial = root / 'exciting_sodium_radial.patch'
    shutil.copyfile(TOOLS / radial.name, radial)
    require(radial, RADIAL)
    subprocess.run(['tar', 'xzf', package, '-C', src], check=True)
    subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-i', patch], cwd=src, check=True)
    subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-i', radial], cwd=src, check=True)
    comment = src / 'src/src_libbzint/sortnodes.f90'
    original = comment.read_bytes()
    if original.count(b'doesn\xb4t belong') != 1:
        raise ValueError('Unexpected upstream comment')
    comment.write_bytes(original.decode('latin1').encode('utf-8'))
    for name in ('LICENSE', 'COPYING'):
        shutil.copyfile(src / name, root / name)
    shutil.copyfile(__file__, root / 'install_exciting_sodium.py')
    shutil.copyfile(checker, root / 'check_forbidden_eigensolvers.py')
    subprocess.run([sys.executable, checker, '--source-root', src / 'src'], check=True)


def finalize(root, build, checker):
    program = build / 'src/exciting_smp'
    try:
        audit(build, checker)
        record = dict(version='sodium-230', license='GPL-2.0-or-later',
                      archive=ARCHIVE, patch=PATCH, radial=RADIAL, checker=digest(checker),
                      platform=platform.platform(), cpu=platform.machine(), options=OPTIONS,
                      executable=str(program), sha256=digest(program), libraries=dependencies(program),
                      tools={t: output(t, '--version').splitlines()[0]
                             for t in ('cmake', 'gfortran', 'gcc', 'g++')})
        manifest = root / 'sodium.json'
        manifest.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        pin = digest(manifest)
        print(verify(root, pin), pin)
    except BaseException as error:
        try:
            program.chmod(program.stat().st_mode & ~0o111)
        except OSError as cleanup:
            # Keep the original failure; report that the unverified build stays executable.
            if hasattr(error, 'add_note'):  # Python 3.11+
                error.add_note(f'could not remove execute permission from {program}: {cleanup}')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--archive', type=Path)
    action.add_argument('--verify', metavar='MANIFEST_SHA256')
    parser.add_argument('--checker', type=Path, default=TOOLS / 'check_forbidden_eigensolvers.py')
    parser.add_argument('-j', type=int, default=4)
    args = parser.parse_args()
    if args.verify:
        print(verify(args.prefix.resolve(), args.verify))
    else:
        install(args.prefix.resolve(), args.archive, args.checker.resolve(), args.j)
