"""Run installed-wheel tests; reject imports from the source checkout.

--suite full runs all tests. --suite core checks public imports and the native
LD/SBE contracts and synthetic SDM kernels on every supported wheel/interpreter. No optional install,
compiler invocation or solver job is performed by this runner itself.
"""
import argparse
import faulthandler
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
import sys
from pathlib import Path
import unittest

CORE_PATTERNS = (
    'test_public_api.py',
    'test_lmc.py',  # Offline metadata/ownership checks; no MDI or MPI job.
    'test_ld.py',
    'test_sbe.py',
    'test_manual.py',
    'test_manual_catalog.py',
    'test_quickstart.py',
    # Kernel cases need only NumPy and the wheel library. Structure cases
    # skip when the optional ASE/phonopy dependencies are unavailable.
    'test_sdm.py',
)


def _test_namespace(name, directory):
    """Expose only the sdist helpers, never the checkout's salmonpy package."""
    directory = directory.resolve(strict=True)
    existing = sys.modules.get(name)
    if existing is not None:
        if list(getattr(existing, '__path__', ())) != [str(directory)]:
            raise RuntimeError(f'Unexpected test namespace already loaded: {name}')
        return
    spec = ModuleSpec(name, loader=None, is_package=True)
    spec.submodule_search_locations.append(str(directory))
    module = module_from_spec(spec)
    sys.modules[name] = module
    parent, _, child = name.rpartition('.')
    if parent:
        setattr(sys.modules[parent], child, module)


def build_suite(root,profile):
    tests=Path(root)/'salmonpy/tests'
    loader=unittest.TestLoader()
    if profile=='full':
        # Discover fixtures as top-level modules. The checker audits every
        # salmonpy.* source against the installed wheel, which excludes tests.
        _test_namespace('tools', Path(root) / 'tools')
        suite=loader.discover(str(tests))
        if not suite.countTestCases():raise RuntimeError('source distribution has no installed-wheel tests')
        return suite
    suite=unittest.TestSuite()
    for pattern in CORE_PATTERNS:
        selected=loader.discover(str(tests),pattern=pattern)
        if not selected.countTestCases():raise RuntimeError('source distribution is missing '+pattern)
        suite.addTests(selected)
    return suite


class TimedResult(unittest.TextTestResult):
    """One deadline per sequential unittest, including setup and cleanup."""
    def startTest(self, test):
        super().startTest(test)
        seconds = 120 if type(test).__module__.split('.')[-1] == 'test_checkpoint_frames' else 60
        self.stream.write(f'[{seconds}s limit] ')
        self.stream.flush()
        # Native watchdog also works when Python threads cannot acquire the GIL.
        faulthandler.dump_traceback_later(seconds, exit=True, file=sys.__stderr__)

    def stopTest(self, test):
        faulthandler.cancel_dump_traceback_later()
        super().stopTest(test)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--suite',choices=('full','core'),default='full')
    args=parser.parse_args()
    import salmonpy
    root=args.root.resolve()
    loaded=Path(salmonpy.__file__).resolve()
    if loaded.is_relative_to(root):
        raise RuntimeError(f'Test imported checkout instead of wheel: {loaded}')
    print(f'Testing installed package: {loaded}; suite={args.suite}',flush=True)
    result=unittest.TextTestRunner(verbosity=2, resultclass=TimedResult).run(build_suite(root,args.suite))
    raise SystemExit(not result.wasSuccessful())


if __name__=='__main__':main()
