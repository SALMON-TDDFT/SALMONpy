"""Run the research tests from this checkout without installing a wheel."""
from pathlib import Path
import sys
import unittest

from test_installed_ld import TimedResult

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'salmonpy' / 'tests'


def build_suite():
    sys.path.insert(0, str(ROOT))
    import salmonpy
    if Path(salmonpy.__file__).resolve() != ROOT / 'salmonpy' / '__init__.py':
        raise RuntimeError('Expected the checkout, not an installed wheel')
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for pattern in ('test_research*.py', 'test_skill.py', 'test_manual_catalog.py'):
        if not list(TESTS.glob(pattern)):
            raise RuntimeError('Missing tests for ' + pattern)
        group = loader.discover(str(TESTS), pattern=pattern)
        if not group.countTestCases():
            raise RuntimeError('Empty suite for ' + pattern)
        suite.addTests(group)
    return suite


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2, resultclass=TimedResult).run(build_suite())
    sys.exit(not result.wasSuccessful() or result.testsRun == len(result.skipped))
