"""Manual molecular MPI response/restart test with rank-local peak RSS records.

Arguments match test_molecular_timing_mpi.py. Uses an existing GS and an audited
library; never builds, downloads or launches another MPI application. Run this
script with the site's MPI launcher. Physical reproduction is not required CI.
"""
from pathlib import Path
import json
import resource
import runpy
import sys


def main():
    if len(sys.argv) < 5:
        raise SystemExit('usage: MODE BUILD BUNDLE NEW_OUTPUT [timing-test options]')
    output = Path(sys.argv[4]).resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mpi4py import MPI
    runpy.run_path(str(Path(__file__).with_name('test_molecular_timing_mpi.py')), run_name='__main__')
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = int(peak if sys.platform == 'darwin' else peak * 1024)
    record = {
        'rank': MPI.COMM_WORLD.rank,
        'role': 'controller' if MPI.COMM_WORLD.rank == 0 else 'molecule',
        'peak_rss_bytes': peak_bytes,
        'scope': 'per-process lifetime maximum including Python, library initialization and propagation',
    }
    (output / f'memory-rank-{MPI.COMM_WORLD.rank}.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
