"""mpiexec -n 10 python tools/test_hybrid_preflight_mpi.py (synthetic, no solver)."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from salmonpy._shared_hse import NativeFastHSEModel
from salmonpy.errors import InputError
from salmonpy._hybrid_preflight import audit


def main():
    from mpi4py import MPI
    world = MPI.COMM_WORLD
    if world.size != 10:
        raise ValueError('requires two field ranks and eight electronic ranks')
    electronic = world.rank >= 2
    comm = world.Split(int(electronic), world.rank)
    try:
        with TemporaryDirectory() as tmp:
            for case, expected in [('manual', 'manual pair/orbits'), ('layout', 'decomposition'),
                                   ('different', 'parameters differ'),
                                   ('changed', 'prepared final input'),
                                   ('operations', 'prepared manifest')]:
                message = None
                if electronic:
                    text = """&calculation theory='tddft_response' /
&system yn_symmetry='yyy', nelec=32, nstate=16, yn_periodic='y', al=8,8,8, natom=1, nelem=1 /
&rgrid num_rgrid=8,8,12 /
&pseudo izatom(1)=14 /
&atomic_red_coor
'Si' 0 0 0 1
/
&functional xc='hse06', exx_factor_mode='learned', exx_k_algorithm='auto' /
&kgrid num_kgrid=4,4,4 /
&propagation propagator='hse_taylor4' /
&parallel nproc_k=8, nproc_ob=1, nproc_rgrid=1,1,1 /
"""
                    layout = (8, 1, 1, 1, 1)
                    ops = b'1 0 0 0\n0 1 0 0\n0 0 1 0\n'
                    audit(text, layout=layout, symmetry=True, operations=ops)
                    if case == 'manual':
                        from salmonpy.fast_hse_mpi import _agree
                        for xc in ('pbe0', 'b3lyp', 'hyb_gga_xc_cam_b3lyp'):
                            gs = (text.replace('hse06', xc).replace('tddft_response', 'dft')
                                  .replace("'learned'", "'off'").replace("yn_symmetry='yyy'", "yn_symmetry='n'")
                                  .replace("&propagation propagator='hse_taylor4' /", ''))
                            assert audit(gs, layout=layout) == xc
                            error = None
                            if comm.rank == 3:
                                gs = gs.replace("'auto'", "'orbits'")
                            try:
                                audit(gs, layout=layout)
                            except InputError as exc:
                                error = str(exc)
                            try:
                                _agree(comm, error)
                            except InputError as exc:
                                assert 'yn_symmetry' in str(exc)
                            else:
                                raise AssertionError('invalid symmetry accepted')
                            if not comm.rank:
                                print(xc, 'synthetic GS option check and collective refusal')
                    if comm.rank == 3 and case in ("manual", "layout", "different"):
                        text = dict(manual=text.replace("'auto'", "'orbits'"),
                                    layout=text.replace('nproc_k=8', 'nproc_k=4'),
                                    different=text.replace("'learned'", "'strict'"))[case]
                    (Path(tmp) / 'inputfile').write_text(text, encoding='utf-8')
                    root = Path(tmp)
                    (root/'sym.dat').write_bytes(ops)
                    manifest = tuple((name, sha256((root/name).read_bytes()).hexdigest())
                                     for name in ('inputfile', 'sym.dat'))
                    if case == 'changed':
                        (root/'inputfile').write_text(text.replace("'learned'", "'strict'"), encoding='utf-8')
                    if case == 'operations':
                        (root/'sym.dat').write_bytes(ops + b'-1 0 0 0\n0 -1 0 0\n0 0 1 0\n')
                    native = SimpleNamespace(context=SimpleNamespace(solver_comm=comm), _live=lambda: None)
                    model = NativeFastHSEModel(native, None, Path(tmp), .08, 8, 'hse_taylor4',
                                               'mock', manifest, symmetry=True, decomposition=layout,
                                               execution_mode='checked')
                    try:
                        model.new_state()
                    except InputError as exc:
                        if not model._attempted:
                            message = str(exc)
                rows = world.allgather(message)
                assert rows[:2] == [None, None] and len(set(rows[2:])) == 1 and expected in rows[2], rows
                if world.rank == 0:
                    print(case, '8/8 refused before initialization')
    finally:
        comm.Free()


if __name__ == '__main__':
    main()
