"""Manual read-only illumination prediction probe; no TDDFT, GS copies or MPI.

Run: python tools/test_molecular_predictor.py EXISTING_FIELDS_NPZ NEW_OUTPUT
Compiles/audits a small Fortran diagnostic explicitly; does not change the driver.
The zero-return-field control isolates illumination extrapolation error only.
"""
import argparse
import ctypes as c
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(exist_ok=False)
    root=Path(__file__).resolve().parents[1];checker=root/'tools/check_forbidden_eigensolvers.py'
    source=root/'tests/native/test_molecular_predictor.f90';obj=out/'probe.o'
    subprocess.run([sys.executable,str(checker),'--source-root',str(source.parent)],check=True)
    subprocess.run(['gfortran','-std=f2008','-O2','-fPIC','-J'+str(out),'-c',str(source),'-o',str(obj)],check=True)
    subprocess.run([sys.executable,str(checker),'--object-tree',str(out)],check=True)
    library=out/('probe.dylib' if sys.platform=='darwin' else 'probe.so')
    subprocess.run(['gfortran','-dynamiclib' if sys.platform=='darwin' else '-shared',str(obj),'-o',str(library)],check=True)
    sys.path.insert(0,str(root))
    from salmonpy.runtime import _hash
    lib=c.CDLL(str(library));lib.predictor_self_test.restype=c.c_int
    if lib.predictor_self_test()!=0:raise RuntimeError('cubic-field predictor self-test failed')
    start=time.perf_counter()
    with np.load(args.samples) as data:
        raw=data['E']
        e=np.ascontiguousarray(raw.reshape(len(raw),-1,3))
        h=np.ascontiguousarray(data['H'].reshape(e.shape));dt=float(data['dt'])
    read_seconds=time.perf_counter()-start
    fn=lib.predictor_probe;fn.argtypes=[c.c_int,c.c_int]+[c.c_void_p]*3;fn.restype=c.c_int
    values=np.empty(8);start=time.perf_counter()
    if fn(len(e),e.shape[1],e.ctypes.data,h.ctypes.data,values.ctypes.data):raise ValueError('invalid/nonfinite field history')
    probe_seconds=time.perf_counter()-start
    result=dict(source=str(args.samples.resolve()),source_sha256=_hash(args.samples),
        library_sha256=_hash(library),frames=len(e),points=e.shape[1],dt=dt,
        full_drive_predictor=dict(zip(('E_max_abs_error','E_RMS_error','H_max_abs_error','H_RMS_error',
                                      'E_reference_peak','H_reference_peak','E_peak_relative_error','H_peak_relative_error'),map(float,values))),
        exact_illumination_control=dict(E_error=0.,H_error=0.,return_field=0.),
        read_seconds=read_seconds,probe_seconds=probe_seconds,
        E_H_array_bytes=e.nbytes+h.nbytes,
        scope='Existing illumination samples, full-history quadratic stencil only. No molecular feedback is recomputed. Zero error for direct lookup is a control, not a coupled-response accuracy claim.',
        cost='On-the-fly third FDTD increases two-field-update cost by about 50%, not necessarily total wall time. The existing demo already precomputes and reads illumination: splitting that stored component needs no third live FDTD. Additional exact samples remain needed for an on-the-fly-only driver.')
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n', encoding='utf-8');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
