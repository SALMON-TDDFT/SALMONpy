"""Native E/H FDTD coupled to two internally MPI-parallel TDDFT points.
mpiexec -n 6 python -m salmonpy.examples.mpi_coupled_tddft BUILD_JSON GS_BUNDLE RT_INPUT NEW_OUTPUT
One native lifetime/process; host-MPI library and shared writable output required.
This small finite two-cell geometry is a connection example, not converged optics.
For production TDDFT prefer 1D macro propagation; recommend 3D electronic feedback
with SBE/custom current solvers. This sample is not a 1D reduction.
Set OpenMP/BLAS threads in the launch environment; example budget assumes one.
"""
import argparse,json
from pathlib import Path
import numpy as np
from salmonpy.fdtd import FDTD,PlaneWave
from salmonpy.geometry import Grid,Geometry
from salmonpy.fields import AcosPulse
from salmonpy.distributed import ParallelPlan,SolverGroup,ParallelContext
from salmonpy.material_response import MaterialBinding,ResponseSession
from salmonpy.embedded_tddft import NativeTDDFTMaterialProvider,NativeTDDFTBackend
from salmonpy.coupled import NativeEHField,CoupledStepper

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('build_record');p.add_argument('bundle');p.add_argument('input');p.add_argument('output')
p.add_argument('--field-ranks',type=int,choices=(1,2),default=2)
p.add_argument('--material-ranks',type=int,choices=(1,2),default=2)
p.add_argument('--steps',type=int,default=64)
p.add_argument('--outer-execution-mode',choices=('checked','performance'),default='performance',help='outer A/J transport diagnostics; backend modes are separate')
p.add_argument('--matter-execution-mode',choices=('checked','performance'),default='performance',
               help='TDDFT update mode only; field and outer coupling retain their own checks')
p.add_argument('--sample-h',action='store_true',help='collect raw half-step H; requires H-enabled native ABI')
p.add_argument('--field-execution-mode',choices=('checked','performance'),default='performance')
p.add_argument('--audit',action='store_true',help='select checked mode for field, matter and coupling')
a=p.parse_args()
if a.audit:
    a.field_execution_mode=a.matter_execution_mode=a.outer_execution_mode='checked'
from mpi4py import MPI
world=MPI.COMM_WORLD
try:
    nf=a.field_ranks;nm=a.material_ranks
    if world.size!=nf+2*nm:raise ValueError('launch field-ranks + 2*material-ranks MPI ranks')
    if a.steps<1:raise ValueError('positive steps required')
    output=Path(a.output).resolve()
    if world.rank==0:
        output.mkdir(parents=True,exist_ok=False)
        print(f'Field ranks={nf}; two material groups of {nm}; two electronic states.')
        print('Memory unmeasured. Use a small supported GS first; no automatic memory limit.')
    world.Barrier()
    plan=ParallelPlan((SolverGroup('field',tuple(range(nf)),role='field'),
        SolverGroup('left',tuple(range(nf,nf+nm)),point_ids=(1,)),
        SolverGroup('right',tuple(range(nf+nm,nf+2*nm)),point_ids=(2,))))
    context=ParallelContext.create(world,plan)
    dt=.003;grid=Grid((40,40,40),(2.,2.,2.))
    points={1:(19,20,20),2:(20,20,20)}
    calculation=FDTD(Geometry(grid),(),dt,a.steps,
        source=PlaneWave(AcosPulse(.001,20.,.15),0,-16.),observations=((-1.,1.,1.),(1.,1.,1.)))
    field=None
    if context.group.role=='field':
        field=NativeEHField(context,calculation,a.build_record,output/'field',points=points,grid=(nf,1,1),execution_mode=a.field_execution_mode)
    # Each material rank enters the same native electronic state on its group.
    # Replace these provider/backend objects with a user implementation to change physics.
    provider=NativeTDDFTMaterialProvider(a.bundle,a.input,max_steps=a.steps)
    backend=NativeTDDFTBackend(a.build_record,output,decomposition=(1,nm,1,1,1),execution_mode=a.matter_execution_mode)
    binding=MaterialBinding('crystal',provider,backend)
    response=ResponseSession(context,{1:binding,2:binding},dt=dt,execution_mode=a.outer_execution_mode)
    from salmonpy.examples._field_history import FieldHistory, scratch, write_response
    coupled=CoupledStepper(response,field)
    if field is not None:
        series = FieldHistory(coupled, output, a.steps)
    if a.sample_h and world.rank == 0:
        magnetic_values = scratch(output, (a.steps, len(plan.point_ids), 3))
        magnetic_times = np.empty(a.steps)
    for index in range(a.steps):
        frame=coupled.step()
        magnetic=field.sample_magnetic_field() if a.sample_h and field is not None else None
        if world.rank==0 and magnetic is not None:
            magnetic_values[index] = magnetic.values[0]
            magnetic_times[index] = magnetic.times[0]
        if frame is not None:
            series.append(frame)
    if field is not None:
        arrays = series.finish()
    response.close()
    if field is not None:field.close()
    context.close()
    if world.rank==0:
        np.savez(output/'field_samples.npz',
                 A=arrays['A_over_c'], E=arrays['E_at_points'],
                 A_time=np.asarray([f['field_time'] + .5*dt for f in series.metadata]),
                 E_time=np.asarray([f['E_time'] for f in series.metadata]),
                 positions=field.sample_positions,point_ids=plan.point_ids,
                 **({'H':magnetic_values, 'H_time':magnetic_times} if a.sample_h else {}))
        write_response(output/'response.json', {'scheme':NativeEHField.scheme,'units':'atomic',
            'point_ids':plan.point_ids,'matter_execution_mode':a.matter_execution_mode,'timing':coupled.timing}, series)
        print(output/'response.json')
except BaseException:
    # Native failures cannot be rolled back collectively; do not enter context
    # cleanup collectives on only the failing rank before stopping this sample job.
    import traceback
    traceback.print_exc();world.Abort(1)
