"""Stage test-only adapters for tools/build_fast_hse_mpi.py in a fresh external tree."""
from pathlib import Path
import shutil
import sys


def control_source(rt):
    source = (rt/'time_evolution_step.f90').read_text(encoding='utf-8')
    start = source.rindex('#ifdef USE_HSE', 0, source.index('call exx_taylor_stage(0'))
    outer = source[start:source.index('#if defined(USE_HSE)', start)]
    predictor = source.split('  subroutine predictor_corrector\n',1)[1].split('  end subroutine predictor_corrector',1)[0]
    # The declaration bounds also need the host grid and local ownership.
    bind = """    associate(system=>ctx%system,nspin=>ctx%system%nspin,stencil=>ctx%stencil,srg=>ctx%srg,ppg=>ctx%ppg, &
      xc_func=>ctx%xc_func,rho_jm=>ctx%rho_jm,Vpsl=>ctx%Vpsl)
"""
    def wrap(name, body):
        return (' subroutine '+name+'(mg,info)\n use structures\n implicit none\n'
                ' type(s_rgrid),intent(in)::mg\n type(s_parallel_info),intent(in)::info\n'
                + body + '\n end subroutine\n')
    outer = outer.replace('call predictor_corrector','call predictor_corrector(mg,info)')
    outer = outer.replace('call time_evolution_half_step_etrs',"error stop 'unexpected ETRS'")
    outer = outer.replace('call timer_end(LOG_CALC_TIME_PROPAGATION)','').replace('call nvtxEndRange','')
    predictor = predictor.replace('1:system%nspin','1:ctx%system%nspin')
    predictor = predictor.replace('    implicit none','').replace('    call nvtxStartRange',bind+'    call nvtxStartRange')
    for name, stub in [('hartree','Vh%f=0'), ('exchange_correlation','call synthetic_xc()')]:
        line, = [line for line in predictor.splitlines() if line.strip().startswith('call '+name+'(')]
        predictor = predictor.replace(line,'      '+stub)
    return (wrap('control',bind+outer+'    end associate') +
            wrap('predictor_corrector',predictor+'    end associate'))


def stage(dst):
    root = Path(__file__).resolve().parents[1]
    dst = dst.resolve()
    if dst.is_relative_to(root):
        raise ValueError('use a fresh external directory')
    dst.mkdir()
    tools = dst/'tools'
    tools.mkdir()
    for name in ('build_fast_hse_mpi.py','build_embedded_tddft.py','check_forbidden_eigensolvers.py'):
        shutil.copyfile(root/'tools'/name, tools/name)
    adapters = dst/'salmonpy/native_adapters'
    shutil.copytree(root/'salmonpy/native_adapters', adapters)
    for name, symbol in [('tddft_context','soc_stage_probe'),('fast_hse_mpi','sp_soc_stage_test')]:
        path = adapters/(name+'.f90')
        src = path.read_text(encoding='utf-8')
        code = (root/'tests/runtime'/(symbol+'.inc')).read_text(encoding='utf-8')
        if symbol == 'soc_stage_probe':
            rt = root/'runtime/sources/solver/src/rt'
            t = (rt/'taylor.f90').read_text(encoding='utf-8')
            t = t[t.index('subroutine taylor('):t.index('end subroutine taylor')+len('end subroutine taylor')]
            t = t.replace('  use hamiltonian, only: hpsi', '')
            for a,b in [('tspsi_in','sshtpsi'), ('sshtpsi','tspsi_in')]:
                call = f'call hpsi({a},{b},info,mg,V_local,system,stencil,srg,ppg)'
                if t.count(call) != 1:
                    raise ValueError('review Taylor operator interface')
                t = t.replace(call, f'call synthetic_operator({a},{b},nn)')
            extra = (root/'tests/runtime/soc_control_probe.inc').read_text(encoding='utf-8')
            code += extra.replace('! INSERT_CONTROL', control_source(rt))
            code = code.replace('! INSERT_TAYLOR', t)
            symbol += ',soc_control_probe'
        else:
            symbol += '_v2,sp_soc_thermal_test'
        start = src.index('\n private\n')
        src = src[:start] + '\n public :: ' + symbol + src[start:]
        end = src.lower().rindex('\nend module')
        path.write_text(src[:end]+'\n'+code+src[end:],encoding='utf-8')


if __name__=='__main__':
    stage(Path(sys.argv[1]))
