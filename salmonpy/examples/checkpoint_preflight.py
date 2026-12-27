"""Interactive preflight for mixed jobs. No MPI, scheduler or solver calls."""
import argparse
import math
from pathlib import Path
import re
import shlex
import sys


def add_confirmation(parser):
    parser.add_argument('--checkpoint-repartition', action='store_true',
                        help='opt into layout changes for direct checkpoints on both save and resume; '
                             'does not request a save')
    parser.add_argument('--confirm-checkpoint', required=True, choices=('yes', 'no'),
                        help='Will this job write a checkpoint? Explicit answer required.')
    parser.add_argument('--confirm-timed-checkpoint', required=True, choices=('yes', 'no'),
                        help='Will this job use elapsed time to trigger a checkpoint?')
    add_source(parser)
    parser.add_argument('--checkpoint-save-seconds', type=float, help='write and verification estimate')
    parser.add_argument('--job-limit-seconds', type=float, help='submitted job wall-time limit')
    parser.add_argument('--checkpoint-margin-seconds', type=float,
                        help='allow for launch, clock polling delay and shutdown')


def add_source(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--job-script', type=Path, help='read the submitted PJM script header')
    source.add_argument('--non-pjm', action='store_true', help='explicitly declare a non-PJM job')


def check_budget(limit, margin, estimate, interval, stop):
    for label, value in (('--checkpoint-save-seconds', estimate), ('--job-limit-seconds', limit), ('--checkpoint-margin-seconds', margin)):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{label} must be finite and positive for timed checkpoints')
    if estimate + margin >= limit:
        raise ValueError('checkpoint save and margin must fit below job limit')
    for label, seconds in (('--checkpoint-interval-seconds', interval), ('--stop-after-seconds', stop)):
        if seconds is None:
            continue
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f'{label} must be finite and positive')
        if seconds + estimate + margin >= limit:
            raise ValueError(f'{label} {seconds:g}s + save {estimate:g}s + margin {margin:g}s must be below '
                             f'job limit {limit:g}s. The job could end before publication.')


def validate_confirmation(args, *, replay=False):
    interval, stop = args.checkpoint_interval_seconds, args.stop_after_seconds
    timed = interval is not None or stop is not None
    saving = (timed or args.checkpoint_interval_steps is not None or args.save_at is not None
              or getattr(args, 'direct_save_at', None) is not None
              or (args.quarter_checkpoint and not replay))
    if getattr(args, 'checkpoint_repartition', False):
        native = hasattr(args, 'direct_resume')
        if native and (args.save_at is not None or args.resume is not None):
            raise ValueError('--checkpoint-repartition cannot be used with replay')
        if not saving and (args.direct_resume if native else args.resume) is None:
            raise ValueError('--checkpoint-repartition requires direct save or resume')
    if args.confirm_checkpoint != ('yes' if saving else 'no'):
        raise ValueError('--confirm-checkpoint must match the requested save policy')
    if args.confirm_timed_checkpoint != ('yes' if timed else 'no'):
        raise ValueError('--confirm-timed-checkpoint must match the elapsed-time options')
    if saving:
        if bool(args.job_script) == bool(args.non_pjm):
            raise ValueError('checkpoint saves require --job-script for PJM or --non-pjm elsewhere')
        check_budget(args.job_limit_seconds, args.checkpoint_margin_seconds,
                     args.checkpoint_save_seconds, interval, stop)


def pjm_limit(script):
    """Read one literal PJM elapse resource from the initial comment block."""
    limit = None
    with Path(script).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if not line.lstrip().startswith('#'):
                break
            if line.lstrip().startswith(('#SBATCH', '#PBS')):
                raise ValueError('expected PJM, found another scheduler directive')
            if not re.match(r'#PJM\s', line):
                if line.lstrip().startswith('#PJM') and 'elapse' in line:
                    raise ValueError(f'unsupported PJM directive at line {number}')
                continue
            fields = shlex.split(line[4:], comments=True)
            if not any('elapse' in field for field in fields):
                continue
            if limit is not None:
                raise ValueError(f'duplicate PJM elapse at line {number}')
            if len(fields) != 2 or fields[0] != '-L' or not re.fullmatch(
                    r'elapse=[0-9]+(?::[0-5]?[0-9]){0,2}', fields[1]):
                raise ValueError(f'expected literal PJM -L elapse at line {number}')
            limit = 0
            for part in fields[1].split('=')[1].split(':'):
                limit = 60 * limit + int(part)
    if not limit:
        raise ValueError('missing or zero PJM elapse in script header')
    return limit


def prompt(ask=input, *, job_script=None, non_pjm=False):
    """Produce explicit arguments for a job script without modifying it."""
    def answer(question):
        value = ask(question + ' [yes/no] ').strip().lower()
        if value not in ('yes', 'no'):
            raise ValueError('yes または no を明示してください')
        return value

    save = answer('このジョブでcheckpointを保存しますか？')
    timed = answer('経過時間を指定してcheckpointを保存しますか？')
    flags = ['--confirm-checkpoint', save, '--confirm-timed-checkpoint', timed]
    if save == 'no':
        if timed == 'yes':
            raise ValueError('保存なしと時間指定は併用できません')
        return flags
    if bool(job_script) == bool(non_pjm):
        raise ValueError('PJMでは --job-script、それ以外では --non-pjm を指定してください')
    seconds = None
    if timed == 'yes':
        terminate = answer('保存後にジョブを終了しますか？')
        seconds = float(ask('保存までの経過秒数（継続する場合は間隔）: '))
        flags += ['--stop-after-seconds' if terminate == 'yes' else '--checkpoint-interval-seconds', str(seconds)]
    else:
        steps = int(ask('保存間隔（正のstep数）: '))
        if steps < 1:
            raise ValueError('保存間隔は正の整数で指定してください')
        flags += ['--checkpoint-interval-steps', str(steps)]
    limit = float(ask('投入スクリプトのジョブ制限時間（秒）: '))
    if job_script is not None:
        declared = pjm_limit(job_script)
        if limit != declared:
            raise ValueError(f'job limit mismatch: entered {limit:g}s, PJM elapse {declared}s')
        flags += ['--job-script', str(Path(job_script).absolute())]
    else:
        flags += ['--non-pjm']
    estimate = float(ask('書込と検証を含む保存所要時間（秒）: '))
    margin = float(ask('起動・時刻確認の遅れ・終了の余裕（保存時間を除く秒数）: '))
    check_budget(limit, margin, estimate, seconds, None)
    flags += ['--checkpoint-save-seconds', str(estimate)]
    flags += ['--job-limit-seconds', str(limit), '--checkpoint-margin-seconds', str(margin)]
    return flags


if __name__ == '__main__':
    def ask_user(question):
        print(question, file=sys.stderr, end='', flush=True)
        return input()

    parser = argparse.ArgumentParser(description=__doc__)
    add_source(parser)
    args = parser.parse_args()
    try:
        flags = prompt(ask_user, job_script=args.job_script, non_pjm=args.non_pjm)
    except (EOFError, ValueError, OSError) as exc:
        sys.exit(f'確認未完了: {exc}')
    print(shlex.join(flags))
