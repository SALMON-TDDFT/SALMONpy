"""Python subprocesses must find the selected package without shell setup."""
import os
from pathlib import Path
import subprocess


def run_source_python(*args, **kwargs):
    env = dict(os.environ if kwargs.get('env') is None else kwargs['env'])
    import salmonpy
    root = str(Path(salmonpy.__file__).resolve().parent.parent)
    previous = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = root + (os.pathsep + previous if previous else '')
    if (kwargs.get('text') or kwargs.get('universal_newlines')
            or kwargs.get('encoding') is not None or kwargs.get('errors') is not None):
        kwargs['encoding'] = kwargs.get('encoding') or 'utf-8'
        env.setdefault('PYTHONIOENCODING', kwargs['encoding'])
    kwargs['env'] = env
    return subprocess.run(*args, **kwargs)


def check_source_python_output(*args, **kwargs):
    return run_source_python(*args, stdout=subprocess.PIPE, check=True, **kwargs).stdout
