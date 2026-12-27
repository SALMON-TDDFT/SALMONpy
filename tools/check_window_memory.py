"""macOS process-local diagnostics for the fixed synthetic writer test only."""
import ctypes as c
import gc
import json
import sys
import tracemalloc

import numpy as np


class Stats(c.Structure):
    _fields_ = [('blocks', c.c_uint), ('used', c.c_size_t),
                ('high', c.c_size_t), ('reserved', c.c_size_t)]


class MemoryProbe:
    columns = ('rss', 'malloc_used', 'malloc_reserved', 'malloc_blocks',
               'python_blocks', 'traced_live', 'traced_peak', 'trace_bookkeeping')

    def __init__(self, proc, count, trace):
        if sys.platform != 'darwin' or tracemalloc.is_tracing():
            raise RuntimeError('requires a fresh macOS test process')
        lib = c.CDLL(None)
        self.stats = Stats()
        self.query = lib.malloc_zone_statistics
        self.query.argtypes = [c.c_void_p, c.POINTER(Stats)]
        self.query.restype = None
        self.relieve = lib.malloc_zone_pressure_relief
        self.relieve.argtypes = [c.c_void_p, c.c_size_t]
        self.relieve.restype = c.c_size_t
        self.proc = proc
        self.trace = trace
        self.data = np.full((count, 3, len(self.columns)), -1, dtype=np.int64)
        self.end = np.full((4, len(self.columns)), -1, dtype=np.int64)
        self.sample(self.end[0])
        if trace:
            tracemalloc.start(1)

    def sample(self, row):
        live, peak = tracemalloc.get_traced_memory()
        self.query(None, c.byref(self.stats))
        row[:] = (self.proc.memory_info().rss, self.stats.used, self.stats.reserved,
                  self.stats.blocks, sys.getallocatedblocks(), live, peak,
                  tracemalloc.get_tracemalloc_memory() if self.trace else 0)

    def finish(self, root, rank):
        # Intervene only after the last measured save, never during the series.
        self.sample(self.end[0])
        unreachable = gc.collect()
        self.sample(self.end[1])
        if self.trace:
            tracemalloc.stop()
        self.sample(self.end[2])
        released = self.relieve(None, 0)
        self.sample(self.end[3])
        with (root/f'memory-{rank}.json').open('x', encoding='utf-8') as stream:
            json.dump(dict(rank=rank, trace=self.trace, columns=self.columns,
                           stages=['before', 'written', 'cleanup'], samples=self.data.tolist(),
                           final_stages=['last', 'gc', 'trace_off', 'pressure_relief'],
                           final=self.end.tolist(), unreachable=unreachable,
                           allocator_reported_release=released), stream)
