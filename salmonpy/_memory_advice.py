"""Advisory estimates for the ordinary mixed fixture; never physics admission."""
import hashlib
import json
import tempfile
import math
import warnings
from pathlib import Path
from .errors import InputError
from .memory import (_aggregate_estimates, _estimate_row, _root_diagnostic,
                     MemoryEstimate, MemoryReport, MemoryBudgetWarning, memory_advice, process_memory)

RESERVE=128*2**20


_BLOCK = 1024
_ESTIMATE_TAG = 27149


def _estimate_blocks(world, row):
    """Share equal metadata within a packet, including across relay boundaries."""
    error, estimate, budget, label, warn = row
    if error is None:
        values = (estimate.live_bytes, estimate.candidate_bytes, estimate.reserve_bytes)
        metadata = (None, estimate.basis, estimate.unknown, budget, label, warn)
    else:
        values = (None, None, None)
        metadata = (error, None, (), None, None, None)

    for live, candidate, reserve, fields in _relay_rows(world, (*values, metadata)):
        error, basis, unknown, budget, label, warn = fields
        estimate = None if error is not None else MemoryEstimate(
            live, candidate, reserve, basis, unknown)
        yield error, estimate, budget, label, warn


def _send_rows(world, block, dest):
    # Pickle memoizes by identity. Independently received equal tuples need
    # one shared object per value before the next hop. Avoid a table for leaves.
    if len(block) > 1:
        shared = {}
        for index, (live, candidate, reserve, fields) in enumerate(block):
            canonical = shared.setdefault(fields, fields)
            if canonical is not fields:
                block[index] = live, candidate, reserve, canonical
    world.ssend(block, dest=dest, tag=_ESTIMATE_TAG)


def _relay_rows(world, row):
    """Limit relays to two local hops outside the writer's own block."""
    rank = world.rank
    block = [row]
    if rank >= _BLOCK:
        # Contiguous teams keep rank order and bound local fan-in. Only
        # the block leader forwards the combined estimates to the writer.
        start = rank - rank % _BLOCK
        stop = min(start + _BLOCK, world.size)
        width = math.isqrt(_BLOCK - 1) + 1
        leader = rank - (rank - start) % width
        if rank != leader:
            _send_rows(world, block, leader)
            return
        for source in range(rank + 1, min(rank + width, stop)):
            block.extend(world.recv(source=source, tag=_ESTIMATE_TAG))
        if rank != start:
            _send_rows(world, block, start)
            return
        for source in range(start + width, stop, width):
            block.extend(world.recv(source=source, tag=_ESTIMATE_TAG))
        _send_rows(world, block, 0)
        return

    # Keep logarithmic fan-in at rank zero. The first block is full
    # because this path is selected only above the block threshold.
    stride = 1
    while stride < _BLOCK:
        if rank & stride:
            _send_rows(world, block, rank-stride)
            return
        if rank + stride < min(_BLOCK, world.size):
            block.extend(world.recv(source=rank+stride, tag=_ESTIMATE_TAG))
        stride *= 2
    yield from block
    del block
    for source in range(_BLOCK, world.size, _BLOCK):
        yield from world.recv(source=source, tag=_ESTIMATE_TAG)


class _Details:
    """Replayable details for publication and retry, bounded in memory."""

    def __init__(self):
        self.file = tempfile.SpooledTemporaryFile(max_size=262144)
        self.digest = hashlib.sha256()
        self.count = 0
        self.error = None

    def append(self, value):
        if isinstance(value, MemoryEstimate):
            value = MemoryReport._rank_dict(value)
        if self.error is None:
            try:
                line = json.dumps(value).encode() + b'\n'
                if self.file.write(line) != len(line):
                    raise OSError('short memory detail write')
                self.digest.update(line)
            except OSError as exc:
                self.error = str(exc)
        self.count += 1

    def __len__(self):
        return self.count

    def encoded(self):
        self.file.seek(0)
        digest = hashlib.sha256()
        for line in self.file:
            digest.update(line)
            yield line.rstrip(b'\n')
        if digest.digest() != self.digest.digest():
            raise OSError('temporary memory details changed')


class _MemoryLog(list):
    """Mixed-run summaries and the identity of the last published JSON prefix."""

    def __init__(self):
        super().__init__()
        self.digest = None
        self.pending = []

    def publish(self, path):
        path = Path(path)
        digest = hashlib.sha256()
        output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        temp = Path(output.name)
        try:
            with output:
                def emit(data):
                    output.write(data)
                    digest.update(data)

                if self.digest is None:
                    emit(b'{"schema":"salmonpy.memory-log/1","reports":[')
                else:
                    # Copy only a previously published prefix from this run.
                    with path.open('rb') as previous:
                        remaining = previous.seek(0, 2) - 3
                        previous.seek(0)
                        while remaining > 0:
                            block = previous.read(min(remaining, 65536))
                            if not block:
                                raise ValueError('truncated memory log')
                            emit(block)
                            remaining -= len(block)
                        if previous.read(4) != b"]}\n" or digest.digest() != self.digest:
                            raise ValueError('memory log changed since publication')
                    emit(b',')
                for index, (report, summary) in enumerate(self.pending):
                    if index:
                        emit(b',')
                    metadata = report._metadata()
                    for key in ('report_write_errors', 'report_write_warning_error'):
                        if key in summary:
                            metadata[key] = summary[key]
                    emit(json.dumps(metadata).encode()[:-1])
                    for key, values in (('unknown', report.unknown), ('ranks', report.ranks)):
                        emit(b',"' + key.encode() + b'":[')
                        encoded = isinstance(values, _Details)
                        for n, value in enumerate(values.encoded() if encoded else values):
                            if n:
                                emit(b',')
                            if encoded:
                                emit(value)
                                continue
                            item = report._rank_dict(value) if key == 'ranks' else value
                            emit(json.dumps(item).encode())
                        emit(b']')
                    emit(b'}')
                output.write(b"]}\n")
            temp.replace(path)
            self.digest = digest.digest()
            # Replacement committed the batch. Never retry it on a close error.
            published, self.pending = self.pending, []
            for report, summary in published:
                if isinstance(report.ranks, _Details):
                    for detail in (report.ranks, report.unknown):
                        try:
                            detail.file.close()
                        except OSError as exc:
                            summary.setdefault('detail_cleanup_errors', []).append(str(exc))
        finally:
            temp.unlink(missing_ok=True)


def _record(world, local, budget, label, records, path):
    """Gather estimates on the writer and distribute only summaries."""
    if not (hasattr(world,'gather') and hasattr(world,'bcast')):
        report=memory_advice(local,budget_bytes=budget,comm=world,label=label)
        return _append_report(world,report,records,path)

    row = _estimate_row(local,budget,label,True)
    # All members must select the same transport even with writer-only paths.
    blocked = getattr(world,'size',0) > _BLOCK
    spool = blocked and isinstance(records, _MemoryLog) and path is not None
    if blocked:
        rows = _estimate_blocks(world, row)
        if world.rank:
            # Run the sender side of the generator before the result broadcast.
            next(rows, None)
    else:
        rows = world.gather(row,root=0)
    outcome=report=None
    if world.rank==0:
        try:
            if spool:
                storage = (_Details(), _Details())
                try:
                    report = _aggregate_estimates(rows,0,storage=storage)
                except Exception:
                    for detail in storage:
                        detail.file.close()
                    raise
            else:
                report=_aggregate_estimates(rows,0)
                if not blocked:
                    del rows
            _append_report(None,report,records,path)
            summary={k:v for k,v in records[-1].items()
                     if k not in ('schema','ranks','unknown')}
            # A warning promoted to an exception can contain every rank's reasons.
            if summary['warning_error'] and len(summary['warning_error'])>1024:
                summary['warning_error']=report.warning_error[:1024]+'…'
            summary['unknown_count']=len(report.unknown)
            outcome=(None,summary)
        except Exception as exc:
            # Peers must leave the broadcast even when aggregation fails.
            if blocked:
                # Drain synchronous senders even on an invalid early rank.
                for _ in rows:
                    pass
            outcome=(str(exc),None)
    error,summary=world.bcast(outcome,root=0)
    if error is not None:
        raise InputError(error)
    if world.rank!=0:
        records.append(summary)
    return None if spool else report


def _append_report(world,report,records,path):
    writer=world is None or world.rank==0
    streaming = isinstance(records, _MemoryLog) and path is not None
    record=report._metadata() if streaming else report.to_dict()
    if streaming:
        del record['schema']
        record['unknown_count']=len(report.unknown)
        if record['warning_error'] and len(record['warning_error'])>1024:
            record['warning_error']=record['warning_error'][:1024]+'…'
    records.append(record)
    error=None
    if writer and path is not None:
        try:
            if streaming:
                if isinstance(report.ranks, _Details):
                    failure = report.ranks.error or report.unknown.error
                    if failure is not None:
                        report.ranks.file.close()
                        report.unknown.file.close()
                        raise OSError('temporary details unavailable, cannot retry: '+failure)
                records.pending.append((report,record))
                records.publish(path)
            else:
                Path(path).write_text(json.dumps({'schema':'salmonpy.memory-log/1','reports':records},indent=2)+'\n', encoding='utf-8')
        except Exception as exc:
            error=type(exc).__name__+': '+str(exc)
    error=_root_diagnostic(world,error)
    if error:
        record['report_write_errors']=[error]
        if writer:
            try:
                warnings.warn('memory advice file unavailable; continuing: '+str(error),MemoryBudgetWarning,stacklevel=2)
            except Exception as exc:
                record['report_write_warning_error']=type(exc).__name__+': '+str(exc)
    return report


def initial_advice(world,context,calculation,bundle,field_grid,model,budget,records,path,*,kind,protected_steps=False):
    rss,basis=process_memory()
    unknown=('initialization workspaces and future solver allocations are not fully modeled',)
    if protected_steps:
        unknown+=('whole-step and per-component recovery backups coexist; native extra memory is not calibrated',)
    try:
        if context.group.role=='field':
            counts=calculation.geometry.grid.counts
            local=[math.ceil(n/p)+8 for n,p in zip(counts,field_grid)]
            poles=max((len(m.strength) for m in calculation.materials if hasattr(m,'strength')),default=0)
            storage=math.prod(local)*(2048+256*poles)
            basis+='; field heuristic: halo8, (2048+256*max_poles) bytes/cell'
        elif kind=='sbe-point':
            nb,nk=model.eigen.shape
            storage=8*(16*nb*nb*nk+48)
            basis+='; SBE dense state/model allowance'
        else:
            directory=Path(bundle)/'data_for_restart'
            files=list(directory.glob('*wfn*.bin'))
            if not files:
                raise OSError('wavefunction input sizes unavailable')
            storage=8*sum(p.stat().st_size for p in files)
            basis+='; electronic heuristic: 8*whole input wavefunction bytes per rank'
        if context.group.role!='field':
            storage*=len(context.group.point_ids)
            basis+='; local states='+str(len(context.group.point_ids))
        live=None if rss is None else rss+storage
        estimate=MemoryEstimate(live,4*storage,RESERVE,basis,
            unknown)
    except Exception as exc:
        estimate=MemoryEstimate(rss,None,RESERVE,basis,('initial estimate unavailable: '+str(exc),))
    return _record(world,estimate,budget,'mixed_initial_plan',records,path)


def live_advice(world,budget,records,path,*,children=False,label='mixed_initialized'):
    rss,basis=process_memory()
    return _record(world,MemoryEstimate(rss,0,RESERVE,basis,('child worker memory excluded',) if children else ()),budget,label,records,path)


def restore_advice(world,coupled,root,data,*,frame_bytes=0,electronic_root=None,source_rank=None,grouped=False,field_root=None,field_shards=None):
    """Four payload copies plus Python decoding and reserve, above observed RSS.

    This is a heuristic, not a proven bound on the native heap. Actual payload
    parsing/verification belongs to the scientific checkpoint path, not this probe.
    """
    records=getattr(coupled,'memory_reports',None)
    enabled=world.allgather(records is not None)
    if not any(enabled):
        return None
    if records is None:
        records=[]
        coupled.memory_reports=records
    from ._coupled_checkpoint import _state_filename
    if electronic_root is None:
        electronic_root = root
    r=coupled.response
    rss,basis=process_memory()
    unknown=[]
    try:
        payload=0;snapshots=0
        owner = world.rank if source_rank is None else source_rank
        if coupled.field is not None:
            directory = root if field_root is None else field_root
            name = (field_shards[r.context.solver_comm.rank % len(field_shards)]
                    if field_shards else f'field-{owner}.bin')
            payload += (directory / name).stat().st_size
        for point,state in r.states.items():
            if hasattr(state,'_process'):
                unknown.append('child worker memory excluded')
            if hasattr(state,'native'):
                payload+=(electronic_root/_state_filename(r,point,owner)).stat().st_size
            elif getattr(state,'checkpoint_protocol',None)=='salmonpy.direct-state/1':
                payload+=(electronic_root/_state_filename(r,point,owner)).stat().st_size
            else:
                raw=state._raw
                if hasattr(raw,'_initial'):
                    nb,nk=raw._initial.eigen.shape
                    snapshots+=8*(16*nb*nb*nk+48)
                else:
                    snapshots+=12*len(raw._material.config.strength)*3*8
        if grouped:
            from ._checkpoint_inventory import read_rank_record
            metadata = read_rank_record(root, owner, length_only=True)
        else:
            metadata=(root/f'rank-{owner}.json').stat().st_size
        if coupled.field is not None:
            metadata+=(root/'frames.json').stat().st_size
            payload+=frame_bytes
        extra=4*payload+32*metadata+snapshots
        estimate=MemoryEstimate(rss,extra,RESERVE,basis+'; extra=4*payload('+str(payload)+')+32*JSON('+str(metadata)+')+snapshots('+str(snapshots)+') bytes',tuple(unknown))
    except Exception as exc:
        estimate=MemoryEstimate(rss,None,RESERVE,basis,tuple(unknown)+('candidate estimate unavailable: '+str(exc),))
    return _record(world,estimate,getattr(coupled,'memory_budget_bytes',None),
                   'mixed_protected_restore',records,getattr(coupled,'memory_report_path',None))
