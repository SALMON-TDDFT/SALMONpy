"""Explicit native mixed-layer assembly; no MPI initialization or solver startup.

Lengths are Bohr. Every electronic grid cell becomes one independent point;
LD cells stay in the field group. This is geometry/rank planning, not convergence
or memory estimation. Resolved models and user bindings are supplied explicitly.
"""
from dataclasses import dataclass, asdict, field, replace
from decimal import Decimal, ROUND_CEILING
import math
import warnings
from collections.abc import Mapping
from bisect import bisect_left
from operator import index as integer_index
import numpy as np
from .config import _copy_json, _object, _identifier, _freeze, _thaw
from .errors import InputError, InputTypeError
from .geometry import Grid, Geometry, Shape
from .fdtd import FDTD, FDTDMPI, PlaneWave, _GridObservations
from .ld import LorentzDrude
from .material_response import MaterialBinding, _BindingRuns, _supported_group_sizes
from .distributed import ParallelPlan, SolverGroup, _plan_groups, _point_ids, _rank_ids, _prefer_stripe

__all__ = ['NativeLayerAssembly', 'assemble_native_layers']


def _int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise InputError(f'{name}: integer >= {minimum} required')
    return value


@dataclass(frozen=True, slots=True, eq=False)
class _LayerCells(Mapping):
    """One-based transport order with the last grid dimension varying fastest."""
    ends: tuple
    origins: tuple
    strides: tuple

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __iter__(self):
        return iter(range(1, len(self) + 1))

    def __getitem__(self, key):
        try:
            point = integer_index(key)
        except TypeError:
            raise KeyError(key) from None
        if not 1 <= point <= len(self):
            raise KeyError(key)
        layer = bisect_left(self.ends, point)
        offset = point - 1 - (self.ends[layer - 1] if layer else 0)
        plane, row = self.strides[layer]
        x, rest = divmod(offset, plane)
        y, z = divmod(rest, row)
        i, j, k = self.origins[layer]
        return i + x, j + y, k + z


@dataclass(frozen=True)
class NativeLayerAssembly:
    calculation: FDTD
    parallel_plan: ParallelPlan
    points: Mapping
    bindings: Mapping
    field_grid: tuple
    _record: object
    _spans: tuple = ()
    # Only a regular plan generated here may be regrouped. Replacing the plan
    # explicitly (even with an equivalent regular plan) removes eligibility.
    _automatic_plan: object = field(default=None, repr=False, compare=False)

    @property
    def can_regroup(self):
        return self._automatic_plan is self.parallel_plan

    def select_material_groups(self, world):
        """Collectively finalize independent layer groups on the selected Yee grid.

        Call once before creating ParallelContext. Only rank zero reads cells.
        Preserve local plans for the subsequent exact cross-rank comparison.
        """
        decision = None
        if world.rank == 0:
            try:
                packed = False
                if self.can_regroup:
                    from ._direct_response import _grouping_costs
                    groups = _plan_groups(self.parallel_plan)
                    mask = bytearray()
                    before, after, paired = _grouping_costs(groups, self.points,
                        self.calculation.geometry.grid.counts, self.field_grid, False, pair_mask=mask)
                    packed = _prefer_stripe(before, after)
                    if _prefer_stripe(after if packed else before, paired):
                        packed = bytes(mask)
                decision = (packed, None)
            except Exception as exc:
                decision = (False, f'{type(exc).__name__}: {exc}'[:512])
        packed, error = world.bcast(decision, root=0)
        if error:
            raise InputError(error)
        return self.with_field_layout(self.field_grid, packed)

    def with_field_layout(self, grid, packed):
        """Apply a root decision locally without another ownership scan."""
        if self.field_grid != grid:
            self = replace(self, field_grid=grid, _record=_freeze(dict(self._record, field_grid=grid)))
        if not packed:
            return self
        if not self.can_regroup:
            raise InputError('automatic layer grouping differs across ranks')
        if isinstance(packed, bytes):
            from hashlib import sha256
            plan = self.parallel_plan._paired(packed)
            key = 'owner-pairs-v1-' + sha256(packed).hexdigest()
            return replace(self, parallel_plan=plan, _automatic_plan=None,
                           _record=_freeze(dict(self._record, material_grouping=key)))
        groups = _plan_groups(self.parallel_plan)
        plan = ParallelPlan.regular(field_ranks=len(_rank_ids(groups.field)),
            material_groups=groups.count-1, ranks_per_group=len(groups.ranks),
            points_per_group=len(groups.points), first_point=groups.points.start,
            first_group=groups.first, prefix=groups.prefix, name_step=groups.name_step,
            group_by_stripe=True)
        return replace(self, parallel_plan=plan, _automatic_plan=None,
                       _record=_freeze(dict(self._record, material_grouping='stripe-v1')))

    @property
    def material_grouping(self):
        return self._record.get('material_grouping')

    @property
    def required_ranks(self):
        return self._record['required_ranks']

    def point_labels(self):
        """Yield transport IDs and stable layer-relative labels in input order."""
        start = 1
        for end, name, mid, origin in self._spans:
            for point in range(start, end + 1):
                cell = self.points[point]
                label = name + '/' + ','.join(str(v-l) for v, l in zip(cell, origin))
                yield point, label
            start = end + 1

    def record(self, *, include_points=True):
        """Detached report. Omit the points key for metadata-only queries."""
        report = _thaw(self._record)
        if isinstance(report.get('observation_ids'), range):
            report['observation_ids'] = list(report['observation_ids'])
        if not include_points:
            report.pop('points', None)
        elif self._spans:
            rows = report['points']
            spans = iter(self._spans)
            end = 0
            for point, label in self.point_labels():
                if point > end:
                    end, name, mid, _ = next(spans)
                    identity = report['materials'][mid]
                rows.append(dict(transport_id=point, point_id=label, layer_id=name,
                                 material_id=mid, cell=list(self.points[point]), ranks=None,
                                 provider_identity=identity['provider_identity'],
                                 backend_identity=identity['backend_identity']))
            # Group order can differ from transport order across separated layers.
            for group in _plan_groups(self.parallel_plan):
                if group.role == 'field':
                    continue
                # Reuse integer objects, but give each detached row its own list.
                ranks = tuple(_rank_ids(group))
                for point in _point_ids(group):
                    rows[point-1]['ranks'] = list(ranks)
        return report


def _observation_ids(selection, count):
    """Select output probes independently of the complete A/J transport map."""
    if selection is None:
        return range(1, count + 1)
    if not isinstance(selection, (tuple, list, range)):
        raise InputTypeError('observation_ids must be a list, tuple or range of transport IDs')
    if isinstance(selection, range):
        if selection and (min(selection[0], selection[-1]) < 1 or max(selection[0], selection[-1]) > count):
            raise InputError('observation_ids must contain distinct valid transport IDs')
        return selection
    ids = tuple(selection)
    if any(type(p) is not int or not 1 <= p <= count for p in ids) or len(set(ids)) != len(ids):
        raise InputError('observation_ids must contain distinct valid transport IDs')
    return ids


def _check_electronic_box(boxes, index, counts, axis, source_index):
    """Check half-open bounds, preserving the first error in transport order."""
    lo, hi, _, _, name, _ = boxes[index]
    failures = []
    for d, n in enumerate(counts):
        if lo[d] < 10 or hi[d] > n - 10:
            cell = list(lo)
            if lo[d] >= 10:
                cell[d] = max(lo[d], n - 10)
            failures.append((cell, 0, 'electronic layer must stay ten cells from boundaries: '))
    if lo[axis] <= source_index + 2 and hi[axis] > source_index - 2:
        cell = list(lo)
        cell[axis] = max(lo[axis], source_index - 2)
        failures.append((cell, 1, 'electronic layer intersects source support: '))
    # Layers are consecutive positive-width slabs along axis. Only an immediate
    # neighbor can reach this slab when expanded by one cell on every face.
    for j in (index - 1, index + 1):
        if not 0 <= j < len(boxes) or boxes[j][3] != 'ld':
            continue
        lower, upper = boxes[j][:2]
        cell = [max(l, a - 1) for l, a in zip(lo, lower)]
        if all(v < min(h, b + 1) for v, h, b in zip(cell, hi, upper)):
            failures.append((cell, 2, 'electronic point requires an LD-free constitutive neighborhood: '))
    if failures:
        raise InputError(min(failures)[2] + name)


def assemble_native_layers(layout, materials, *, grid, dt, steps, source,
                           field_grid, ranks_per_point, rank_budget, points_per_group=None, model_groups=None,
                           observation_ids=None):
    """Build FDTD, point bindings and MPI plan from explicit ordered layers.

    observation_ids selects output by one-based transport ID in the supplied
    order. An empty tuple disables probes. None selects every point. A/J still uses every point.

    ``materials`` maps user IDs to LD models (including configured LD models)
    or existing MaterialBinding instances. Initial-state loaders and backend
    execution capabilities remain caller-supplied. No prepare/create is called.
    ``origin_cell`` is the first axial cell and the transverse anchor; each
    transverse interval starts at anchor - count//2. Reported cell bounds are
    authoritative, including the half-cell shift for an even transverse count.
    Null material_id means a vacuum gap. No implicit interface gap is inserted.
    model_groups maps group IDs to material-ID lists; all selected points share
    that group. ranks_per_point must agree; standard TDDFT and heterogeneous HSE use registry_model.
    """
    data = _copy_json(layout)
    _object(data, 'layout', ('schema','length_unit','axis','origin_cell','layers'))
    if data['schema'] != 'salmonpy.native-layers/1' or data['length_unit'] != 'bohr':
        raise InputError('native-layers/1 and explicit bohr lengths required')
    axis = _int(data['axis'], 'axis', 0)
    if axis > 2: raise InputError('axis must be 0,1,2')
    if not isinstance(grid, Grid) or not isinstance(source, PlaneWave):
        raise InputTypeError('Grid and PlaneWave required')
    if source.axis != axis: raise InputError('layer axis must match source propagation axis')
    if not isinstance(materials, Mapping) or not isinstance(ranks_per_point, Mapping):
        raise InputTypeError('material and ranks_per_point mappings required')
    budget = _int(rank_budget, 'rank_budget')
    if points_per_group is not None and not isinstance(points_per_group,Mapping):
        raise InputTypeError('points_per_group mapping required')
    grouping={} if points_per_group is None else dict(points_per_group)
    for mid,count in grouping.items():_int(count,'points_per_group['+str(mid)+']')
    if model_groups is not None and not isinstance(model_groups,Mapping):
        raise InputTypeError('model_groups mapping required')
    combined={} if model_groups is None else _copy_json(dict(model_groups))
    membership={}
    for name,mids in combined.items():
        _identifier(name,'model group')
        if not isinstance(mids,list) or not mids:raise InputError('nonempty material ID list required')
        for mid in mids:
            _identifier(mid,'model group material')
            if mid in membership:raise InputError('material appears in multiple model groups: '+mid)
            membership[mid]=name
    if set(membership)&set(grouping):raise InputError('model_groups and points_per_group must not overlap')
    totals={}
    origin = data['origin_cell']
    if not isinstance(origin,list) or len(origin)!=3: raise InputError('three origin_cell indices required')
    for i,v in enumerate(origin):
        _int(v,'origin_cell',0)
        if v >= grid.counts[i]: raise InputError('origin_cell outside grid')
    parallel = FDTDMPI(tuple(field_grid))
    nf = parallel.ranks
    if not isinstance(data['layers'],list) or not data['layers']: raise InputError('ordered layers required')
    transverse = [i for i in range(3) if i != axis]
    boxes=[];records=[];names=set();ld_models={};electronic={};configured_records={};needed=nf;cursor=origin[axis]
    from .builtin_materials import ConfiguredMaterial
    for item in data['layers']:
        _object(item,'layer',('id','material_id','thickness','transverse_cells'))
        name=_identifier(item['id'],'layer.id')
        if name in names: raise InputError('duplicate layer id: '+name)
        names.add(name)
        value=item['thickness']
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise InputError('finite positive thickness required')
        cells=int((Decimal(str(value))/Decimal(str(grid.spacing[axis]))).to_integral_value(rounding=ROUND_CEILING))
        widths=item['transverse_cells']
        if not isinstance(widths,list) or len(widths)!=2: raise InputError('two transverse cell counts required')
        for width in widths: _int(width,'transverse_cells')
        lo=list(origin);hi=list(origin)
        lo[axis]=cursor;hi[axis]=cursor+cells
        for i,width in zip(transverse,widths):lo[i]=origin[i]-width//2;hi[i]=lo[i]+width
        if any(l<0 or h>n for l,h,n in zip(lo,hi,grid.counts)): raise InputError('layer outside grid: '+name)
        cursor=hi[axis];mid=item['material_id'];kind='vacuum';rank_count=0
        if mid is not None:
            _identifier(mid,'material_id')
            if mid not in materials: raise InputError('unknown material ID: '+mid)
            model=materials[mid]
            if isinstance(model,ConfiguredMaterial):
                if model.material_id != mid: raise InputError('configured material ID differs from mapping key: '+mid)
                configured_records[mid]=model.record()
                model=model.model
            if isinstance(model,LorentzDrude):
                kind='ld';ld_models.setdefault(mid,model)
            elif isinstance(model,MaterialBinding):
                if model.material_record is not None and model.material_record.get('material_id') != mid:
                    raise InputError('binding material record differs from mapping ID: '+mid)
                if model.key != mid: raise InputError('binding key must equal material ID: '+mid)
                kind='electronic';rank_count=_int(ranks_per_point.get(mid),'ranks_per_point['+mid+']')
                mode=getattr(model.backend,'execution',None)
                if mode not in ('leader_only','collective'): raise InputError('backend execution declaration required')
                if mode=='leader_only' and rank_count!=1:
                    raise InputError('leader-only layer backend requires one rank per point')
                _supported_group_sizes(model.backend,rank_count,mid)
                from .embedded_tddft import NativeTDDFTBackend
                if isinstance(model.backend,NativeTDDFTBackend) and math.prod(model.backend.decomposition)!=rank_count:
                    raise InputError('TDDFT inner decomposition differs from ranks_per_point')
                width=grouping.get(mid,1)
                if width>1:
                    from .fast_hse_mpi import NativeFastHSEBackend
                    if type(model.backend) is NativeTDDFTBackend and not (model.backend.shared_model or getattr(model.backend,'registry_model',False)):
                        raise InputError('multiple TDDFT points require shared_model=True')
                    if type(model.backend) is NativeFastHSEBackend and not (model.backend.shared_model or getattr(model.backend,'registry_model',False)):
                        raise InputError('multiple HSE points require shared_model=True')
                electronic[mid]=model
                totals[mid]=totals.get(mid,0)+cells*math.prod(widths)
            else: raise InputTypeError('material must be LD or an explicit MaterialBinding: '+mid)
        records.append({**item,'kind':kind,'cells':cells,'actual_thickness':cells*grid.spacing[axis],
                        'cell_start':lo,'cell_stop':hi,'ranks_per_point':rank_count})
        boxes.append((lo,hi,mid,kind,name,rank_count))
    if set(ranks_per_point)!=set(electronic): raise InputError('rank settings required only for selected electronic materials; LD is field-local')
    if not set(grouping)<=set(electronic):
        raise InputError('points_per_group applies only to selected electronic materials')
    if not set(membership)<=set(electronic):raise InputError('model_groups require selected electronic material IDs')
    for name,mids in combined.items():
        if len({ranks_per_point[mid] for mid in mids})!=1:
            raise InputError('shared model group requires equal rank counts: '+name)
        from .embedded_tddft import NativeTDDFTBackend
        for mid in mids:
            backend=electronic[mid].backend
            if type(backend) is NativeTDDFTBackend and not getattr(backend,'registry_model',False):
                raise InputError('model_groups requires TDDFT registry_model=True')
        native=[electronic[mid].backend for mid in mids if type(electronic[mid].backend) is NativeTDDFTBackend]
        if native and len({(b.sha256,str(b.work_root)) for b in native})!=1:
            raise InputError('native registry group requires matching standard library/work root')
        from .fast_hse_mpi import NativeFastHSEBackend
        hse=[electronic[mid].backend for mid in mids if type(electronic[mid].backend) is NativeFastHSEBackend]
        for mid in mids:
            backend=electronic[mid].backend
            if type(backend) is NativeFastHSEBackend and totals[mid]>1 and not (backend.shared_model or getattr(backend,"registry_model",False)):
                raise InputError('multiple HSE points require shared_model=True')
        if hse and native:
            raise InputError('standard TDDFT and HSE require separate native groups')
        if len(hse)>1:
            if not all(getattr(b,'registry_model',False) for b in hse):
                raise InputError('multiple HSE models require registry_model=True')
            if len({(b.sha256,str(b.work_root),b.allow_symmetry) for b in hse})!=1:
                raise InputError('HSE registry group requires matching library/work root/symmetry permission')
    needed=nf+sum(ranks_per_point[mids[0]] for mids in combined.values())+sum(
        ((count+grouping.get(mid,1)-1)//grouping.get(mid,1))*ranks_per_point[mid]
        for mid,count in totals.items() if mid not in membership)
    if needed>budget:
        warnings.warn(f'required ranks {needed} exceed rank budget {budget}; continuing planning without subsampling; launch with {needed} ranks', RuntimeWarning, stacklevel=2)
    if not electronic: raise InputError('mixed assembly requires electronic points; use FDTD for LD-only calculations')
    # Validate geometry without allocating a full material-ID volume.
    coords=grid.coordinates;source_index=int(np.argmin(abs(coords[axis]-source.position)))
    shapes=[];ld_ids={mid:i+1 for i,mid in enumerate(ld_models)}
    for lo,hi,mid,kind,name,ranks in boxes:
        if kind=='ld':
            if any(l<8 or h>n-8 for l,h,n in zip(lo,hi,grid.counts)):
                raise InputError('LD layer touches absorbing boundary: '+name)
            shapes.append(Shape('box',tuple((h-l)*d for l,h,d in zip(lo,hi,grid.spacing)),
                                tuple(float((coords[i][l]+coords[i][h-1])/2) for i,(l,h) in enumerate(zip(lo,hi))),ld_ids[mid]))
    # Only skip the pending-group table when every electronic box ends
    # on a group boundary. Otherwise a group can span separated layers.
    widths_by_model = {(ranks_per_point[mid], grouping.get(mid, 1)) for mid in electronic}
    plan = automatic = None
    if not membership and len(widths_by_model) == 1:
        size, capacity = next(iter(widths_by_model))
        if all(math.prod(h-l for l,h in zip(lo,hi)) % capacity == 0
               for lo,hi,_,kind,_,_ in boxes if kind == 'electronic'):
            plan = ParallelPlan.regular(field_ranks=nf, material_groups=(needed-nf)//size,
                                        ranks_per_group=size, points_per_group=capacity,
                                        prefix='point-', first_group=1, first_point=1,
                                        name_step=capacity)
            if (len(electronic) == 1 and model_groups is None and nf > 1
                    and capacity > 1 and (needed-nf)//size > 1):
                automatic = plan
    selected = _observation_ids(observation_ids, sum(totals.values()))
    point=0;spans=[];strides=[];rank=nf
    grouped=[];pending={}
    for index, (lo,hi,mid,kind,name,ranks) in enumerate(boxes):
        if kind!='electronic': continue
        _check_electronic_box(boxes, index, grid.counts, axis, source_index)
        end = point + math.prod(h-l for l,h in zip(lo,hi))
        if plan is None:
            group_key=('models',membership[mid]) if mid in membership else ('material',mid)
            capacity = None if mid in membership else grouping.get(mid, 1)
            current = pending.get(group_key)
            while point < end:
                if current is None or (capacity is not None and len(current['points']) >= capacity):
                    group_name='models-'+membership[mid] if mid in membership else 'point-'+str(point+1)
                    current={'name':group_name,'ranks':tuple(range(rank,rank+ranks)),'points':[]}
                    pending[group_key]=current;grouped.append(current);rank+=ranks
                stop = end if capacity is None else min(end, point + capacity - len(current['points']))
                current['points'].extend(range(point + 1, stop + 1))
                point = stop
        point = end
        spans.append((point, name, mid, tuple(lo)))
        row = hi[2] - lo[2]
        strides.append(((hi[1] - lo[1]) * row, row))
    bindings = _BindingRuns(tuple(row[0] for row in spans),
                            tuple(electronic[row[2]] for row in spans))
    points = _LayerCells(bindings.ends, tuple(row[3] for row in spans), tuple(strides))
    if plan is None:
        groups = [SolverGroup('field', range(nf), role='field')]
        groups.extend(SolverGroup(item['name'],item['ranks'],point_ids=item['points']) for item in grouped)
        plan=ParallelPlan(groups)
    plan.validate(needed)
    geometry=Geometry(grid,tuple(shapes))
    observations=_GridObservations(grid, points, selected)
    calculation=FDTD(geometry,tuple(ld_models.values()),dt,steps,source=source,observations=observations)
    parallel._namelist_parts(calculation)  # validate without rendering every probe
    material_records = {mid: {'kind': 'ld', 'parameters': asdict(model.config), 'material_record': configured_records.get(mid)} for mid, model in ld_models.items()}
    for mid, binding in electronic.items():
        material_records[mid] = {'kind': 'electronic', 'provider_identity': binding.provider.identity,
                                 'backend_identity': binding.backend.identity,
                                 'material_record': _thaw(binding.material_record)}
    report={'schema':'salmonpy.native-layer-assembly/1','layout':data,'layers':records,'points':[],
            'constitutive_material_ids':ld_ids,'required_ranks':needed,'rank_budget':budget,
            'field_grid':list(parallel.grid),'length_unit':'bohr','memory_bytes':None,
            'materials':material_records,'grid':asdict(grid),'dt':calculation.dt,'steps':calculation.steps,'source':asdict(source),
            'note':'one independent electronic state per grid cell; LD stays in field group; no implicit gaps'}
    if observation_ids is not None:
        report['observation_ids'] = selected
    if model_groups is not None:report['model_groups']=combined
    if points_per_group is not None:report['points_per_group']=grouping
    return NativeLayerAssembly(calculation,plan,points,bindings,
                               tuple(parallel.grid),_freeze(report),tuple(spans),automatic)
