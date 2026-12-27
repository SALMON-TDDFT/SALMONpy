import unittest
import numpy as np
from salmonpy.errors import InputError
from salmonpy.timing import TimeSpec, InputPort, OutputPort

class FieldInputTests(unittest.TestCase):
    def setUp(self):
        from salmonpy.field_input import FieldValue, FieldPacket, FieldContract, FieldAdapter
        self.Value,self.Packet,self.Contract,self.Adapter=FieldValue,FieldPacket,FieldContract,FieldAdapter

    def value(self, value=(1.,0,0), **kwargs):
        return self.Value(value,time=kwargs.pop('time',.1),position=kwargs.pop('position',(0,0,0)),unit=kwargs.pop('unit','E:au'),**kwargs)

    def contract(self, ports=None, **kwargs):
        return self.Contract(TimeSpec(.1,ports or (InputPort('E'),),(OutputPort('j'),)),
                             units=kwargs.pop('units',{'E':'E:au'}),position=(0,0,0),
                             gauge=kwargs.pop('gauge','length'),**kwargs)

    def test_values_copy_and_none_is_not_zero(self):
        a=np.ones(3);value=self.value(a);a[:]=3
        np.testing.assert_array_equal(value.value,[1,1,1])
        with self.assertRaises(ValueError):value.value[0]=3
        with self.assertRaises(InputError):self.contract().validate(self.Packet(A=self.value(unit='A/c:au')),step_index=1)
        self.contract().validate(self.Packet(E=self.value((0,0,0))),step_index=1)

    def test_transport_performance_preserves_ownership_and_metadata(self):
        a=np.array([np.nan,1.,2.])
        with self.assertRaises(InputError):
            self.Value._from_transport(a,time=.1,position=(0,0,0),unit='E:au',checked=True)
        value=self.Value._from_transport(a,time=.1,position=(0,0,0),unit='E:au',checked=False)
        a[:]=0
        self.assertTrue(np.isnan(value.value[0]))
        with self.assertRaises(ValueError):value.value.setflags(write=True)
        self.contract().validate(self.Packet(E=value),step_index=1)
        with self.assertRaises(InputError):
            self.Value._from_transport([1.,2.],time=.1,position=(0,0,0),unit='E:au',checked=False)

    def test_metadata_and_numeric_rejection(self):
        for value in ([1j,0,0],[True,False,False],[np.nan,0,0],['1','0','0']):
            with self.subTest(value=value),self.assertRaises(InputError):self.value(value)
        for kwargs in ({'time':True},{'time':.2},{'position':(1,0,0)},{'unit':'H:SI'},{'sampling':'interval_average'}):
            with self.subTest(kwargs=kwargs),self.assertRaises(InputError):
                self.contract().validate(self.Packet(E=self.value(**kwargs)),step_index=1)

    def test_staggered_h_and_custom_callback(self):
        contract=self.contract((InputPort('E'),InputPort('H',offset='1/2',unit='SI:A/m')),units={'E':'E:au','H':'SI:A/m'},gauge='custom')
        packet=self.Packet(E=self.value(),H=self.value(time=.15,unit='SI:A/m'))
        class State:
            def step_fields(self,fields):return fields.E.value+fields.H.value
        adapter=self.Adapter(State(),contract)
        np.testing.assert_array_equal(adapter.step_fields(packet),[2,0,0])
        self.assertEqual(adapter.step_index,1)

    def test_project_only_material_vector_potential(self):
        class State:
            _current_projector = np.diag([0.,0.,1.])
            def step(self, value):
                return value
        contract = self.contract((InputPort('A'),),units={'A':'A/c:au'},gauge='velocity')
        adapter = self.Adapter(State(),contract,legacy_quantity='A')
        field = self.value([1.,2.,3.],unit='A/c:au')
        np.testing.assert_array_equal(adapter.step_fields(self.Packet(A=field)),[0,0,3])
        np.testing.assert_array_equal(field.value,[1,2,3])
        electric = self.Adapter(State(),self.contract(),legacy_quantity='E')
        np.testing.assert_array_equal(electric.step_fields(self.Packet(E=self.value())),[1,0,0])

    def test_legacy_and_failure_contract(self):
        class State:
            def __init__(self):self.calls=0
            def step(self,value):self.calls+=1;return value.copy()
        state=State();adapter=self.Adapter(state,self.contract(),legacy_quantity='E')
        with self.assertRaises(InputError):adapter.step_fields(self.Packet())
        self.assertEqual(state.calls,0)
        np.testing.assert_array_equal(adapter.step_fields(self.Packet(E=self.value())),[1,0,0])
        class Broken:
            def step(self,value):raise RuntimeError('backend')
        adapter=self.Adapter(Broken(),self.contract(),legacy_quantity='E')
        with self.assertRaises(RuntimeError):adapter.step_fields(self.Packet(E=self.value()))
        with self.assertRaises(InputError):adapter.step_fields(self.Packet(E=self.value()))

    def test_gauge_and_port_declarations(self):
        with self.assertRaises(InputError):self.contract(gauge='velocity')
        with self.assertRaises(InputError):self.contract(units={'E':'E:au','H':'H:au'})
        with self.assertRaises(InputError):self.contract((InputPort('j'),),units={'j':'j:au'},gauge='custom')
        with self.assertRaises(InputError):self.Adapter(object(),self.contract(),legacy_quantity='H')

    def test_legacy_rejects_noncanonical_units_and_staggering(self):
        class State:
            def step(self,value):return value
        for contract in (self.contract((InputPort('E',unit='SI:V/m'),),units={'E':'SI:V/m'}),
                         self.contract((InputPort('E',offset='1/2'),))):
            with self.assertRaises(InputError):self.Adapter(State(),contract,legacy_quantity='E')

    def test_undeclared_fields_are_not_forwarded(self):
        class State:
            def step_fields(self,packet):
                assert packet.H is None
                return packet.E.value
        adapter=self.Adapter(State(),self.contract())
        adapter.step_fields(self.Packet(E=self.value(),H=self.value(unit='anything',time=99)))

    def test_native_ld_and_sbe_exact_legacy_parity(self):
        import tempfile
        from pathlib import Path
        from salmonpy.ld import LorentzDrude
        from salmonpy.builtin_materials import builtin_material_registry,material_from_catalog
        from salmonpy.config import resolve_materials
        if __package__:
            from .test_builtin_materials import sbe_files
        else:
            from test_builtin_materials import sbe_files
        ld=LorentzDrude(plasma_frequency=.5,strength=[1.],resonance=[.3],damping=[.1])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            catalog=resolve_materials(sbe_files(root),registry=builtin_material_registry(),base_directory=root)
            sbe=material_from_catalog(catalog,'silicon',base_directory=root)
            for model,q,unit,gauge in ((ld,'E','E:au','phenomenological'),(sbe,'A','A/c:au','velocity')):
                with model.new_state(dt=.1) as direct,model.new_state(dt=.1) as wrapped:
                    timing=TimeSpec(.1,(InputPort(q),),(OutputPort('j'),))
                    contract=self.Contract(timing,units={q:unit},position=(0,0,0),gauge=gauge)
                    adapter=self.Adapter(wrapped,contract,legacy_quantity=q)
                    for n in range(1,5):
                        value=[n*.0001,0,0]
                        expected=direct.step(value)
                        actual=adapter.step_fields(self.Packet(**{q:self.value(value,time=n*.1,unit=unit)}))
                        np.testing.assert_array_equal(actual,expected)

    def test_custom_explicit_metadata_must_match(self):
        class Wrong:
            timing=TimeSpec(1.,(InputPort('H'),),(OutputPort('j'),))
            dt=1.;time=0.
            def step_fields(self,packet):return packet
        with self.assertRaises(InputError):self.Adapter(Wrong(),self.contract())

    def test_custom_clock_offset_and_poststep_check(self):
        timing=TimeSpec(.1,(InputPort('E'),),(OutputPort('j'),),clock_offset='1/2')
        contract=self.Contract(timing,units={'E':'E:au'},position=(0,0,0),gauge='length')
        class State:
            dt=.1;time=.05
            def step_fields(self,packet):self.time+=.1;return packet.E.value
        state=State();state.timing=timing
        adapter=self.Adapter(state,contract)
        adapter.step_fields(self.Packet(E=self.value(time=.15)))
        state.step_fields=lambda packet: packet.E.value  # Broken backend stops its clock.
        with self.assertRaises(InputError):adapter.step_fields(self.Packet(E=self.value(time=.25)))
        with self.assertRaises(InputError):adapter.step_fields(self.Packet(E=self.value(time=.25)))


class ElectricIntegrationTests(unittest.TestCase):
    def test_explicit_sampling_initial_value_and_restart(self):
        from salmonpy.field_input import ElectricToVectorPotential, FieldValue
        for sampling in ('endpoints','midpoint'):
            kwargs={'initial_E':(2.,-1.,.5)} if sampling=='endpoints' else {}
            state=ElectricToVectorPotential(dt=.1,initial_A=(1.,2.,3.),position=(.2,.3,.4),
                                           time0=7.,sampling=sampling,**kwargs)
            for n in range(1,6):
                t=7.+(n if sampling=='endpoints' else n-.5)*.1
                result=state.step(FieldValue((2.,-1.,.5),time=t,position=(.2,.3,.4),unit='E:au'))
                np.testing.assert_allclose(result.value,np.array([1.,2.,3.])-n*.1*np.array([2.,-1.,.5]),atol=2e-15)
                self.assertEqual(result.time,7.+n*.1)
                self.assertEqual(result.unit,'A/c:au')
                if n==2:token=state.snapshot()
            expected=state.A.copy();state.restore(token)
            for n in range(3,6):
                t=7.+(n if sampling=='endpoints' else n-.5)*.1
                state.step(FieldValue((2.,-1.,.5),time=t,position=(.2,.3,.4),unit='E:au'))
            np.testing.assert_array_equal(state.A,expected)
            before=state.A.copy()
            for bad in (FieldValue((1.,0.,0.),time=9.,position=(.2,.3,.4),unit='E:au'),
                        FieldValue((1.,0.,0.),time=7.55,position=(0,0,0),unit='E:au')):
                with self.assertRaises(InputError):state.step(bad)
                np.testing.assert_array_equal(state.A,before)
            with self.assertRaises(ValueError):state.A.setflags(write=True)
        with self.assertRaises(InputError):ElectricToVectorPotential(dt=.1,sampling='endpoints')

    def test_circular_field_second_order_and_sbe_connection(self):
        from salmonpy.field_input import ElectricToVectorPotential, FieldValue, FieldPacket, FieldContract, FieldAdapter
        from salmonpy.sbe import SBEInitialState
        from pathlib import Path
        errors=[]
        for dt in (.1,.05):
            integrate=ElectricToVectorPotential(dt=dt,sampling='endpoints',initial_E=(1.,0.,0.))
            with np.load(Path(__file__).with_name("sbe_reference.npz")) as data:
                model=SBEInitialState(**{k:data[k] for k in ("eigen","momentum","nonlocal_velocity","weights","lattice")},electrons=2)
            with model.new_state(dt=dt) as state, model.new_state(dt=dt) as direct:
                adapter=FieldAdapter(state,FieldContract(state.timing,units={'A':'A/c:au'},
                                     position=(0.,0.,0.),gauge='velocity'),legacy_quantity='A')
                for n in range(1,round(1/dt)+1):
                    t=n*dt
                    A=integrate.step(FieldValue((np.cos(t),np.sin(t),0.),time=t,position=(0,0,0),unit='E:au'))
                    adapter.step_fields(FieldPacket(A=A));direct.step(A.value)
                    np.testing.assert_array_equal(state.current,direct.current)
                errors.append(np.linalg.norm(integrate.A-[-np.sin(1.),np.cos(1.)-1.,0.]))
        self.assertGreater(errors[0]/errors[1],3.9)
        self.assertLess(errors[0]/errors[1],4.1)

    def test_fortran_rejects_nonfinite_and_overflow_without_commit(self):
        import ctypes as c
        from salmonpy._material_handles import kernel_function
        from salmonpy.field_input import ElectricToVectorPotential, FieldValue
        from salmonpy.errors import NumericalError, SnapshotError
        fn=kernel_function('sp_field_integrate_e',[c.c_double,c.c_int]+[c.c_void_p]*4)
        for index in range(3):
            for bad in (np.nan,np.inf,-np.inf):
                for selected in range(3):
                    arrays=[np.zeros(3) for _ in range(3)];arrays[selected][index]=bad
                    output=np.full(3,123.)
                    self.assertEqual(fn(.1,1,*(a.ctypes.data for a in arrays),output.ctypes.data),1)
                    np.testing.assert_array_equal(output,[123.]*3)
        state=ElectricToVectorPotential(dt=2.,sampling='midpoint')
        before=state.snapshot()
        with self.assertRaises(NumericalError):
            state.step(FieldValue([np.finfo(float).max,0.,0.],time=1.,position=(0,0,0),unit='E:au'))
        self.assertEqual(state.step_index,0);np.testing.assert_array_equal(state.A,[0.]*3)
        other=ElectricToVectorPotential(dt=2.,sampling='midpoint')
        with self.assertRaises(SnapshotError):other.restore(before)
        accepted=state.step(FieldValue([1.,0.,0.],time=1.,position=(0,0,0),unit='E:au'))
        np.testing.assert_array_equal(accepted.value,[-2.,0.,0.])


class FieldPortMetadataTests(unittest.TestCase):
    def test_declared_metadata_matches_point_packet_and_hamiltonian_gauge(self):
        from salmonpy.field_input import FieldContract
        for quantity, metadata, units, gauge in (
            ('E', {'unit': 'SI:V/m'}, {'E': 'E:au'}, 'length'),
            ('E', {'axes': ('point', 'xyz')}, {'E': 'E:au'}, 'length'),
            ('E', {'spatial_sampling': 'cell-average'}, {'E': 'E:au'}, 'length'),
            ('E', {'convention': 'magnetic-field-intensity'}, {'E': 'E:au'}, 'length'),
            ('A', {'gauge': 'length'}, {'A': 'A/c:au'}, 'velocity'),
        ):
            with self.subTest(metadata=metadata), self.assertRaises(InputError):
                FieldContract(TimeSpec(.1, (InputPort(quantity, **metadata),), ()),
                              units, (0, 0, 0), gauge)
