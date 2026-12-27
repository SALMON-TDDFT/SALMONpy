"""SALMON grid/time campaigns: planning, classification and adjacent comparisons."""
import unittest
import numpy as np
from salmonpy.errors import NumericalError,RuntimeFailure,InputError

class ConvergenceTests(unittest.TestCase):
 def test_three_dimensional_nonuniform_vacuum_updates(self):
  import json
  from salmonpy import convergence
  from salmonpy.geometry import plan_local_grid
  self.assertTrue(callable(getattr(convergence,'run_vacuum_grid_check',None)))
  p=plan_local_grid([[-32]*3,[32]*3],[[-8]*3,[8]*3],fine_spacing=(4,4,4),coarse_spacing=(8,8,8))
  before=json.dumps(p,sort_keys=True)
  for modes,axis in (((1,0,0),1),((1,0,0),2),((1,1,0),1),((1,1,0),2),((1,1,1),0),((1,1,1),1)):
   r=convergence.run_vacuum_grid_check(p,dt=.005,steps=40,mode_numbers=modes,seed_axis=axis)
   self.assertGreater(r['initial_energy'],0)
   self.assertLess(r['max_relative_energy_drift'],2e-11)
   self.assertLess(r['maximum_divergence_E'],1e-11)
   self.assertLess(r['maximum_divergence_H'],1e-11)
   self.assertEqual(r['history'].shape,(41,10))
  self.assertEqual(before,json.dumps(p,sort_keys=True))
  p=plan_local_grid([[0]*3,[32]*3],[[0]*3,[32]*3],fine_spacing=(2,2,2),coarse_spacing=(2,2,2))
  a=convergence.run_vacuum_grid_check(p,dt=.002,steps=20,retain_fields=True)
  b=convergence.run_vacuum_grid_check(p,dt=.002,steps=20,retain_fields=True,reference_uniform=True)
  np.testing.assert_array_equal(a['fields_split'],b['fields_split'])
  np.testing.assert_array_equal(a['history'],b['history'])
  with self.assertRaises(InputError):convergence.run_vacuum_grid_check(p,dt=1.,steps=20)

 def test_nonuniform_prescribed_current_work(self):
  from salmonpy import convergence
  from salmonpy.geometry import plan_local_grid
  p=plan_local_grid([[-32]*3,[32]*3],[[-8]*3,[8]*3],fine_spacing=(4,4,4),coarse_spacing=(8,8,8))
  n=20;dt=.005
  baseline=convergence.run_vacuum_grid_check(p,dt=dt,steps=n,retain_fields=True)
  zero=convergence.run_vacuum_grid_check(p,dt=dt,steps=n,retain_fields=True,
       source_profile=[0.,0.,0.],source_samples=np.ones(n))
  for key in ('history','fields_split'):
   self.assertEqual(baseline[key].tobytes(),zero[key].tobytes())
  r=convergence.run_vacuum_grid_check(p,dt=dt,steps=n,source_profile=[0.,1e-5,0.],
       source_samples=np.ones(n),initial_amplitude=0.,retain_fields=True)
  expected=-4*np.pi*dt*n*1e-5
  np.testing.assert_allclose(r['history'][-1,3],expected,rtol=2e-14)
  self.assertGreater(r['injected_energy'],0.)
  self.assertLess(r['max_relative_energy_balance_error'],2e-12)
  self.assertLess(r['maximum_gauss_charge_error'],2e-14)
  self.assertFalse(r['source_history'].flags.writeable)
  shape=tuple(len(v)-1 for v in p['coordinates'][::-1])
  profile=np.zeros((3,*shape));profile[0,:,:,2:5]=1e-5
  before=profile.copy();samples=np.cos(np.arange(n)*.3)
  charged=convergence.run_vacuum_grid_check(p,dt=dt,steps=n,source_profile=profile,
          source_samples=samples,initial_amplitude=0.)
  self.assertGreater(np.max(np.abs(charged['source_charge_density'])),0.)
  self.assertLess(charged['maximum_gauss_charge_error'],2e-14)
  self.assertLess(charged['max_relative_energy_balance_error'],2e-11)
  self.assertLess(np.max(np.abs(charged['source_history'][:,3])),2e-14)
  np.testing.assert_array_equal(profile,before)
  # Switch the source off: its work remains fixed while radiation propagates.
  pulse=np.zeros(120);pulse[:20]=1.
  radiating=np.zeros((3,*shape));radiating[1,:,:,2:5]=1e-5
  radiation=convergence.run_vacuum_grid_check(p,dt=dt,steps=120,source_profile=radiating,
             source_samples=pulse,initial_amplitude=0.)
  self.assertLess(radiation['max_relative_energy_balance_error'],2e-11)
  self.assertLess(radiation['maximum_gauss_charge_error'],2e-14)
  np.testing.assert_allclose(radiation['max_absolute_energy_balance_error'],
       np.max(np.abs(radiation['source_history'][:,2])),rtol=3e-14,atol=1e-24)
  np.testing.assert_allclose(radiation['source_history'][20:,0],radiation['source_history'][20,0],rtol=0,atol=0)
  empty=convergence.run_vacuum_grid_check(p,dt=dt,steps=0,source_profile=[0,0,0],source_samples=[],initial_amplitude=0.)
  np.testing.assert_array_equal(empty['source_history'],np.zeros((1,5)))
  for options in ({'source_profile':[0,0,0]}, {'source_samples':samples},
                  {'source_profile':[0,np.nan,0],'source_samples':samples},
                  {'source_profile':[0,np.inf,0],'source_samples':samples},
                  {'source_profile':[0,1,0],'source_samples':np.full(n,np.nan)},
                  {'source_profile':[0,1,0],'source_samples':samples[:-1]},
                  {'source_profile':[0,1,0],'source_samples':samples,'initial_amplitude':np.inf}):
   with self.assertRaises((InputError,NumericalError)):
    convergence.run_vacuum_grid_check(p,dt=dt,steps=n,**options)

 def test_nonuniform_vacuum_absorbing_boundary(self):
  from salmonpy.geometry import plan_local_grid
  from salmonpy.convergence import run_vacuum_grid_check,_comparison
  p=plan_local_grid([[-2048,-64,-64],[2048,64,64]],[[-256,-64,-64],[256,64,64]],
                   fine_spacing=(32,64,64),coarse_spacing=(32,64,64))
  n=1000;dt=.05;t=(np.arange(n)+.5)*dt
  samples=np.exp(-((t-4.)/1.)**2)*np.sin(t-4.)
  nx=p['cell_counts'][0];profile=np.zeros((3,2,2,nx));profile[1,:,:,nx//2]=1e-5
  kw=dict(dt=dt,steps=n,source_profile=profile,source_samples=samples,initial_amplitude=0.,probe_index=(nx//2+12,1,1))
  r=run_vacuum_grid_check(p,**kw,pml_thickness=[[512,512],[0,0],[0,0]])
  refplan=plan_local_grid([[-8192,-64,-64],[8192,64,64]],[[-256,-64,-64],[256,64,64]],
                   fine_spacing=(32,64,64),coarse_spacing=(32,64,64))
  nx2=refplan['cell_counts'][0];refprofile=np.zeros((3,2,2,nx2));refprofile[1,:,:,nx2//2]=1e-5
  ref=run_vacuum_grid_check(refplan,dt=dt,steps=n,source_profile=refprofile,source_samples=samples,
             initial_amplitude=0.,probe_index=(nx2//2+12,1,1))
  # Reflection is normalized to the incident peak, not the near-zero late field.
  self.assertLess(_comparison(r['history'][:,3],ref['history'][:,3],0.,0.)['relative_error'],1e-3)
  self.assertNotIn('max_relative_source_balance_error',r)
  self.assertLess(r['max_relative_energy_balance_error'],3e-11)
  self.assertLess(r['maximum_interior_gauss_charge_error'],1e-12)
  a=run_vacuum_grid_check(p,dt=dt,steps=10,retain_fields=True)
  b=run_vacuum_grid_check(p,dt=dt,steps=10,retain_fields=True,pml_thickness=np.zeros((3,2)))
  for key in ('history','fields_split'):self.assertEqual(a[key].tobytes(),b[key].tobytes())
  closed_plan=plan_local_grid([[-64]*3,[64]*3],[[-16]*3,[16]*3],
                 fine_spacing=(8,8,8),coarse_spacing=(16,16,16))
  closed=run_vacuum_grid_check(closed_plan,dt=.01,steps=200,
               pml_thickness=[[16,16],[16,0],[0,0]],pml_reflection=1-1e-12)
  self.assertLess(closed['max_relative_energy_balance_error'],1e-10)
  with self.assertWarnsRegex(RuntimeWarning,'source overlaps'):
   run_vacuum_grid_check(p,dt=dt,steps=1,source_profile=[0,1e-5,0],source_samples=[1],initial_amplitude=0.,
        pml_thickness=[[512,512],[0,0],[0,0]])
  import warnings
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   run_vacuum_grid_check(p,dt=dt,steps=1,source_profile=[0,1e-5,0],source_samples=[0],initial_amplitude=0.,
        pml_thickness=[[512,512],[0,0],[0,0]])
  self.assertFalse(caught)
  for options in ({'pml_thickness':[[3000,3000],[0,0],[0,0]]},
                  {'pml_thickness':[[np.nan,512],[0,0],[0,0]]},
                  {'pml_thickness':[[512,512],[0,0],[0,0]],'pml_reflection':0.}):
   with self.assertRaises(InputError):run_vacuum_grid_check(p,dt=dt,steps=1,**options)
  for name in ('pml_order','pml_reflection'):
   for bad in (float('nan'),float('inf')):
    with self.assertRaises(InputError):
     run_vacuum_grid_check(p,dt=dt,steps=1,pml_thickness=[[512,512],[0,0],[0,0]],**{name:bad})
  with self.assertRaises(InputError):
   run_vacuum_grid_check(p,dt=dt,steps=1,pml_thickness=[[0,0],[0,0],[512,float('inf')]])

 def test_nonuniform_material_pml_work_budget(self):
  from salmonpy.geometry import plan_local_grid
  from salmonpy.convergence import run_ld_grid_check,run_tensor_grid_check
  from salmonpy.ld import LorentzDrude,LDTensorModelConfig
  p=plan_local_grid([[-1024,-64,-64],[1024,64,64]],[[-256,-64,-64],[256,64,64]],
       fine_spacing=(32,64,64),coarse_spacing=(64,64,64))
  nx=p['cell_counts'][0];shape=tuple(p['cell_counts'][::-1]);ids=np.zeros((3,*shape),np.int64)
  ids[...,nx//2:nx//2+3]=1
  profile=np.zeros_like(ids,dtype=float);profile[1,:,:,nx//2-5]=1e-5
  n=600;dt=.05;t=(np.arange(n)+.5)*dt;samples=np.exp(-((t-3.)/.8)**2)*np.sin(t-3.)
  models=[LorentzDrude(plasma_frequency=.4,strength=[1.],resonance=[.6],damping=[.1],epsilon_infinity=2.),
          LorentzDrude.from_config(LDTensorModelConfig(plasma_frequency=.4,
             strength=[[[.5,0,0],[0,.8,.2],[0,.2,.6]]],resonance=[.6],damping=[.1],
             epsilon_infinity=[[2,0,0],[0,2.5,.3],[0,.3,3.]]))]
  options=dict(dt=dt,steps=n,material_ids=ids,source_profile=profile,source_samples=samples,
               initial_amplitude=0.,pml_thickness=[[256,256],[0,0],[0,0]])
  for model in models:
   r=run_ld_grid_check(p,materials=[model],**options)
   self.assertLess(r['max_relative_energy_balance_error'],3e-10)
   self.assertLess(r['max_relative_material_work_error'],3e-10)
   self.assertGreater(r['balance_history'][-1,2],0.)
   self.assertGreater(r['balance_history'][-1,4],0.)
   self.assertLess(r['maximum_interior_gauss_charge_error'],1e-12)
   self.assertFalse(r['balance_history'].flags.writeable)
   inside=np.zeros_like(profile);inside[1,:,0,nx//2+1]=1e-5
   internal=run_ld_grid_check(p,materials=[model],**dict(options,steps=80,
                source_profile=inside,source_samples=samples[:80]))
   self.assertLess(internal['max_relative_energy_balance_error'],3e-10)
   self.assertLess(internal['maximum_interior_gauss_charge_error'],1e-12)
   a=run_ld_grid_check(p,materials=[model],material_ids=ids,dt=dt,steps=20,retain_fields=True)
   b=run_ld_grid_check(p,materials=[model],material_ids=ids,dt=dt,steps=20,retain_fields=True,
                      pml_thickness=np.zeros((3,2)))
   for key in ('history','fields_split','material_history'):
    np.testing.assert_allclose(a[key],b[key],rtol=2e-13,atol=2e-13)
   with self.assertRaisesRegex(InputError,'vacuum'):
    run_ld_grid_check(p,materials=[model],dt=dt,steps=1,pml_thickness=[[256,256],[0,0],[0,0]])
  # A material ID with no constitutive contrast is still vacuum in the layer.
  empty=LorentzDrude(plasma_frequency=0.,strength=[1.],resonance=[.6],damping=[.1])
  neutral=run_ld_grid_check(p,materials=[empty],dt=dt,steps=5,
           pml_thickness=[[256,256],[0,0],[0,0]])
  self.assertLess(neutral['max_relative_energy_balance_error'],3e-10)
  epsilon=np.broadcast_to(np.eye(3),(*shape,3,3)).copy()
  epsilon[:,:,nx//2:nx//2+3]=[[2,0,0],[0,2.5,.3],[0,.3,3.]]
  r=run_tensor_grid_check(p,epsilon=epsilon,dt=dt,steps=n,source_profile=profile,
      source_samples=samples,initial_amplitude=0.,pml_thickness=[[256,256],[0,0],[0,0]])
  self.assertLess(r['max_relative_energy_balance_error'],3e-10)

 def test_nonuniform_dielectric_updates(self):
  from salmonpy import convergence
  from salmonpy.geometry import plan_local_grid
  self.assertTrue(callable(getattr(convergence,'run_dielectric_grid_check',None)))
  p=plan_local_grid([[-32]*3,[32]*3],[[-8]*3,[8]*3],fine_spacing=(4,4,4),coarse_spacing=(8,8,8))
  kw=dict(dt=.005,steps=100,mode_numbers=(1,1,1),seed_axis=1,retain_fields=True)
  vacuum=convergence.run_vacuum_grid_check(p,**kw)
  unit=convergence.run_dielectric_grid_check(p,epsilon=1.,**kw)
  np.testing.assert_array_equal(vacuum['history'],unit['history'])
  np.testing.assert_array_equal(vacuum['fields_split'],unit['fields_split'])
  shape=(3,*p['cell_counts'][::-1])
  eps=np.ones(shape);eps[0,...,:shape[-1]//2]=4.;eps[1,:,::2,:]=2.;eps[2,::2,:,:]=3.
  before=eps.copy()
  for epsilon in (4.,[2.,3.,4.],eps):
   r=convergence.run_dielectric_grid_check(p,epsilon=epsilon,**kw)
   self.assertLess(r['max_relative_energy_drift'],2e-11)
   self.assertLess(r['maximum_divergence_D'],1e-11)
   self.assertLess(r['maximum_divergence_H'],1e-11)
  np.testing.assert_array_equal(eps,before)
  scaled=convergence.run_dielectric_grid_check(p,epsilon=4.,**{**kw,'dt':.01})
  np.testing.assert_array_equal(vacuum['history'][:,2:5],scaled['history'][:,2:5]*4)
  np.testing.assert_array_equal(vacuum['history'][:,5:8],scaled['history'][:,5:8]*2)
  scalar=convergence.run_dielectric_grid_check(p,epsilon=[2.,3.,4.],**kw)
  full=convergence.run_dielectric_grid_check(p,epsilon=np.broadcast_to(np.array([2.,3.,4.])[:,None,None,None],shape),**kw)
  np.testing.assert_array_equal(scalar['fields_split'],full['fields_split'])

  for epsilon in (None,0.,-1.,float('nan'),float('inf'),[1.,2.],np.ones((3,2,2,2)),np.array([1+1j]*3)):
   with self.assertRaises(InputError):
    convergence.run_dielectric_grid_check(p,epsilon=epsilon,**kw)
  with self.assertRaises(InputError):
   convergence.run_dielectric_grid_check(p,epsilon=.25,**{**kw,'dt':.01})
  for value in (float('nan'),float('inf'),0.):
   bad=eps.copy();bad[2,-1,-1,-1]=value
   with self.assertRaises(InputError):
    convergence.run_dielectric_grid_check(p,epsilon=bad,**kw)
  u=plan_local_grid([[0]*3,[32]*3],[[0]*3,[32]*3],fine_spacing=(2,2,2),coarse_spacing=(2,2,2))
  a=convergence.run_dielectric_grid_check(u,epsilon=[2.,3.,4.],**kw)
  b=convergence.run_dielectric_grid_check(u,epsilon=[2.,3.,4.],reference_uniform=True,**kw)
  np.testing.assert_array_equal(a['history'],b['history'])
  np.testing.assert_array_equal(a['fields_split'],b['fields_split'])

 def test_nonuniform_ld_energy_and_work(self):
  from salmonpy import convergence
  from salmonpy.geometry import plan_local_grid
  from salmonpy.ld import LorentzDrude
  self.assertTrue(callable(getattr(convergence,'run_ld_grid_check',None)))
  plan=plan_local_grid([[-32]*3,[32]*3],[[-8]*3,[8]*3],fine_spacing=(4,4,4),coarse_spacing=(8,8,8))
  options=dict(dt=.005,steps=200,mode_numbers=(1,1,1),seed_axis=1)
  for damping in ([0.,0.],[.05,.1]):
   model=LorentzDrude(plasma_frequency=.8,strength=[.4,.6],resonance=[0.,.5],damping=damping,epsilon_infinity=2.)
   other=LorentzDrude(plasma_frequency=.5,strength=[1.],resonance=[.3],damping=[damping[0]])
   ids=np.ones((3,*plan['cell_counts'][::-1]),dtype=np.int64)
   ids[...,::2]=2;ids[0,:2,:,:]=0;before=ids.copy()
   r=convergence.run_ld_grid_check(plan,materials=[model,other],material_ids=ids,**options)
   self.assertLess(r['max_relative_energy_balance_error'],2e-11)
   self.assertLess(r['max_relative_material_work_error'],2e-11)
   self.assertLess(r['maximum_divergence_D'],1e-11)
   self.assertLess(r['maximum_divergence_H'],1e-11)
   self.assertGreaterEqual(r['material_history'][-1,2],0.)
   if any(damping):self.assertGreater(r['material_history'][-1,2],0.)
   np.testing.assert_array_equal(ids,before)
  zero=LorentzDrude(plasma_frequency=0.,strength=[1.],resonance=[.4],damping=[.1])
  a=convergence.run_ld_grid_check(plan,materials=[zero],retain_fields=True,**options)
  b=convergence.run_vacuum_grid_check(plan,retain_fields=True,**options)
  np.testing.assert_allclose(a['history'][:,:8],b['history'][:,:8],rtol=2e-13,atol=2e-13)
  np.testing.assert_allclose(a['fields_split'],b['fields_split'],rtol=2e-13,atol=2e-13)
  model=LorentzDrude(plasma_frequency=.8,strength=[.4,.6],resonance=[0.,.5],damping=[.05,.1])
  r=convergence.run_ld_grid_check(plan,materials=[model],**options)
  control=model.respond(r['history'][:,2:5],dt=options['dt'])
  np.testing.assert_allclose(r['material_history'][:,5:8],control.polarization,rtol=2e-12,atol=2e-13)
  np.testing.assert_allclose(r['material_history'][:,8:11],control.current,rtol=2e-12,atol=2e-13)
  from salmonpy.ld import LDTensorModelConfig
  diagonal=LorentzDrude.from_config(LDTensorModelConfig(plasma_frequency=.8,
   strength=[np.diag([.4,.3,.2]).tolist(),np.diag([.6,.7,0.]).tolist()],
   resonance=[0.,.5],damping=[.05,.1],epsilon_infinity=np.diag([2.,3.,4.]).tolist()))
  r=convergence.run_ld_grid_check(plan,materials=[diagonal],**options)
  self.assertLess(r['max_relative_energy_balance_error'],2e-11)
  self.assertLess(r['max_relative_material_work_error'],2e-11)
  self.assertLess(r['maximum_divergence_D'],1e-11)
  uniform=plan_local_grid([[0]*3,[32]*3],[[0]*3,[32]*3],fine_spacing=(2,2,2),coarse_spacing=(2,2,2))
  kwargs={**options,'steps':20,'retain_fields':True}
  a=convergence.run_ld_grid_check(uniform,materials=[diagonal],**kwargs)
  b=convergence.run_ld_grid_check(uniform,materials=[diagonal],reference_uniform=True,**kwargs)
  np.testing.assert_array_equal(a['history'],b['history'])
  np.testing.assert_array_equal(a['material_history'],b['material_history'])
  np.testing.assert_array_equal(a['fields_split'],b['fields_split'])
  before=a['material_history'].copy()
  convergence.run_ld_grid_check(uniform,materials=[model],**kwargs)
  np.testing.assert_array_equal(a['material_history'],before)
  for ids in (-1,2,1.5,[1,1],np.ones((3,2,2,2),int)):
   with self.assertRaises(InputError):
    convergence.run_ld_grid_check(plan,materials=[model],material_ids=ids,**options)

 def test_nonuniform_tensor_ports_and_energy(self):
  from salmonpy import convergence
  from salmonpy.geometry import plan_local_grid
  self.assertTrue(callable(getattr(convergence,'run_tensor_grid_check',None)))
  plan=plan_local_grid([[-32]*3,[32]*3],[[-8]*3,[8]*3],fine_spacing=(4,4,4),coarse_spacing=(8,8,8))
  eps=np.array([[2.,.3,.2],[.3,3.,.4],[.2,.4,4.]])
  kw=dict(dt=.005,steps=40,mode_numbers=(1,1,1),seed_axis=1,retain_fields=True)
  r=convergence.run_tensor_grid_check(plan,epsilon=eps,**kw)
  self.assertLess(r['max_relative_energy_drift'],2e-10)
  self.assertLess(r['maximum_divergence_D'],1e-10)
  self.assertLess(r['tensor_max_relative_residual'],2e-12)
  self.assertLess(r['adjoint_work_relative_error'],2e-12)
  self.assertLess(r['gather_constant_error'],2e-12)
  self.assertLess(r['return_constant_error'],2e-12)
  a=convergence.run_tensor_grid_check(plan,epsilon=np.diag([2.,3.,4.]),**kw)
  b=convergence.run_dielectric_grid_check(plan,epsilon=[2.,3.,4.],**kw)
  np.testing.assert_array_equal(a['history'],b['history'])
  np.testing.assert_array_equal(a['fields_split'],b['fields_split'])
  strong=np.array([[6.,5.,5.],[5.,6.,5.],[5.,5.,6.]])
  r=convergence.run_tensor_grid_check(plan,epsilon=strong,**{**kw,'steps':10})
  self.assertLess(r['max_relative_energy_drift'],2e-10)
  self.assertEqual(r['tensor_iteration_budget_hits'],0)
  spatial=np.broadcast_to(eps,(*plan['cell_counts'][::-1],3,3)).copy()
  spatial[::2,...]=np.diag([4.,3.,2.])
  r=convergence.run_tensor_grid_check(plan,epsilon=spatial,**kw)
  self.assertLess(r['max_relative_energy_drift'],2e-10)
  self.assertLess(r['maximum_divergence_D'],1e-10)
  for bad in (np.eye(2),np.diag([1.,-1.,1.]),[[1.,1.,0.],[0.,1.,0.],[0.,0.,1.]],np.eye(3)*float('nan')):
   with self.assertRaises(InputError):convergence.run_tensor_grid_check(plan,epsilon=bad,**kw)
  with self.assertWarns(RuntimeWarning):
   limited=convergence.run_tensor_grid_check(plan,epsilon=eps,max_iterations=1,**{**kw,'steps':2})
  self.assertGreater(limited['tensor_iteration_budget_hits'],0)

 def test_nonuniform_rotated_ld_energy(self):
  from salmonpy.convergence import run_ld_grid_check
  from salmonpy.geometry import plan_local_grid
  from salmonpy.ld import LorentzDrude,LDTensorModelConfig
  plan=plan_local_grid([[-32]*3,[32]*3],[[-8]*3,[8]*3],fine_spacing=(4,4,4),coarse_spacing=(8,8,8))
  for damping in (0.,.08):
   model=LorentzDrude.from_config(LDTensorModelConfig(plasma_frequency=.7,
    strength=[[[.5,.5,0.],[.5,.5,0.],[0.,0.,0.]],[[.4,-.1,0.],[-.1,.6,.1],[0.,.1,.2]]],
    resonance=[0.,.4],damping=[damping,damping],epsilon_infinity=[[2.,.3,0.],[.3,3.,.2],[0.,.2,4.]]))
   r=run_ld_grid_check(plan,materials=[model],dt=.005,steps=100,mode_numbers=(1,1,1),seed_axis=1)
   self.assertLess(r['max_relative_energy_balance_error'],2e-10)
   self.assertLess(r['max_relative_material_work_error'],2e-10)
   self.assertLess(r['maximum_divergence_D'],1e-10)
   self.assertGreaterEqual(r['material_history'][-1,2],0.)
   self.assertLess(r['tensor_factor_relative_error'],2e-12)
   if damping:self.assertGreater(r['material_history'][-1,2],0.)
  ids=np.ones((3,*plan['cell_counts'][::-1]),dtype=np.int64);ids[...,::2]=2;ids[0,:2,:,:]=0
  other=LorentzDrude(plasma_frequency=.5,strength=[1.],resonance=[.3],damping=[.05])
  mixed=run_ld_grid_check(plan,materials=[model,other],material_ids=ids,dt=.005,steps=100,mode_numbers=(1,1,1))
  self.assertLess(mixed['max_relative_energy_balance_error'],2e-10)
  self.assertLess(mixed['max_relative_material_work_error'],2e-10)
  self.assertLess(mixed['maximum_divergence_D'],1e-10)
  yz=LorentzDrude.from_config(LDTensorModelConfig(plasma_frequency=.8,
   strength=[[[0.,0.,0.],[0.,.5,.5],[0.,.5,.5]],[[0.,0.,0.],[0.,.7,-.1],[0.,-.1,.3]]],
   resonance=[0.,.4],damping=[.03,.08],epsilon_infinity=[[2.,0.,0.],[0.,3.,.4],[0.,.4,2.]]))
  r=run_ld_grid_check(plan,materials=[yz],dt=.005,steps=100,mode_numbers=(1,0,0),seed_axis=2)
  control=yz.respond(r['history'][:,2:5],dt=.005)
  np.testing.assert_allclose(r['material_history'][:,5:8],control.polarization,rtol=3e-11,atol=2e-13)
  np.testing.assert_allclose(r['material_history'][:,8:11],control.current,rtol=3e-11,atol=2e-13)
  with self.assertWarns(RuntimeWarning):
   limited=run_ld_grid_check(plan,materials=[model],dt=.005,steps=2,max_iterations=1)
  self.assertGreater(limited['tensor_iteration_budget_hits'],0)

 def test_grid_plan_and_provisional_campaign(self):
  from salmonpy.convergence import plan_grid_scan,run_grid_scan
  radii={'Si':{'radius_angstrom':.9,'definition':'explicit selected channel cutoff','pp_sha256':'a'*64}}
  plan=plan_grid_scan(np.diag([1.,1.,1.]),radii=radii,material_id='silicon',factor=.95)
  counts=[tuple(t['grid']['counts']) for t in plan['trials']]
  self.assertEqual(len(counts),len(set(counts)))
  self.assertEqual(plan['initial_spacing_angstrom'],.3)
  self.assertLessEqual(max(plan['trials'][-1]['grid']['actual_spacing_angstrom']),.1)
  radii['Si']['radius_angstrom']=4
  self.assertEqual(plan['radii']['Si']['radius_angstrom'],.9)
  visited=[]
  def evaluate(trial):
   visited.append(trial['grid']['counts']);return {'value':-2.,'scf_converged':False}
  with self.assertWarns(UserWarning):result=run_grid_scan(plan,evaluate,atol=1e-8,rtol=0.)
  self.assertEqual(len(visited),len(counts));self.assertTrue(result['provisional'])
  finite=[]
  stopped=run_grid_scan(plan,lambda trial:(finite.append(trial) or {'value':-2.,'scf_converged':True}),atol=1e-8,rtol=0.)
  self.assertEqual(len(finite),2)
  self.assertTrue(stopped['stopped_early'])
  self.assertGreater(stopped['selected_spacing_angstrom'],.1)
  whole=run_grid_scan(plan,lambda trial:{'value':-2.,'scf_converged':True},atol=1e-8,rtol=0.,stop_when_converged=False)
  self.assertEqual(len(whole['trials']),len(counts))
  self.assertFalse(whole['stopped_early'])
  self.assertIsNotNone(result['selected_spacing_angstrom'])
  self.assertFalse(result['kpoint_convergence_established'])
  self.assertEqual(result['plan']['radii']['Si']['pp_sha256'],'a'*64)
  with self.assertRaises(InputError):plan_grid_scan(np.eye(3),radii={'Si':{'radius_angstrom':1.}},material_id='si')

 def test_dt_numerical_runtime_failures_and_independent_impulse(self):
  from salmonpy.convergence import plan_dt_scan,run_dt_scan
  plan=plan_dt_scan(duration_fs=.01,levels=4,material_id='silicon',impulse=[.001,.002,0])
  made=[]
  class State:
   def __init__(self,dt):self.dt=dt;self.n=0;self.current=np.zeros(3);self.closed=False
   def step(self,A):
    self.n+=1
    if self.dt==.2:return np.array([np.nan,0,0])
    if self.dt==.1:raise RuntimeFailure('worker unavailable')
    self.current=np.array(A)*(self.n*self.dt)*(1+self.dt**2);return self.current
   def close(self):self.closed=True
  def factory(dt):s=State(dt);made.append(s);return s
  result=run_dt_scan(plan,factory,electron_number=lambda s:8+s.dt**2*s.n*s.dt,atol=.002,rtol=0.)
  self.assertEqual([t['status'] for t in result['trials']],['numerical_failure','runtime_failure','complete','complete'])
  self.assertEqual(made[0].n,1);self.assertTrue(all(s.closed for s in made))
  self.assertEqual(result['nonbreaking_dt_au'],.05)
  self.assertEqual(result['norm_acceptable_dt_au'],.05)
  self.assertEqual(result['trials'][0]['current'],None)
  self.assertEqual(result['impulse_A_over_c'],[.001,.002,0.])
  self.assertEqual(result['plan']['trials'][0]['dt_au'],.2)
  strict=run_dt_scan(plan,factory,electron_number=lambda s:8+s.dt**2*s.n*s.dt,atol=0.,rtol=0.)
  self.assertIsNone(strict['norm_acceptable_dt_au'])
  with self.assertRaises(InputError):run_dt_scan(plan,factory,electron_number=lambda s:8.,atol=-1,rtol=0)

 def test_dt_exact_sampling_close_failure_and_no_false_convergence(self):
  from salmonpy.convergence import plan_dt_scan,run_dt_scan
  plan=plan_dt_scan(duration_fs=.01,levels=3,material_id='m',impulse=[0,0,.01])
  class State:
   current=np.zeros(3)
   def __init__(self,dt):self.dt=dt;self.t=0
   def step(self,A):self.t+=self.dt;return np.asarray(A)*self.t
   def close(self):raise OSError('measurement/cleanup unavailable')
  report=run_dt_scan(plan,State,electron_number=lambda s:8.,atol=1e-15,rtol=0,current_atol=1e-15,current_rtol=0)
  self.assertEqual(report['norm_acceptable_dt_au'],.2)
  default=run_dt_scan(plan,State,electron_number=lambda s:8*(1-2e-5*s.t))
  self.assertEqual(default['rtol'],1e-5)
  self.assertIsNone(default['norm_acceptable_dt_au'])
  self.assertTrue(all(t['status']=='complete' and t['completed_steps']==t['steps'] for t in default['trials']))
  self.assertAlmostEqual(default['trials'][0]['norm_max_loss_fraction'],1.2e-5)
  self.assertEqual(default['trials'][0]['norm_max_gain_fraction'],0.)
  self.assertTrue(all(t['status']=='complete' and t['cleanup_error'] for t in report['trials']))
  self.assertEqual([t['steps'] for t in report['trials']],[3,6,12])
  self.assertEqual(report['duration_au'],.2*3)
  with self.assertRaises(InputError):plan_dt_scan(duration_fs=1,levels=True,material_id='m')
  for bad in (float('nan'),float('inf'),-float('inf'),0.):
   with self.subTest(norm=bad):
    broken=run_dt_scan(plan,State,electron_number=lambda s:bad if s.t>0 else 8.)
    self.assertTrue(all(t['status']=='numerical_failure' and t['failed_step']==1 and t['current'] is None for t in broken['trials']))

 def test_current_grid_uses_norm_qualified_dt_and_five_percent_rms(self):
  from salmonpy.convergence import plan_grid_scan,run_current_grid_scan
  plan=plan_grid_scan(np.diag([4.,4.,4.]),material_id='si',radii={'Si':{'radius_angstrom':1.2,'definition':'explicit cutoff','pp_sha256':'a'*64}})
  visits=[]
  def evaluate(trial):
   visits.append(trial['index']);i=trial['index']
   dt=.1 if i==0 else .05;steps=2 if i==0 else 4
   values=np.zeros((steps+1,3));values[:,0]=np.linspace(0,1,steps+1)*(1.1 if i==0 else 1.)
   return {'scf_converged':True,'dt_report':{'material_id':'si','duration_au':.2,'impulse_A_over_c':[1e-4,0,0],
      'atol':0.,'rtol':1e-5,'norm_acceptable_dt_au':dt,'trials':[{'dt_au':dt,'status':'complete','norm_within_tolerance':True,'current':values.tolist()}]}}
  result=run_current_grid_scan(plan,evaluate)
  self.assertEqual(visits,[0,1,2])
  self.assertAlmostEqual(result['trials'][1]['comparison']['relative_rms_error'],.1)
  self.assertFalse(result['trials'][1]['comparison']['within_tolerance'])
  self.assertTrue(result['trials'][2]['comparison']['within_tolerance'])
  self.assertTrue(result['stopped_early'])
  self.assertEqual(result['rtol'],.05)
  self.assertIsNotNone(result['selected_spacing_angstrom'])
  # A waveform at zero crossings does not impose pointwise relative thresholds.
  from salmonpy.convergence import _waveform_comparison
  result=_waveform_comparison([[0,0,0],[1,0,0]],[[.01,0,0],[1,0,0]],0.,.05)
  self.assertTrue(result['within_tolerance'])
  boundary=_waveform_comparison([[.95,0,0]],[[1,0,0]],0.,.05)
  self.assertTrue(boundary['within_tolerance'])
  self.assertFalse(_waveform_comparison([[1.0501,0,0]],[[1,0,0]],0.,.05)['within_tolerance'])
  zero=_waveform_comparison([[0,0,0]],[[0,0,0]],0.,.05)
  self.assertFalse(zero['within_tolerance']);self.assertIsNone(zero['relative_rms_error'])


class EvenGridPlanTests(unittest.TestCase):
    def test_count_sequence_is_even_plus_two_and_planning_only(self):
        from unittest.mock import patch
        from salmonpy.convergence import plan_grid_scan
        radii = {'Si': {'radius_angstrom': 1.2, 'definition': 'confirmed channel',
                        'pp_sha256': 'a' * 64}}
        with patch('salmonpy.convergence._kernel', side_effect=AssertionError('solver loaded')):
            plan = plan_grid_scan(np.diag([4., 5., 6.]), radii=radii,
                                  material_id='si', refinement='count-increment',
                                  lower_spacing=.3, multiples=(2, 2, 2))
        counts = [t['grid']['counts'] for t in plan['trials']]
        self.assertEqual(counts[0], [12, 14, 16])
        self.assertEqual(counts[-1], [14, 18, 20])
        for old, new in zip(counts, counts[1:]):
            self.assertTrue(all(b - a in (0, 2) for a, b in zip(old, new)))
        self.assertTrue(all(n % 2 == 0 for row in counts for n in row))
        self.assertEqual(plan['refinement'], 'count-increment')
        self.assertEqual(radii['Si']['radius_angstrom'], 1.2)

    def test_direction_selection_and_alignment_conflict(self):
        from salmonpy.convergence import plan_grid_scan
        radii = {'Si': {'radius_angstrom': 1.2, 'definition': 'confirmed channel',
                        'pp_sha256': 'a' * 64}}
        plan = plan_grid_scan(np.diag([4., 5., 6.]), radii=radii,
                              material_id='si', refinement='count-increment',
                              refine_axes=(True, False, False), lower_spacing=.3)
        self.assertEqual([t['grid']['counts'] for t in plan['trials']],
                         [[12, 14, 16], [14, 14, 16]])
        for changes in ({'multiples': (4, 2, 2)},
                        {'refine_axes': (False, False, False)},
                        {'refine_axes': (1, 1, 1)},
                        {'refinement': 'typo'}):
            with self.subTest(changes=changes), self.assertRaises(InputError):
                plan_grid_scan(np.diag([4., 5., 6.]), radii=radii,
                               material_id='si', **({'refinement': 'count-increment'} | changes))


        for change in ({'radius_angstrom': 0.}, {'radius_angstrom': float('inf')},
                       {'definition': ''}, {'pp_sha256': 'not-a-hash'}):
            invalid_radii = {'Si': dict(radii['Si'], **change)}
            with self.subTest(radius=change), self.assertRaises(InputError):
                plan_grid_scan(np.diag([4., 5., 6.]), radii=invalid_radii,
                               material_id='si', refinement='count-increment')
        from unittest.mock import Mock, patch
        from salmonpy.convergence import (run_grid_scan, run_current_grid_scan,
            run_dt_scan, run_current_k_scan, plan_dt_scan)
        callback = Mock(side_effect=AssertionError('invalid plan ran backend'))
        with patch('salmonpy.convergence._kernel', side_effect=AssertionError('invalid plan loaded kernel')):
            calls = (
                lambda: run_grid_scan({'schema': 'unknown'}, callback, atol=0., rtol=.05),
                lambda: run_current_grid_scan({'schema': 'unknown'}, callback),
                lambda: run_dt_scan({'schema': 'unknown'}, callback),
                lambda: run_current_k_scan({'schema': 'unknown'}, callback, rtol=.05),
            )
            for run in calls:
                with self.assertRaises(InputError):
                    run()
            dt_plan = plan_dt_scan(duration_fs=.01, levels=3, material_id='si')
            for changes in ({'initial_dt': 0.}, {'duration_fs': float('nan')},
                            {'levels': True}, {'impulse': [0., 1.]},
                            {'impulse': [0., float('inf'), 0.]}):
                with self.subTest(changes=changes), self.assertRaises(InputError):
                    plan_dt_scan(**({'material_id': 'si'} | changes))
        callback.assert_not_called()
        self.assertEqual(len({row['dt_au']*row['steps'] for row in dt_plan['trials']}), 1)



class KMeshScanTests(unittest.TestCase):
    def plan(self):
        from salmonpy.convergence import plan_k_scan
        return plan_k_scan([[2,2,2], [4,4,2], [6,6,2]], material_id='si',
                           directions=(True,True,False),
                           fixed_settings={'grid':[16,16,16], 'xc':'pz',
                                           'dt_au':.04, 'pp_sha256':'a'*64})

    def test_offline_plan_even_meshes_and_directions(self):
        from unittest.mock import patch
        from salmonpy.convergence import plan_k_scan
        with patch('salmonpy.convergence._kernel', side_effect=AssertionError('solver loaded')):
            plan = self.plan()
        self.assertEqual(plan['trials'][1]['kmesh'], [4,4,2])
        self.assertEqual(plan['kpoint_generator'], 'SALMON-native')
        for meshes in ([[2,2,2],[3,4,2]], [[2,2,2],[2,2,2]], [[4,4,2],[2,4,2]],
                       [[2,2,2],[4,4,4]]):
            with self.subTest(meshes=meshes), self.assertRaises(InputError):
                plan_k_scan(meshes, material_id='si', directions=(True,True,False),
                            fixed_settings={'grid':[16]*3})

    def test_same_dt_currents_stop_and_preserve_plan(self):
        from copy import deepcopy
        from salmonpy.convergence import run_current_k_scan
        plan = self.plan()
        original = deepcopy(plan)
        visits = []
        def evaluate(trial):
            visits.append(trial['kmesh'])
            scale = 1.01 if trial['index'] == 0 else 1.
            return {'scf_converged':True, 'fixed_settings':trial['fixed_settings'],
                    'kmesh':trial['kmesh'], 'dt_report':{
                        'material_id':'si', 'duration_au':.08,
                        'impulse_A_over_c':[1e-4,0,0], 'atol':0., 'rtol':1e-5,
                        'norm_acceptable_dt_au':.04,
                        'trials':[{'dt_au':.04, 'status':'complete',
                                   'norm_within_tolerance':True,
                                   'current':[[0.,0,0],[scale,0,0],[0.,0,0]]}]}}
        report = run_current_k_scan(plan, evaluate, rtol=.02)
        self.assertEqual(visits, [[2,2,2],[4,4,2]])
        self.assertEqual(report['selected_kmesh'], [2,2,2])
        self.assertTrue(report['stopped_early'])
        self.assertFalse(report['physical_accuracy_certified'])
        self.assertEqual(plan, original)
        for change in ('fixed_settings', 'kmesh', 'material', 'dt', 'duration', 'scf'):
            def wrong(trial):
                result = evaluate(trial)
                if change == 'fixed_settings':
                    result['fixed_settings'] = {'grid': [18]*3}
                elif change == 'kmesh':
                    result['kmesh'] = [8, 8, 8]
                elif change == 'material':
                    result['dt_report']['material_id'] = 'other'
                elif change == 'dt':
                    result['dt_report']['norm_acceptable_dt_au'] = .02
                elif change == 'duration':
                    result['dt_report']['duration_au'] = .12
                else:
                    result['scf_converged'] = 'yes'
                return result
            with self.subTest(change=change), self.assertRaises(InputError):
                run_current_k_scan(plan, wrong, rtol=.02)
        repaired = run_current_k_scan(plan, evaluate, rtol=.02)
        self.assertEqual(repaired['selected_kmesh'], report['selected_kmesh'])
        self.assertEqual(plan, original)


class GSResponseEvaluatorTests(unittest.TestCase):
    def test_independent_states_and_lifecycle_with_actual_norm_comparison(self):
        from dataclasses import dataclass
        from types import SimpleNamespace
        from salmonpy.convergence import gs_response_evaluator, plan_dt_scan
        @dataclass(frozen=True)
        class Calculation:
            grid: tuple = (8,8,8)
            kmesh: tuple = (2,2,2)
            xc: str = 'pz'
            pseudopotentials: tuple = ()
        events = []
        class State:
            current = [0.,0.,0.]
            electron_number = 8.
            def __init__(self,dt):
                self.dt = dt
                self.time = 0.
                events.append(('state',dt))
            def step(self,A):
                self.time += self.dt
                self.current = [self.time,0.,0.]
                return self.current
            def close(self):events.append(('close-state',self.dt))
        class Model:
            def __init__(self,dt):self.dt=dt
            def new_state(self,label):return State(self.dt)
            def close(self):events.append(('close-model',self.dt))
        class GS:
            info=SimpleNamespace(converged=True)
            def tddft_model(self,*,dt,max_steps):return Model(dt)
            def close(self):events.append(('close-gs',))
        class Session:
            def run(self,calculation,**kwargs):
                events.append(('gs',calculation.grid,calculation.kmesh))
                return GS()
        original = Calculation()
        dt_plan = plan_dt_scan(material_id='si',duration_fs=.002,
                               initial_dt=.04,levels=2,expected_electrons=8)
        evaluate = gs_response_evaluator(Session(),original,dt_plan)
        self.assertEqual(events, [])
        result = evaluate({'material_id':'si','index':0,'grid':{'counts':[10,12,14]}})
        self.assertTrue(result['scf_converged'])
        self.assertEqual(events[0], ('gs',(10,12,14),(2,2,2)))
        self.assertEqual(len([e for e in events if e[0]=='state']), 2)
        self.assertEqual(len([e for e in events if e[0]=='close-state']), 2)
        self.assertEqual(len([e for e in events if e[0]=='close-model']), 2)
        self.assertEqual(events[-1], ('close-gs',))
        self.assertEqual(original.grid, (8,8,8))
        self.assertEqual(result['dt_report']['norm_acceptable_dt_au'], .04)
        before = list(events)
        with self.assertRaises(InputError):
            evaluate({'material_id':'other','index':1,'kmesh':[4,4,4]})
        self.assertEqual(events, before)
        with self.assertRaises(InputError):
            evaluate({'material_id':'si','index':1,'kmesh':[4,4,4],
                      'fixed_settings':{'grid':[99,99,99]}})
        self.assertEqual(events, before)

        # The same adapter reaches the common k-current comparator.
        from salmonpy.convergence import plan_k_scan, run_current_k_scan
        one_dt = plan_dt_scan(material_id='si',duration_fs=.002,
                              initial_dt=.04,levels=1,expected_electrons=8)
        kplan = plan_k_scan([[2,2,2],[4,4,4]], material_id='si',
                            fixed_settings={'grid':[8,8,8], 'dt_au':.04})
        result = run_current_k_scan(kplan,
            gs_response_evaluator(Session(),original,one_dt),rtol=.01)
        self.assertEqual(result['selected_kmesh'], [2,2,2])
        self.assertEqual(events[-1], ('close-gs',))
        # Failed state creation closes its model, then the enclosing GS.
        from unittest.mock import patch
        with patch.object(Model, 'new_state', side_effect=RuntimeFailure('state initialization failed')):
            result = evaluate({'material_id':'si','index':0,'grid':{'counts':[10,12,14]}})
        self.assertTrue(all(t['status']=='runtime_failure' for t in result['dt_report']['trials']))
        self.assertEqual(events[-1], ('close-gs',))
        self.assertEqual(events[-2], ('close-model',.02))


class ConvergenceFigureTests(unittest.TestCase):
    def test_report_preserves_unknowns_and_existing_destination(self):
        import json
        import tempfile
        from pathlib import Path
        from copy import deepcopy
        from unittest.mock import patch
        from salmonpy.convergence import write_convergence_report
        report = {'schema':'salmonpy.current-k-report/1', 'material_id':'synthetic',
                  'rtol':.02, 'trials':[
                      {'index':0,'kmesh':[2,2,2],'status':'complete',
                       'selected_dt_au':.04, 'current':[[0,0,0],[1,0,0]],
                       'dt_report':{'trials':[{'dt_au':.04, 'electron_number':[8,8],
                                               'reference_electrons':8}]},
                       'comparison':None},
                      {'index':1,'kmesh':[4,4,4],'status':'runtime_failure',
                       'error':'synthetic failure','comparison':None}]}
        original = deepcopy(report)
        with tempfile.TemporaryDirectory() as tmp, patch('salmonpy.convergence._kernel',side_effect=AssertionError('numerical kernel loaded')):
            output = Path(tmp)/'figures'
            result = write_convergence_report(report, output)
            self.assertEqual(result, output.resolve())
            self.assertEqual(json.loads((output/'report.json').read_text(encoding='utf-8')), report)
            summary = json.loads((output/'summary.json').read_text(encoding='utf-8'))
            self.assertFalse(summary['physical_accuracy_certified'])
            self.assertIsNone(summary['trials'][1]['relative_current_error'])
            self.assertEqual(summary['trials'][1]['status'],'runtime_failure')
            import importlib.util
            if importlib.util.find_spec('matplotlib') is not None:
                self.assertEqual(summary['plot_status'], 'saved', summary.get('plot_error'))
                for name in ('currents.png','current-errors.png','electron-number.png'):
                    self.assertTrue((output/name).is_file())
            with self.assertRaises(FileExistsError):
                write_convergence_report(report, output)
        self.assertEqual(report, original)

    def test_plot_dependency_failure_retains_numerical_evidence(self):
        import builtins
        import tempfile
        import json
        from pathlib import Path
        from unittest.mock import patch
        from salmonpy.convergence import write_convergence_report
        real_import = builtins.__import__
        def missing(name,*args,**kwargs):
            if name.startswith('matplotlib'):
                raise ImportError('synthetic missing Matplotlib')
            return real_import(name,*args,**kwargs)
        report = {'schema':'salmonpy.dt-scan-report/1','material_id':'synthetic',
                  'rtol':1e-5,'trials':[{'index':0,'dt_au':.04,
                                         'status':'numerical_failure','failed_step':1}]}
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'output'
            with self.assertWarns(UserWarning):
                with patch('builtins.__import__',side_effect=missing):
                    write_convergence_report(report,target)
            self.assertEqual(json.loads((target/'summary.json').read_text(encoding='utf-8'))['plot_status'],'unavailable')
            self.assertTrue((target/'report.json').is_file())
            self.assertTrue((target/'trials.csv').is_file())


class ConvergenceApplicationTests(unittest.TestCase):
    def test_preparation_and_export_start_no_runtime_or_mpi(self):
        import json
        import tempfile
        import sys
        from pathlib import Path
        from unittest.mock import patch
        from salmonpy.examples import tddft_convergence as app
        from salmonpy.examples._inputs import read_example
        config = read_example('tddft_convergence')['parameters']
        with patch.dict(sys.modules, {'mpi4py':None, 'salmonpy.native_gs':None}):
            with tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp)/'plan.json'
                with patch.object(sys,'argv',['app','--prepare',str(target)]):
                    app.main()
                record=json.loads(target.read_text(encoding='utf-8'))
                self.assertFalse(record['calculation_started'])
                self.assertEqual(record['mode'],'dt')
                self.assertEqual(record['model']['kmesh'],[2,2,2])
                with patch.object(sys,'argv',['app','--write-input',str(Path(tmp)/'input.json')]):
                    with self.assertRaises(SystemExit) as stopped:app.main()
                self.assertEqual(stopped.exception.code,0)
        self.assertEqual(config['mode'],'dt')

    def test_k_and_grid_conditions_from_external_json(self):
        from copy import deepcopy
        from salmonpy.examples.tddft_convergence import _conditions
        from salmonpy.examples._inputs import read_example
        config=read_example('tddft_convergence')['parameters']
        config['mode']='k'
        calculation,plan,dt_plan,scf,decomposition=_conditions(config,None)
        self.assertEqual(plan['trials'][1]['kmesh'],[4,4,4])
        self.assertEqual(len(dt_plan['trials']),1)
        self.assertEqual(plan['fixed_settings']['grid'],list(calculation.grid))
        config['mode']='grid'
        config['grid_scan']['radii']={'Si':{'radius_angstrom':1.2,
            'definition':'synthetic test radius, not a real PP radius',
            'pp_sha256':calculation.pseudopotentials[0].sha256}}
        calculation,plan,_,_,_=_conditions(config,None)
        self.assertEqual(plan['refinement'],'count-increment')
        before=deepcopy(config)
        config['material']['kmesh']=[3,2,2]
        with self.assertRaises(InputError):_conditions(config,None)
        self.assertEqual(before['material']['kmesh'],[2,2,2])


class ConvergenceResourceTests(unittest.TestCase):
    def test_measurements_do_not_change_samples_or_invent_missing_memory(self):
        from unittest.mock import patch
        from salmonpy.convergence import plan_dt_scan, run_dt_scan
        class State:
            current=[0.,0.,0.]
            electron_number=8.
            def step(self,A):return [1.,0.,0.]
            def close(self):pass
        plan=plan_dt_scan(material_id='synthetic',duration_fs=.001,
                          initial_dt=.04,levels=1,expected_electrons=8)
        with patch('salmonpy.memory.process_memory',return_value=(None,'probe unavailable')):
            missing=run_dt_scan(plan,lambda dt:State())
        with patch('salmonpy.memory.process_memory',return_value=(123456,'observed process peak RSS (children excluded)')):
            measured=run_dt_scan(plan,lambda dt:State())
        self.assertEqual(missing['trials'][0]['current'],measured['trials'][0]['current'])
        self.assertEqual(missing['trials'][0]['electron_number'],measured['trials'][0]['electron_number'])
        self.assertIsNone(missing['trials'][0]['resources']['process_peak_rss_bytes'])
        resource=measured['trials'][0]['resources']
        self.assertEqual(resource['process_peak_rss_bytes'],123456)
        self.assertGreaterEqual(resource['elapsed_seconds'],0.)
        self.assertIn('lifetime',resource['memory_scope'])


class GSReuseTests(unittest.TestCase):
    def test_explicit_borrowing_never_runs_scf_or_closes_owner(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from dataclasses import replace
        from unittest.mock import Mock, patch
        from salmonpy.convergence import gs_response_evaluator, plan_dt_scan
        from salmonpy.examples.tddft_convergence import _conditions
        from salmonpy.examples._inputs import read_example
        calculation,_,_,_,_ = _conditions(read_example('tddft_convergence')['parameters'],None)
        events=[]
        class State:
            current=[0.,0.,0.]
            electron_number=32.
            def step(self,A):return [1.,0.,0.]
            def close(self):events.append('state-closed')
        class Model:
            def new_state(self,name):return State()
            def close(self):events.append('model-closed')
        gs=SimpleNamespace(calculation=calculation,material_id='silicon',
                           info=SimpleNamespace(converged=True),
                           tddft_model=lambda **kw:Model(),close=Mock())
        session=Mock()
        plan=plan_dt_scan(material_id='silicon',duration_fs=.001,
                          initial_dt=.04,levels=2,expected_electrons=32)
        source=Mock(side_effect=lambda trial,expected:nullcontext(gs))
        evaluate=gs_response_evaluator(session,calculation,plan,gs_source=source)
        self.assertEqual(source.call_count,0)
        result=evaluate({'material_id':'silicon','grid':{'counts':list(calculation.grid)}})
        session.run.assert_not_called()
        gs.close.assert_not_called()
        self.assertEqual(events.count('state-closed'),2)
        self.assertEqual(events.count('model-closed'),2)
        self.assertFalse(result['resources']['evaluator_started_scf'])
        self.assertIsNone(result['resources']['gs_elapsed_seconds'])
        self.assertGreaterEqual(result['resources']['gs_preparation_seconds'],0.)
        gs.calculation=replace(calculation,grid=(14,12,12))
        before=list(events)
        with self.assertRaises(InputError):
            evaluate({'material_id':'silicon','grid':{'counts':list(calculation.grid)}})
        self.assertEqual(events,before)
        gs.close.assert_not_called()

    def test_owned_loader_context_exits_on_mismatch(self):
        from contextlib import contextmanager
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.convergence import gs_response_evaluator, plan_dt_scan
        from salmonpy.examples.tddft_convergence import _conditions
        from salmonpy.examples._inputs import read_example
        calculation,_,_,_,_=_conditions(read_example('tddft_convergence')['parameters'],None)
        closed=[]
        @contextmanager
        def source(trial,expected):
            try:
                yield SimpleNamespace(material_id='other-material',calculation=calculation)
            finally:
                closed.append(True)
        evaluate=gs_response_evaluator(Mock(),calculation,
            plan_dt_scan(material_id='silicon',duration_fs=.001,levels=1),gs_source=source)
        with self.assertRaises(InputError):
            evaluate({'material_id':'silicon','grid':{'counts':list(calculation.grid)}})
        self.assertEqual(closed,[True])


class ImportedGSIdentityTests(unittest.TestCase):
    def test_imported_declarations_and_temperature_are_checked(self):
        try:
            import f90nml
        except ImportError:
            self.skipTest('optional f90nml required')
        from types import SimpleNamespace
        from salmonpy.convergence import _verify_gs_source
        from salmonpy.gs_input import describe_gs_input
        from salmonpy.examples.tddft_convergence import _conditions
        from salmonpy.examples._inputs import read_example
        calculation,_,_,_,_=_conditions(read_example('tddft_convergence')['parameters'],None)
        text=calculation.input_text()
        def metadata(value):
            return describe_gs_input(value, assets=calculation.input_assets,
                                     material_id='silicon', origin='imported')
        gs=SimpleNamespace(calculation=None,material_id='silicon',input_metadata=lambda:metadata(text))
        _verify_gs_source(gs,calculation,'silicon',None)
        gs.input_metadata=lambda:metadata(text.replace('nelec=32','temperature=0.001, nelec=32'))
        with self.assertRaises(InputError):_verify_gs_source(gs,calculation,'silicon',None)

    def test_remote_source_rejection_precedes_collective_state_operations(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import Mock
        from salmonpy.convergence import gs_response_evaluator,plan_dt_scan
        from salmonpy.examples.tddft_convergence import _conditions
        from salmonpy.examples._inputs import read_example
        calculation,_,_,_,_=_conditions(read_example('tddft_convergence')['parameters'],None)
        comm=SimpleNamespace(allgather=lambda local:[local,'remote incompatible input'])
        gs=SimpleNamespace(calculation=calculation,material_id='silicon',
                           session=SimpleNamespace(comm=comm),tddft_model=Mock())
        evaluate=gs_response_evaluator(None,calculation,
            plan_dt_scan(material_id='silicon',duration_fs=.001,levels=1),
            gs_source=lambda trial,expected:nullcontext(gs))
        with self.assertRaisesRegex(InputError,'remote incompatible'):
            evaluate({'material_id':'silicon','grid':{'counts':list(calculation.grid)}})
        gs.tddft_model.assert_not_called()


class SavedGSApplicationTests(unittest.TestCase):
    def test_explicit_sources_prepare_without_opening_saved_data(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock
        from salmonpy.examples.tddft_convergence import _conditions, _gs_sources
        from salmonpy.examples._inputs import read_example
        config=read_example('tddft_convergence')['parameters']
        calculation,plan,_,_,_=_conditions(config,None)
        with tempfile.TemporaryDirectory() as tmp:
            config['gs_source']={'mode':'saved','entries':[{
                'grid':list(calculation.grid),'kmesh':list(calculation.kmesh),
                'directory':'not-created-yet','input_file':'gs.inp'}]}
            sources,missing=_gs_sources(config,calculation,plan,Path(tmp)/'input.json')
            self.assertEqual(missing,[])
            item=next(iter(sources.values()))
            self.assertEqual(item['directory'],str((Path(tmp)/'not-created-yet').resolve()))
            self.assertFalse(Path(item['directory']).exists())
            config['gs_source']['entries']=[]
            _,missing=_gs_sources(config,calculation,plan,Path(tmp)/'input.json')
            self.assertEqual(len(missing),1)
            config['gs_source']['mode']='automatic'
            with self.assertRaises(InputError):_gs_sources(config,calculation,plan,None)

    def test_missing_saved_source_cannot_fall_back_to_scf(self):
        import tempfile,json,sys
        from pathlib import Path
        from unittest.mock import patch
        from salmonpy.examples import tddft_convergence as app
        from salmonpy.examples._inputs import read_example
        config=read_example('tddft_convergence')
        config['parameters']['gs_source']={'mode':'saved','entries':[]}
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'input.json';file.write_text(json.dumps(config), encoding='utf-8')
            with patch.dict(sys.modules,{'mpi4py':None,'salmonpy.native_gs':None}), \
                 patch.object(sys,'argv',['app','--input',str(file),'--run',
                     '--build','not-opened.json','--output',str(Path(tmp)/'run')]):
                with self.assertRaises(SystemExit) as error:app.main()
                self.assertEqual(error.exception.code,2)
            self.assertFalse((Path(tmp)/'run').exists())


class IndependentDtDiagnosticTests(unittest.TestCase):
    def test_matching_current_does_not_certify_electron_conservation(self):
        from salmonpy.convergence import plan_dt_scan, run_dt_scan

        class State:
            def __init__(self, dt):
                self.dt = dt
                self.time = 0.
                self.current = np.zeros(3)

            def step(self, A):
                self.time += self.dt
                self.current = np.asarray(A) * self.time
                return self.current

            def close(self):
                pass

        plan = plan_dt_scan(duration_fs=.01, levels=3, material_id='synthetic')
        report = run_dt_scan(plan, State,
            electron_number=lambda state: 8 * (1 - 2e-4 * state.time),
            current_atol=1e-12, current_rtol=1e-10)
        self.assertIsNotNone(report['current_converged_dt_au'])
        self.assertIsNone(report['norm_acceptable_dt_au'])
        self.assertTrue(all(row['status'] == 'complete' for row in report['trials']))
        self.assertTrue(all(not row['norm_within_tolerance'] for row in report['trials']))
        self.assertFalse(report['physical_accuracy_certified'])
