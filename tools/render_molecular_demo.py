"""Render synchronized real-data demonstration; no simulation or source fitting."""
import ctypes as c
import hashlib
import json
from pathlib import Path
import numpy as np
from molecular_demo_input import read_configuration,read_json


def prepare_arrays(root,analysis):
    record=json.loads(Path(analysis).read_text(encoding='utf-8'));libpath=Path(record['library'])
    if hashlib.sha256(libpath.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('analysis library checksum differs')
    planes=[]
    for name in ('illuminate','combined','radiate'):
        with np.load(root/name/'plane.npz') as f:planes.append({k:f[k].copy() for k in f.files})
    base,full,rad=planes
    radiation_record=root/'radiate/record.json'
    independent=json.loads(radiation_record.read_text(encoding='utf-8'))['independent']
    for other in (full,rad):
        for name in ('steps','times','u','v','normal','axes'):np.testing.assert_array_equal(base[name],other[name])
        if base['E'].shape!=other['E'].shape:raise ValueError('field dimensions differ')
    with np.load(root/'molecule'/'observations.npz') as f:obs={k:f[k].copy() for k in f.files}
    with np.load(root/'molecule'/'density-change.npz') as f:density={k:f[k].copy() for k in f.files}
    offset=float(obs['field_time_origin'])
    np.testing.assert_allclose(density['times']+offset,base['times'],rtol=0,atol=1e-12)
    if len(density['delta_n'])!=len(base['E']):raise ValueError('density and field frames differ')
    lib=c.CDLL(str(libpath));lib.demo_fields.argtypes=[c.c_size_t]+[c.c_void_p]*7;lib.demo_fields.restype=c.c_int
    shape=base['E'].shape[:-1];values=[np.empty(shape) for _ in range(3)];error=np.empty(1)
    status=lib.demo_fields(int(np.prod(shape)),base['E'].ctypes.data,full['E'].ctypes.data,rad['E'].ctypes.data,
        *(v.ctypes.data for v in values),error.ctypes.data)
    if status:raise ValueError('nonfinite field values')
    background_peak=float(np.max(values[0]))
    full_power=[np.empty(shape) for _ in range(3)];zero=np.zeros_like(full['E']);dummy_error=np.empty(1)
    if lib.demo_fields(int(np.prod(shape)),full['E'].ctypes.data,full['E'].ctypes.data,zero.ctypes.data,
            *(v.ctypes.data for v in full_power),dummy_error.ctypes.data):raise ValueError('nonfinite total field')
    values[0]=full_power[0]
    scale=max(float(np.max(np.abs(rad['E']))),1e-30)
    if independent and error[0]>2e-10*scale+2e-18:raise ValueError('combined-minus-background disagrees with independent radiation')
    lib.demo_density.argtypes=[c.c_size_t]+[c.c_void_p]*3
    dipole=np.ascontiguousarray(obs['dipole']);initial=np.ascontiguousarray(np.broadcast_to(dipole[0],dipole.shape));change=np.empty_like(dipole)
    if lib.demo_density(dipole.size,dipole.ctypes.data,initial.ctypes.data,change.ctypes.data):raise ValueError('nonfinite dipole')
    if 'oneway_dipole' in obs:
        oneway=np.ascontiguousarray(obs['oneway_dipole']);first=np.ascontiguousarray(np.broadcast_to(oneway[0],oneway.shape));out=np.empty_like(oneway)
        if lib.demo_density(oneway.size,oneway.ctypes.data,first.ctypes.data,out.ctypes.data):raise ValueError('nonfinite one-way dipole')
        obs['oneway_dipole_change']=out
        delta=np.empty_like(oneway)
        if lib.demo_density(oneway.size,dipole.ctypes.data,oneway.ctypes.data,delta.ctypes.data):raise ValueError('nonfinite feedback difference')
        obs['feedback_difference']=delta
    if 'vacuum_E' in full:
        vacuum=np.ascontiguousarray(full['vacuum_E']);drive=np.empty_like(vacuum);structure=np.empty_like(vacuum)
        if lib.demo_density(vacuum.size,full['E'].ctypes.data,vacuum.ctypes.data,drive.ctypes.data):raise ValueError('nonfinite driving field')
        if lib.demo_density(vacuum.size,drive.ctypes.data,base['E'].ctypes.data,structure.ctypes.data):raise ValueError('nonfinite structure return')
        zeros=np.zeros_like(structure);powers=[np.empty(shape) for _ in range(3)];discard=np.empty(1)
        if lib.demo_fields(int(np.prod(shape)),zeros.ctypes.data,structure.ctypes.data,structure.ctypes.data,
                *(v.ctypes.data for v in powers),discard.ctypes.data):raise ValueError('nonfinite return intensity')
        obs['structure_return_intensity']=powers[1]
    return base,values,density,obs,change,dict(
        synchronized=True,field_frames=len(base['times']),field_step_first=int(base['steps'][0]),
        molecular_clock_offset_au=offset,independent_radiation_check=independent,superposition_max_abs_error=float(error[0]) if independent else None,
        superposition_relative_to_radiation=float(error[0]/scale) if independent else None,
        radiation_field_peak_au=scale,baseline_field_peak_au=float(np.max(np.abs(base['E']))),
        background_intensity_peak_au=background_peak,total_intensity_peak_au=float(np.max(values[0])),radiation_intensity_peak_au=float(np.max(values[1])),
        signed_intensity_difference_peak_au=float(np.max(np.abs(values[2]))),
        electron_density_change_peak=float(np.max(np.abs(density['delta_n']))),
        electron_number_initial=float(obs['electron_number'][0]),electron_number_final=float(obs['electron_number'][-1]),
        source=('actual independent illumination, radiation-only, and illumination-plus-current FDTD calculations' if independent else 'actual feedback simulation minus independently computed molecule-free illumination'),
        structure_return_intensity_peak_au=(float(np.max(obs['structure_return_intensity'])) if 'structure_return_intensity' in obs else None),
        feedback_dipole_max_abs_difference_au=(float(np.max(np.abs(obs['feedback_difference']))) if 'feedback_difference' in obs else None),
        feedback_into_molecule=bool(read_configuration(root)['feedback']),radiation_source='coarse-grained molecular charge dipole',
        intensity_definition='instantaneous |E|^2 proxy, not cycle-averaged Poynting flux',
        physical_convergence=False)


def render(root,analysis,*,output_name=None,render_input=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import Normalize,SymLogNorm,LogNorm
    from matplotlib import font_manager
    root=Path(root);cfg=read_configuration(root)
    settings=read_json(render_input) if render_input is not None else cfg['render']
    out=root/(output_name if output_name is not None else settings['output_name']);out.mkdir(exist_ok=False)
    base,values,density,obs,dipole,report=prepare_arrays(root,analysis)
    independent=report['independent_radiation_check']
    available={font.name for font in font_manager.fontManager.ttflist}
    chosen=next((name for name in settings['font_families'] if name in available or name=='sans-serif'),'sans-serif')
    plt.rcParams['font.family']=chosen
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f7f9fc','axes.facecolor':'white'})
    au_fs=.02418884326505;bohr_nm=.052917721067
    times=base['times']*au_fs;trace_times=(obs['times']+float(obs['field_time_origin']))*au_fs
    from salmonpy.geometry import Grid,Geometry,Shape
    mesh=Grid.from_local_plan(cfg['local_grid'])
    u,v=cfg['plane']['axes'];normal=cfg['plane']['normal_axis'];axis_names='xyz'
    ulabel=axis_names[u];vlabel=axis_names[v]
    xedges=base['u_edges']*bohr_nm;zedges=base['v_edges']*bohr_nm
    extent=[xedges[0],xedges[-1],zedges[0],zedges[-1]]
    ids=Geometry(mesh,tuple(Shape(**shape) for shape in cfg['geometry'])).material_ids()
    selected={u:np.searchsorted(mesh.coordinates[u],base['u']),v:np.searchsorted(mesh.coordinates[v],base['v']),
              normal:np.array([np.argmin(abs(mesh.coordinates[normal]-cfg['plane']['normal_position']))])}
    tile=ids[np.ix_(*(selected[axis] for axis in range(3)))]
    mask2=np.transpose(tile,(v,u,normal))[:,:,0]>0
    fig=plt.figure(figsize=tuple(settings['figure_size']),layout='constrained');gs=fig.add_gridspec(2,3,height_ratios=(1.05,1))
    axs=[fig.add_subplot(gs[0,j]) for j in range(3)]
    ax3=fig.add_subplot(gs[1,0],projection='3d');axp=fig.add_subplot(gs[1,1:])
    titles=[cfg['labels']['material']+'・格子点と全電場の断面',
            '分子由来の場\n|E（分子あり）−E（分子なし）|²',
            '電場強度の変化\n|E（分子あり）|²−|E（分子なし）|²']
    cmaps=settings['field_cmaps'];images=[];display_limits=[]
    for j,(ax,data) in enumerate(zip(axs,values)):
        maximum=max(float(np.quantile(np.abs(data),settings['upper_percentile']/100.)),1e-35)
        display_limits.append(maximum)
        norm=(SymLogNorm(maximum*settings['signed_linear_fraction'],vmin=-maximum,vmax=maximum) if j==2 else
              LogNorm(maximum*10.**(-settings['power_decades'][j]),maximum))
        im=ax.pcolormesh(xedges,zedges,data[0],shading='flat',cmap=cmaps[j],norm=norm)
        images.append(im)
        from matplotlib.colors import ListedColormap
        maskdata=np.ma.masked_where(~mask2,np.ones_like(mask2))
        ax.pcolormesh(xedges,zedges,maskdata,shading='flat',cmap=ListedColormap(['#b8c6d1']),vmin=0,vmax=1,alpha=.68,zorder=3)
        ax.contour(base['u']*bohr_nm,base['v']*bohr_nm,mask2.astype(float),levels=[.5],colors=['white'],linewidths=1,alpha=.7)
        ax.plot(cfg['molecule_position'][u]*bohr_nm,cfg['molecule_position'][v]*bohr_nm,'o',color='#00e6c3',ms=5,zorder=5)
        ax.set(title=titles[j],xlabel=ulabel+' (nm)',ylabel=vlabel+' (nm)',aspect='equal')
        colorbar=fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.06,pad=.06,extend='both' if j==2 else 'max');colorbar.set_label('電場の二乗 (a.u.)：固定尺度・上限超は飽和色')
        if j==2:
            ticks=np.array([-1.,0.,1.])*maximum
            colorbar.set_ticks(ticks)
            colorbar.set_ticklabels([f'{v:.1e}' if v else '0' for v in ticks])
    marker_stride=cfg['plane']['marker_stride']
    X,Z=np.meshgrid(base['grid_marker_u'][::marker_stride]*bohr_nm,base['grid_marker_v'][::marker_stride]*bohr_nm)
    axs[0].scatter(X,Z,s=settings['grid_marker_size'],c='#b9d0e0',alpha=settings['grid_marker_alpha'],zorder=4)
    axs[0].text(.02,.02,f'点：E{ulabel}格子の{ulabel}–{vlabel}投影（{marker_stride}点おき）',transform=axs[0].transAxes,color='white',fontsize=8,bbox=dict(facecolor='black',alpha=.5,edgecolor='none',pad=2))
    positions=density['positions'];dn=density['delta_n'];vmax=max(float(np.max(np.abs(dn))),1e-30)
    mask=np.max(np.abs(dn),axis=0)>vmax*settings['density_cutoff_fraction']
    points=positions[mask];selected=dn[:,mask]
    norm=Normalize(-vmax,vmax);cmap=plt.get_cmap(settings['density_cmap'])
    colors=cmap(norm(selected[0]));colors[:,3]=np.minimum(np.abs(selected[0])/vmax*settings['density_alpha_gain'],settings['density_alpha_max'])
    cloud=ax3.scatter(points[:,0],points[:,1],points[:,2],c=colors,s=settings['density_point_size'],depthshade=False,rasterized=True)
    atoms=cfg['molecule']['atoms'];atom_positions=np.array([atom['position_bohr'] for atom in atoms])
    for first,second in cfg['molecule']['bonds']:
        pair=atom_positions[[first,second]];ax3.plot(pair[:,0],pair[:,1],pair[:,2],color='#6b7280',lw=2)
    for atom,position in zip(atoms,atom_positions):
        style=settings['atom_styles'].get(atom['symbol'],settings['default_atom_style'])
        ax3.scatter(*position,s=style['size'],color=style['color'],edgecolor='#505b70',depthshade=False)
    limit=max(float(np.max(np.abs(points))) if len(points) else 0.,float(np.max(np.abs(atom_positions))),settings['minimum_molecule_extent'])
    ax3.set(xlim=(-limit,limit),ylim=(-limit,limit),zlim=(-limit,limit),xlabel='x (bohr)',ylabel='y (bohr)',zlabel='z (bohr)',
        title=cfg['molecule']['label']+'の電子数密度変化 Δn(r,t)\n赤：増加 ／ 青：減少')
    ax3.view_init(elev=settings['view_elevation'],azim=settings['view_azimuth'])
    sm=plt.cm.ScalarMappable(norm=norm,cmap=cmap);fig.colorbar(sm,ax=ax3,orientation='horizontal',fraction=.045,pad=.02).set_label('Δn (electron/bohr³)')
    for j,(color,name) in enumerate(zip(('#e35d6a','#21a69b','#5965d8'),('x','y','z'))):axp.plot(trace_times,dipole[:,j],color=color,label=f'Δp{name}',lw=1.3)
    if 'oneway_dipole' in obs:
        for j,color in enumerate(('#e35d6a','#21a69b','#5965d8')):axp.plot(trace_times,obs['oneway_dipole_change'][:,j],color=color,ls='--',alpha=.55,lw=.9,label='戻り場なし' if j==0 else None)
    cursor=axp.axvline(times[0],color='#182940',lw=1.5)
    axp.set(xlim=(times[0],times[-1]),xlabel='共通時刻 (fs)',ylabel='電荷双極子の変化 (e·bohr)',title='分子分極の時間発展：p(t) − p(0)')
    axp.grid(alpha=.18);axp.legend(loc='upper right',ncol=4)
    axp.text(.02,.94,(('実線：戻り場あり ／ 破線：戻り場なし' if 'oneway_dipole' in obs else '構造からの戻り場を含む分子の応答') if cfg['feedback'] else '空間依存E/H → 分子TDDFT → 電流源 → 放射・再散乱'),transform=axp.transAxes,va='top',fontsize=10,color='#354a64')
    title=fig.suptitle('',fontsize=17,color='#162b45')
    fine=cfg['local_grid']['minimum_spacing'];coarse=cfg['local_grid']['maximum_spacing']
    mode='双方向接続・直接真空自己場を除去' if cfg['feedback'] else '一方向接続'
    footer=(f"{mode} ／ 電子刻み{cfg['dt_electron']:g} au、光刻み{cfg['dt_light']:g} au ／ "
            f"局所格子 約{min(fine):.3g}〜{max(coarse):.3g} bohr ／ 定量的収束の検証前")
    fig.supxlabel(footer,fontsize=10)
    def update(k):
        for im,data in zip(images,values):
            im.set_array(data[k])
        colors=cmap(norm(selected[k]));colors[:,3]=np.minimum(np.abs(selected[k])/vmax*settings['density_alpha_gain'],settings['density_alpha_max'])
        cloud.set_facecolors(colors);cloud.set_edgecolors(colors)
        cursor.set_xdata([times[k],times[k]])
        title.set_text(f'{cfg["labels"]["illumination"]}   t = {times[k]:.3f} fs   （電子 {int(density["steps"][k])} ／ 光 {int(base["steps"][k])}）')
    writer=FFMpegWriter(fps=settings['fps'],codec='libx264',bitrate=settings['bitrate'],extra_args=['-pix_fmt','yuv420p','-threads',str(settings['encoder_threads'])])
    with writer.saving(fig,str(out/'molecular-radiation-demo.mp4'),dpi=settings['dpi']):
        for k in range(len(times)):
            update(k);writer.grab_frame()
            if k%50==0:print('render frame',k,'/',len(times),flush=True)
    k=int(np.argmax(np.max(np.abs(dn),axis=1)));update(k);fig.savefig(out/'overview.png',dpi=settings['dpi'])
    plt.close(fig)
    fig,ax=plt.subplots(figsize=tuple(settings['polarization_figure_size']),layout='constrained')
    for j,name in enumerate(('x','y','z')):ax.plot(trace_times,dipole[:,j],label=f'Δp{name}')
    ax.set(xlabel='時刻 (fs)',ylabel='電荷双極子変化 (e·bohr)',title=cfg['molecule']['label']+'の分極応答');ax.legend();ax.grid(alpha=.2)
    if 'oneway_dipole_change' in obs:
        for j in range(3):ax.plot(trace_times,obs['oneway_dipole_change'][:,j],ls='--',alpha=.5)
    fig.savefig(out/'polarization.png',dpi=settings['static_dpi']);fig.savefig(out/'polarization.pdf');plt.close(fig)
    if 'feedback_difference' in obs:
        fig,ax=plt.subplots(figsize=tuple(settings['polarization_figure_size']),layout='constrained')
        for j,name in enumerate(('x','y','z')):ax.plot(trace_times,obs['feedback_difference'][:,j],label=name)
        ax.set(xlabel='時刻 (fs)',ylabel='双極子の差 (e·bohr)',title='戻り場あり − 戻り場なし');ax.legend();ax.grid(alpha=.2)
        fig.savefig(out/'feedback-difference.png',dpi=settings['static_dpi']);plt.close(fig)
    import subprocess
    # Separate views are cropped from the same encoded timeline; no time resampling.
    for name,crop in [('electric-fields','iw:trunc(ih/4)*2:0:0'),
                      ('molecular-radiation','trunc(iw/6)*2:trunc(ih/4)*2:trunc(iw/6)*2:0'),
                      ('intensity-change','trunc(iw/6)*2:trunc(ih/4)*2:trunc(iw/6)*4:0'),
                      ('molecular-density','trunc(iw/6)*2:trunc(ih/4)*2:0:trunc(ih/4)*2')]:
        subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(out/'molecular-radiation-demo.mp4'),'-vf','crop='+crop,
            '-c:v','libx264','-crf',str(settings['crop_crf']),'-pix_fmt','yuv420p','-threads',str(settings['encoder_threads']),str(out/(name+'.mp4'))],check=True)
    if 'structure_return_intensity' in obs:
        returned=obs['structure_return_intensity'];maximum=max(float(np.quantile(returned,settings['upper_percentile']/100.)),1e-35)
        rf,ra=plt.subplots(figsize=tuple(settings['return_figure_size']),layout='constrained')
        ni=LogNorm(maximum*10.**(-settings['power_decades'][2]),maximum)
        rim=ra.pcolormesh(xedges,zedges,returned[0],shading='flat',cmap=settings['return_cmap'],norm=ni)
        ra.pcolormesh(xedges,zedges,np.ma.masked_where(~mask2,np.ones_like(mask2)),shading='flat',cmap=ListedColormap(['#b8c6d1']),vmin=0,vmax=1,alpha=.7)
        ra.plot(cfg['molecule_position'][u]*bohr_nm,cfg['molecule_position'][v]*bohr_nm,'o',color='#00e6c3',ms=5)
        ra.set(xlabel=ulabel+' (nm)',ylabel=vlabel+' (nm)',aspect='equal')
        rf.colorbar(rim,ax=ra,orientation='horizontal',pad=.08,extend='max').set_label('電場の二乗 (a.u.)：固定尺度・上限超は飽和色')
        rf.supxlabel('構造が分子の分極に応じて作る電場（直接真空自己場・照明は除く）',fontsize=9)
        rw=FFMpegWriter(fps=settings['fps'],codec='libx264',bitrate=settings['return_bitrate'],extra_args=['-pix_fmt','yuv420p','-threads',str(settings['encoder_threads'])])
        with rw.saving(rf,str(out/'structure-return-field.mp4'),dpi=settings['dpi']):
            for k,t in enumerate(times):
                rim.set_array(returned[k]);ra.set_title(f'分子へ戻る構造の場   t = {t:.3f} fs');rw.grab_frame()
        plt.close(rf)
    report.update(vacuum_radiation_reaction_included=False if cfg['feedback'] else None,nonuniform_grid=True,movie_frames=len(times),fps=settings['fps'],movie_seconds=len(times)/settings['fps'],fixed_color_scales=True,
        color_scale_policy=dict(power_decades=settings['power_decades'],signed_linear_fraction=settings['signed_linear_fraction'],upper_percentile=settings['upper_percentile'],panel_upper_limits_au=display_limits),
        density_display='fixed real-space point set; red positive / blue negative; point alpha encodes absolute density change',
        user_GS_reference_only=True)
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf-8')
    if independent:
        origin='照明のみ、分子電流のみ、照明と分子電流を含むFDTD計算を使い、差分と独立放射の一致を確認しています。'
    else:
        origin='放射場は、戻り場を含む本計算と、独立に計算した分子なし照明の実データの差です。この全長データで独立放射の再計算は行っていません。短時間の局所格子試験では独立放射との一致を確認しています。'
    if cfg['feedback']:
        coupling='分子電流が構造に誘起した場を空間依存E/HとしてTDDFTへ返します。同一区間の反復はせず、現在と過去の場から予測して分子を1回更新し、得られた電流でFDTDを進めて次の電子ステップへ渡します。'
        self_field='Hartree項を保ち、同じ分子電流の直接真空自己場を差し引きます。真空中の自己放射反作用は含めません。放射動画は直接場も含み、structure-return-field.mp4は直接場と照明を除いた構造の場です。'
        grid=f'局所格子 約{min(fine):.3g}〜{max(coarse):.3g} bohr'
    else:
        coupling='分子放射とLD構造での再散乱を計算する一方向接続で、分子への戻り場は含めません。'
        self_field='放射場には近傍電場も含み、遠方放射だけを抽出したものではありません。'
        grid=f'座標指定の格子 約{min(fine):.3g}〜{max(coarse):.3g} bohr'
    text=('＃ 近接場・分子応答・放射のデモ\n\n'
          '`molecular-radiation-demo.mp4` は全体、`electric-fields.mp4` は電場部分、`molecular-density.mp4` は電子密度変化です。'
          '`molecular-radiation.mp4` は分子由来の場、`intensity-change.mp4` は干渉を含む強度変化です。'
          '`polarization.png` とPDFは分子の電荷双極子変化です。\n\n'+origin+'\n\n'+coupling+'\n\n'+self_field+'\n\n'
          '図の|E|²は瞬時の電場二乗で、時間平均Poynting強度ではありません。各図の尺度は別で、動画全体では固定しています。上限は設定した全フレーム共通のパーセンタイルで、超過値は飽和色です。元の数値データは変更していません。'
          '電子密度はn(t)−n(0)、分極はp(t)−p(0)です。'
          +('破線は同じ格子での戻り場なし計算です。' if 'oneway_dipole' in obs else '')+'\n\n'
          +grid+'、固定イオン'+cfg['molecule']['label']+'のデモです。格子・時間・箱サイズを収束させた定量的分光ではありません。'
          '分子から返す源は電気双極子近似で、高次・磁気放射は含みません。双極子源の極近傍の値は格子幅に依存します。\n')
    (out/'README.md').write_text(text.replace('＃','#'), encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
