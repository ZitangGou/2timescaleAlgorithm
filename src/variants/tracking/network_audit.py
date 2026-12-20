"""Linear-time audit of replayed network equations; avoids per-step full-data copies."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

def node_id(c):
    return int(str(c).rsplit('_N',1)[-1])

def audit_network(data,process,params,pv,output):
    keys=['vs','p_ins','p_gs','p_bras','p_bs']
    arrays={};columns={}
    for k in keys:
        frame=data.get(k)
        if frame is None:continue
        cols=[];indices=[]
        for j,c in enumerate(frame.columns):
            try:cols.append(node_id(c));indices.append(j)
            except ValueError:continue
        arrays[k]=frame.iloc[:,indices].to_numpy(float)
        columns[k]={c:j for j,c in enumerate(cols)}
    n=len(arrays['p_ins'])
    records=[]
    for t in range(n):
        df=process.DFs_noStop[t]
        names=df['name'].to_numpy(int);classes=df['class'].to_numpy(int)
        v=np.array([arrays['vs'][t,columns['vs'][i]] for i in names])
        if not np.isfinite(v).all():raise ValueError(f'Missing active-node voltage at {t}')
        yv=process.Ys[t]@v
        is_tss=classes==1;is_train=~is_tss
        tss_names=names[is_tss];train_names=names[is_train]
        pin=np.array([arrays['p_ins'][t,columns['p_ins'][i]] for i in tss_names])
        pg=np.array([arrays['p_gs'][t,columns['p_gs'][i]] for i in tss_names])
        bra=np.array([arrays['p_bras'][t,columns['p_bras'][i]] if 'p_bras' in arrays and i in columns['p_bras'] else 0. for i in train_names])
        full=process.DFs[t]
        full_p=dict(zip(full['name'].to_numpy(int),full['P'].to_numpy(float)))
        stop=np.zeros(len(tss_names))
        td=df.loc[is_tss]
        for j,(up,down) in enumerate(zip(td['upStop'].to_numpy(),td['downStop'].to_numpy())):
            if up>0:stop[j]-=full_p.get(int(up),0.)
            if down>0 and down!=up:stop[j]-=full_p.get(int(down),0.)
        station_res=-(v*yv)[is_tss]-(v[is_tss]*(params.E-v[is_tss])/params.Rs+pg+stop)
        train_load=df['P'].to_numpy(float)[is_train]
        train_res=(v*yv)[is_train]-(train_load+bra)
        maxabs=lambda x:float(np.max(np.abs(x))) if len(x) else 0.
        maxpos=lambda x:float(max(0,np.max(x))) if len(x) else 0.
        row={'source_eq_mw':maxabs(pin-params.E*(params.E-v[is_tss])/params.Rs),
             'station_balance_mw':maxabs(station_res),'train_balance_mw':maxabs(train_res),
             'reverse_mw':maxpos(-pin),
             'tss_voltage_kv':max(maxpos(params.v_tss_min-v[is_tss]),maxpos(v[is_tss]-params.v_tss_max)),
             'train_voltage_kv':max(maxpos(params.v_train_min-v[is_train]),maxpos(v[is_train]-params.v_train_max)),
             'brake_power_mw':max(maxpos(-bra),maxpos(bra-np.minimum(params.p_brake_max,np.maximum(-train_load,0)))),
             'reverse_kwh':float(np.maximum(-pin,0).sum()/3.6)}
        if 'p_bs' in arrays:
            pb=np.array([arrays['p_bs'][t,columns['p_bs'][i]] for i in tss_names])
            pvs=np.array([float(pv.iloc[t][i]) if i in pv.columns else float(pv.iloc[t][str(i)]) for i in tss_names])
            row['pv_battery_eq_mw']=maxabs(pg+pb-pvs)
        records.append(row)
    names=records[0].keys()
    summary={'steps':n,'tolerance_power_mw':1e-5,'tolerance_voltage_kv':1e-5,
             'threshold_note':'Reporting threshold, not a relaxation of optimization constraints; raw maxima and counts retained.',
             'metrics':{k:{'max':max(r[k] for r in records),'steps_above_1e_5':sum(r[k]>1e-5 for r in records)} for k in names if k!='reverse_kwh'},
             'total_reverse_energy_kwh':sum(r['reverse_kwh'] for r in records)}
    summary['all_reported_constraints_within_tolerance']=all(v['steps_above_1e_5']==0 for v in summary['metrics'].values())
    output=Path(output);output.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    return summary
