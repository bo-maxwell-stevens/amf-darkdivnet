#!/usr/bin/env python3
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.data import load_dataset, prepare_experiment_data
from src.loco import DESIGN, continent_assignments, read_fold, run_loco_fold
from src.model import TrainingOptions

def write_csv(frame, path):
    temp=path.with_suffix(path.suffix+'.tmp'); frame.to_csv(temp,index=False); os.replace(temp,path)
def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--design-root',type=Path,required=True); p.add_argument('--task-index',type=int,required=True); p.add_argument('--smoke-test',action='store_true'); a=p.parse_args()
    task=pd.read_csv(a.design_root/'task_manifest.csv').query('task_index == @a.task_index')
    if len(task)!=1: raise ValueError('Unknown task index')
    t=task.iloc[0]; out=a.design_root/'runs'/t.experiment_id/f'fold_{int(t.fold_id):03d}'
    if (out/'complete.json').exists() and not a.smoke_test: return
    raw=load_dataset(); prepared=prepare_experiment_data(raw,t.response,t.predictor_set); ids=prepared.df.SampleID_x.astype(str)
    x=prepared.x.copy(); x.index=ids; y=prepared.y.copy(); y.index=ids
    groups=continent_assignments(raw); groups.index=raw.SampleID_x.astype(str); groups=groups.loc[ids]
    fold=read_fold(a.design_root,t.response,int(t.fold_id)); test_ids=fold.loc[fold.subset.eq('test'),'sample_id'].tolist()
    result=run_loco_fold(x,y,groups,test_ids,TrainingOptions(n_iter=config.SMOKE_N_ITER if a.smoke_test else config.DEFAULT_N_ITER,n_perm_repeats=0),config.RANDOM_SEED_BASE+int(t.fold_id))
    out.mkdir(parents=True,exist_ok=True); pred=pd.DataFrame({'sample_id':test_ids,'continent':groups.loc[test_ids].to_numpy(),'y_true':y.loc[test_ids].to_numpy(),'y_pred':result['prediction'],'training_mean_prediction':result['metrics']['training_mean_prediction']}); pred['residual']=pred.y_true-pred.y_pred; pred['absolute_error']=pred.residual.abs(); pred['squared_error']=pred.residual**2
    result['features']=result['features'].rename_axis('sample_id').reset_index()
    result['shap']=result['shap'].rename_axis('sample_id').reset_index()
    for f in (pred,result['features'],result['shap']):
        f.insert(0,'design',DESIGN); f.insert(1,'response',t.response); f.insert(2,'predictor_set',t.predictor_set); f.insert(3,'experiment_id',t.experiment_id); f.insert(4,'fold_id',int(t.fold_id)); f.insert(5,'held_out_continent',t.held_out_continent)
    result['shap'].insert(6,'shap_expected_value',result['metrics']['shap_expected_value'])
    write_csv(pred,out/'test_predictions.csv'); write_csv(result['features'],out/'held_out_features.csv'); write_csv(result['shap'],out/'held_out_shap.csv'); write_csv(result['feature_map'],out/'shap_feature_map.csv')
    (out/'metrics.json').write_text(json.dumps({**result['metrics'],'smoke_test':a.smoke_test},default=str,indent=2))
    artifacts = {name: sha256(out / name) for name in ['metrics.json','test_predictions.csv','held_out_features.csv','held_out_shap.csv','shap_feature_map.csv']}
    (out/'complete.json').write_text(json.dumps({'state':'complete','task_index':a.task_index,'smoke_test':a.smoke_test,'artifacts':artifacts}, indent=2))
if __name__=='__main__': main()
