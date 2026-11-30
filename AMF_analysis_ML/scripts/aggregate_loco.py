#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.loco import read_fold
def sha256(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()
def metrics(d):
    return {'n_oof_rows':len(d),'pooled_oof_r2':r2_score(d.y_true,d.y_pred),'pooled_oof_rmse':mean_squared_error(d.y_true,d.y_pred)**.5,'pooled_oof_mae':mean_absolute_error(d.y_true,d.y_pred),'training_mean_reference_r2':r2_score(d.y_true,d.training_mean_prediction)}
def main():
 p=argparse.ArgumentParser(); p.add_argument('--design-root',type=Path,required=True); a=p.parse_args(); root=a.design_root; reports=root/'reports'; reports.mkdir(exist_ok=True); tasks=pd.read_csv(root/'task_manifest.csv'); frames=[]; fs=[]; ss=[]; missing=[]; legacy_completion_without_hash=0
 for t in tasks.itertuples():
  d=root/'runs'/t.experiment_id/f'fold_{t.fold_id:03d}'
  required=['complete.json','metrics.json','test_predictions.csv','held_out_features.csv','held_out_shap.csv','shap_feature_map.csv']
  if not all((d/n).exists() for n in required): missing.append({'task_index':t.task_index,'reason':'missing artifacts'}); continue
  complete=json.loads((d/'complete.json').read_text())
  if complete.get('state') != 'complete': missing.append({'task_index':t.task_index,'reason':'not complete'}); continue
  if complete.get('smoke_test'): missing.append({'task_index':t.task_index,'reason':'smoke output'}); continue
  if complete.get('artifacts') and any(sha256(d/name) != digest for name,digest in complete['artifacts'].items()): missing.append({'task_index':t.task_index,'reason':'artifact digest mismatch'}); continue
  if not complete.get('artifacts'): legacy_completion_without_hash += 1
  metric=json.loads((d/'metrics.json').read_text())
  if metric.get('smoke_test'): missing.append({'task_index':t.task_index,'reason':'smoke output'}); continue
  prediction=pd.read_csv(d/'test_predictions.csv'); feature=pd.read_csv(d/'held_out_features.csv'); shap=pd.read_csv(d/'held_out_shap.csv')
  fold=read_fold(root,t.response,int(t.fold_id)); expected=fold.loc[fold.subset.eq('test'),'sample_id'].tolist()
  id_column='sample_id' if 'sample_id' in feature.columns and 'sample_id' in shap.columns else 'SampleID_x'
  if prediction['sample_id'].tolist() != expected or feature[id_column].tolist() != expected or shap[id_column].tolist() != expected: missing.append({'task_index':t.task_index,'reason':'fold membership mismatch'}); continue
  metadata={'design','response','predictor_set','experiment_id','fold_id','held_out_continent',id_column,'shap_expected_value'}
  shap_features=[column for column in shap.columns if column not in metadata]
  if set(feature.columns)-metadata != set(shap.columns)-metadata: missing.append({'task_index':t.task_index,'reason':'feature/SHAP schema mismatch'}); continue
  reconstructed=shap['shap_expected_value']+shap[shap_features].sum(axis=1)
  if not np.allclose(reconstructed.to_numpy(),prediction['y_pred'].to_numpy(),rtol=0.0,atol=1e-8): missing.append({'task_index':t.task_index,'reason':'SHAP additivity mismatch'}); continue
  frames.append(prediction); fs.append(feature); ss.append(shap)
 pd.DataFrame(missing).to_csv(reports/'missing_or_invalid_tasks.csv',index=False)
 if missing: raise RuntimeError(f'{len(missing)} LOCO tasks missing')
 oof=pd.concat(frames,ignore_index=True); oof.to_csv(reports/'oof_predictions_long.csv',index=False); pd.concat(fs,ignore_index=True).to_csv(reports/'held_out_features_wide.csv',index=False); pd.concat(ss,ignore_index=True).to_csv(reports/'held_out_shap_wide.csv',index=False)
 rows=[]; continent=[]
 for (r,pred),d in oof.groupby(['response','predictor_set']): rows.append({'response':r,'predictor_set':pred,**metrics(d)})
 for (r,pred,c),d in oof.groupby(['response','predictor_set','continent']):
  row={'response':r,'predictor_set':pred,'continent':c,'n_test':len(d),'n_train':int(len(oof.loc[(oof.response==r)&(oof.predictor_set==pred)])-len(d)),'rmse':mean_squared_error(d.y_true,d.y_pred)**.5,'mae':mean_absolute_error(d.y_true,d.y_pred),'bias':d.residual.mean(),'mean_observed':d.y_true.mean(),'mean_predicted':d.y_pred.mean(),'r2':np.nan}
  if len(d)>=2 and d.y_true.nunique()>1: row['r2']=r2_score(d.y_true,d.y_pred)
  row['r2_unstable']=len(d)<5; continent.append(row)
 summary=pd.DataFrame(rows); base=summary.query("predictor_set=='baseline_only'")[['response','pooled_oof_r2']].rename(columns={'pooled_oof_r2':'baseline_oof_r2'}); summary=summary.merge(base,on='response'); summary['delta_oof_r2_vs_baseline']=summary.pooled_oof_r2-summary.baseline_oof_r2; summary.to_csv(reports/'oof_metrics_by_experiment.csv',index=False); pd.DataFrame(continent).to_csv(reports/'continent_metrics.csv',index=False)
 c100=pd.read_csv(config.REPO_ROOT/'results/common_split_reports/summary_C100.csv')[['response','predictor_set','r2_mean','rmse_mean']]; loso=pd.read_csv(config.REPO_ROOT/'results/loso_shap/reports/oof_metrics_by_experiment.csv')[['response','predictor_set','pooled_oof_r2','pooled_oof_rmse']]; summary.merge(c100,on=['response','predictor_set']).merge(loso,on=['response','predictor_set'],suffixes=('_loco','_loso')).to_csv(reports/'c100_loso_loco_comparison.csv',index=False)
 (reports/'validation_report.json').write_text(json.dumps({'status':'complete','n_tasks':len(tasks),'design':'LOCO_v1','legacy_completion_without_hash':legacy_completion_without_hash},indent=2))
if __name__=='__main__': main()
