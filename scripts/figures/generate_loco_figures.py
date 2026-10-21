#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'AMF_analysis_ML'))
from src import config
from src.plotting import plot_r2_heatmap
def heat(frame,value,path,title):
 fig,ax=plt.subplots(figsize=(12,5)); pivot=frame.pivot(index='response',columns='predictor_set',values=value); im=ax.imshow(pivot,aspect='auto',cmap='RdBu_r'); ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=35,ha='right'); ax.set_yticks(range(len(pivot.index)),pivot.index); [ax.text(j,i,f'{v:.2f}' if pd.notna(v) else 'NA',ha='center',va='center') for i,row in enumerate(pivot.to_numpy()) for j,v in enumerate(row)]; fig.colorbar(im,ax=ax,label=value); ax.set_title(title); fig.tight_layout(); fig.savefig(path,dpi=250,bbox_inches='tight'); fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight'); plt.close(fig)
def main():
 p=argparse.ArgumentParser(); p.add_argument('--design-root',type=Path,default=ROOT/'results'/'loco_shap'); a=p.parse_args(); reports=a.design_root/'reports'; out=config.FINAL_MAIN_DIR; m=pd.read_csv(reports/'oof_metrics_by_experiment.csv'); heat(m,'pooled_oof_r2',out/'FigureA_loco_pooled_oof_r2.png','LOCO pooled out-of-fold R²'); heat(m,'pooled_oof_rmse',out/'FigureB_loco_pooled_rmse.png','LOCO pooled out-of-fold RMSE'); c=pd.read_csv(reports/'continent_metrics.csv'); fig,axes=plt.subplots(2,3,figsize=(17,9));
 for col,response in enumerate(['AMF_AMF','nlfa_16_1w5','plfa_s16_1w5']):
  d=c[c.response.eq(response)];
  for row,value in enumerate(['r2','rmse']):
   pivot=d.pivot(index='continent',columns='predictor_set',values=value); ax=axes[row,col]; im=ax.imshow(pivot,aspect='auto',cmap='RdBu_r' if value=='r2' else 'viridis'); ax.set_title(f'{response}: {value.upper()}'); ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=45,ha='right',fontsize=7); ax.set_yticks(range(len(pivot.index)),[f'{x} (n={int(d[d.continent.eq(x)].n_test.iloc[0])})' for x in pivot.index],fontsize=8); [ax.text(j,i,'NA' if pd.isna(v) else f'{v:.2f}',ha='center',va='center',fontsize=7) for i,r in enumerate(pivot.to_numpy()) for j,v in enumerate(r)]; fig.colorbar(im,ax=ax,fraction=.04)
 fig.tight_layout(); fig.savefig(out/'FigureC_loco_continent_performance.png',dpi=250,bbox_inches='tight'); fig.savefig(out/'FigureC_loco_continent_performance.pdf',bbox_inches='tight')
if __name__=='__main__': main()
