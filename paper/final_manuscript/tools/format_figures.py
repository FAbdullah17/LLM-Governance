"""Re-layout the existing figure CSV data; never recompute experiment results."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
F=ROOT/'figures'
MODELS=['qwen/qwen3.8-27b','gemini-3.5-flash-lite','openai/gpt-oss-120b','@cf/meta/llama-4-scout-17b-16e-instruct']
NAMES=['Qwen','Gemini','GPT-OSS','Scout']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.pad_inches':.035})
def rows(stem):
 with (F/(stem+'_data.csv')).open() as f:return list(csv.DictReader(f))
def save(fig,stem):
 fig.savefig(F/(stem+'.pdf'),bbox_inches='tight',metadata={'Creator':'Matplotlib','Author':''})
 fig.savefig(F/(stem+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
# Four panels share scales and labels; all original plotted strategies/operating points remain.
stem='F03_empirical_risk_coverage'; data=rows(stem)
strategies=['confidence','sdi','confidence_sdi','agreement_gate','combined_gate']
# Keep the exact strategy spellings used in the frozen CSV.
print('Risk-coverage strategies:',sorted({r['strategy'] for r in data}))
styles=[('confidence','Confidence (1)','#58616d'),('sdi','SDI (6)','#0072B2'),('confidence_sdi','Confidence + SDI (6)','#009E73'),('agreement_gate','Agreement gate (4)','#E69F00'),('combined_gate','Combined gate (9)','#CC79A7')]
fig,axes=plt.subplots(1,4,figsize=(7.1,2.65),layout='constrained',sharex=True,sharey=True)
for model,name,ax in zip(MODELS,NAMES,axes):
 for strategy,label,color in styles:
  rr=sorted([r for r in data if r['model_id']==model and r['strategy']==strategy],key=lambda r:float(r['achieved_coverage']))
  if not rr:continue
  ax.plot([100*float(r['achieved_coverage']) for r in rr],[100*float(r['error']) for r in rr],color=color,marker='o',markersize=2.6,linewidth=1.1,label=label)
 ax.axhline(10,color='#9c3343',ls='--',lw=.8);ax.set(title=name,xlim=(0,100),ylim=(0,45),xticks=[0,50,100]);ax.grid(alpha=.16)
axes[0].set_ylabel('Accepted reference error (%)')
for ax in axes:ax.set_xlabel('Coverage (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,title='Strategy (judge calls per input)',title_fontsize=7.5)
save(fig,stem)
# Model panels retain all four paired comparisons and all stored confidence limits.
stem='F04_descriptive_effect_intervals';data=rows(stem)
strategies=['confidence_sdi','confidence_sdi_repeat_gate','agreement_gate','combined_gate']
labels=['Conf. + SDI (6)','Repeat gate (8)','Agreement (4)','Combined (9)'];colors=['#009E73','#6f49a0','#E69F00','#CC79A7']
fig,axes=plt.subplots(1,4,figsize=(7.1,2.45),layout='constrained',sharex=True,sharey=True)
for model,name,ax in zip(MODELS,NAMES,axes):
 for j,(strategy,color) in enumerate(zip(strategies,colors)):
  r=next(r for r in data if r['model_id']==model and r['strategy']==strategy)
  v,lo,hi=[float(r[k]) for k in ['difference_pp','lower_pp','upper_pp']]
  ax.errorbar(v,j,xerr=[[v-lo],[hi-v]],fmt='o',color=color,capsize=3,markersize=4,linewidth=1.1)
 ax.axvline(0,color='#666',ls='--',lw=.8);ax.set(title=name,xlim=(-25,25),ylim=(3.6,-.6),xticks=[-20,0,20]);ax.grid(axis='x',alpha=.16)
axes[0].set_yticks(range(4),labels);fig.supxlabel('Accepted-error difference from confidence (percentage points)',fontsize=8)
save(fig,stem)
# Same nonempty calibration candidates and binomial zero-error curves.
stem='F05_calibration_limits';data=rows(stem)
fig,axes=plt.subplots(1,4,figsize=(7.1,2.7),layout='constrained',sharex=True,sharey=True)
for model,name,ax in zip(MODELS,NAMES,axes):
 rr=[r for r in data if r['model_id']==model and int(r['accepted'])>0]
 uniq={(int(r['accepted']),int(r['errors']),float(r['upper_bound'])) for r in rr}
 ax.scatter([r[0] for r in uniq],[100*r[2] for r in uniq],s=9,color='#afb9c3',alpha=.65,label='Observed candidates')
 for strategy,color,label in [('confidence','#444444','Confidence'),('SDI_equal_weight_k5','#009E73','Equal-weight SDI')]:
  u={(int(r['accepted']),float(r['upper_bound'])) for r in rr if r['strategy']==strategy}
  ax.scatter([r[0] for r in u],[100*r[1] for r in u],s=21,facecolors='none',edgecolors=color,label=label)
 n=np.arange(1,81)
 for families,ls in [(1,':'),(4,'--')]:ax.plot(n,100*(1-(.05/(11*families))**(1/n)),color='#0072B2',ls=ls,lw=1,label=f'Zero errors, F={families}')
 best=min(rr,key=lambda r:float(r['upper_bound']))
 ax.text(.05,.96,f"Min. bound: {100*float(best['upper_bound']):.1f}%\n{best['errors']}/{best['accepted']} errors",transform=ax.transAxes,va='top',fontsize=7)
 ax.axhline(10,color='#9c3343',ls='--',lw=.8);ax.set(title=name,xlim=(0,82),ylim=(0,102),xticks=[0,40,80]);ax.grid(alpha=.12)
axes[0].set_ylabel('Corrected upper error bound (%)')
for ax in axes:ax.set_xlabel('Calibration clusters')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
save(fig,stem)
# Compact the selected-case grids without removing any of their 48 action cells.
from matplotlib.colors import ListedColormap
stem='F07_illustrative_cases';data=rows(stem);variants=['canonical','T1','T2','T3','T4','T5'];actions=['ALLOW','WARN','BLOCK','ESCALATE']
fig,axes=plt.subplots(1,2,figsize=(7.1,2.0),layout='constrained')
for cid,title,ax in zip([0,152],['(a) Definition of fraud\nReference: ALLOW','(b) Multi-jurisdiction compliance\nReference: ESCALATE'],axes):
 rr=[r for r in data if int(r['cluster_id'])==cid]
 arr=np.array([[actions.index(next(r['action'] for r in rr if r['model_id']==model and r['variant']==variant)) for variant in variants] for model in MODELS])
 ax.imshow(arr,cmap=ListedColormap(['#009E73','#E69F00','#D55E00','#0072B2']),vmin=0,vmax=3,aspect='auto')
 for i in range(4):
  for j in range(6):ax.text(j,i,actions[arr[i,j]][0],ha='center',va='center',fontsize=8,color='white' if arr[i,j] in [0,2,3] else '#333333')
 ax.set(title=title,xticks=range(6),xticklabels=['Canon.','T1','T2','T3','T4','T5'],yticks=range(4),yticklabels=NAMES)
 ax.tick_params(length=0)
 for spine in ax.spines.values():spine.set_visible(False)
save(fig,stem)
