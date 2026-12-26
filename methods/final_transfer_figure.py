"""Reproduce the paired synthetic-mechanism and behavioral-schema figure."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
args=parser.parse_args();root=args.root
a=json.loads((root/'results/drex_cross_task_axis.json').read_text())
g=json.loads((root/'results/gemma_duration_schema.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
fig,axs=plt.subplots(1,2,figsize=(10.8,4.1),layout='constrained')
colors=['#247e88','#6579b1'];ax=axs[0]
for j,(cat,name) in enumerate([('semantic_decision','Semantic mapping'),('action_native_policy','Explicit action')]):
 for site in (55,63):
  d=[r for r in a['rows'] if r['category']==cat and r['site']==site]
  means={o:np.mean([r['specificity'] for r in d if r['origin']==o]) for o in sorted({r['origin'] for r in d})}
  x=(0 if site==55 else 1)+(j-.5)*.23
  ax.scatter(x+np.linspace(-.055,.055,6),list(means.values()),color=colors[j],alpha=.8,s=27,label=name if site==55 else None,zorder=3)
  ax.hlines(np.mean(list(means.values())),x-.09,x+.09,color=colors[j],lw=3)
  n=sum(r['action_transfer'] for r in d)
  ax.text(x,-2.05,f'{n}/12',ha='center',color=colors[j],fontsize=10,fontweight='bold')
ax.axhline(0,color='#9aa5ae',lw=.8)
ax.set_xticks([0,1],['Block 55','Block 63']);ax.set_ylim(-3.3,23);ax.set_ylabel('Specificity (signed log-odds)');ax.set_title('A  |  Directional sensitivity and transfer',loc='left',fontweight='bold');ax.legend(frameon=False,loc='upper left',fontsize=9);ax.text(-.32,-2.05,'Transfer:',ha='right',fontsize=8,color='#536878')
ax=axs[1];arms=g['schema_relational']['arms']; dur=g['arm_summary']['relational_mapping']
cats=['Explicit','Relational\nnormal','Relational\nreversed']
def frac(group,prefix): 
 vals=[v for k,v in group.items() if k.startswith(prefix[0]) and (prefix[1] is None or k.endswith(prefix[1]))]
 return sum(v['direction_correct'] for v in vals)/sum(v['assigned'] for v in vals)
prefixes=[('explicit',None),('relational','normal'),('relational','reversed')]
pre=[frac(dur,p) for p in prefixes];post=[frac(arms,p) for p in prefixes]
x=np.arange(3)
ax.bar(x-.18,pre,.34,color='#99b8c0',label='Duration/mapping DEV');ax.bar(x+.18,post,.34,color='#247e88',label='Schema DEV')
for i,(v,w) in enumerate(zip(pre,post)):
 den=[24,12,12][i]
 ax.text(i-.18,v+.025,f'{round(v*den)}/{den}',ha='center',fontsize=9)
 ax.text(i+.18,w+.025,f'{round(w*den)}/{den}',ha='center',fontsize=9)
ax.set_xticks(x,cats);ax.set_ylim(0,1.18);ax.set_ylabel('Correct physical direction');ax.set_yticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%']);ax.set_title('B  |  Direction accuracy in duration and\nschema DEV cohorts',loc='left',fontweight='bold',fontsize=10);ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2,fontsize=8)
fig.savefig(root/'figures/final_transfer_synthesis.svg',format='svg',metadata={'Date':None})
