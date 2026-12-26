"""Reproduce public figures on context competence and matched rescue using derived data only."""
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'text.color':'#152e3f','axes.labelcolor':'#152e3f','xtick.color':'#526777','ytick.color':'#526777'})
def save(fig,p,description):
    fig.savefig(p,metadata={'Date':None,'Description':description})
    plt.close(fig)
def context(d,out):
    a=d['results'];fig,axs=plt.subplots(2,1,figsize=(7.4,6.8),layout='constrained',gridspec_kw={'height_ratios':[1.35,1]})
    ax=axs[0]
    vals=[a['temporal_aliasing']['arms']['ordered']['correct'],a['temporal_aliasing']['arms']['duplicate']['correct'],a['prediction_planning']['arms']['rule']['correct'],a['prediction_planning']['arms']['outcomes']['correct'],a['memory_transfer']['arms']['relevant']['correct'],a['memory_transfer']['arms']['irrelevant']['correct'],a['memory_transfer']['arms']['misleading']['correct']]
    labels=['Ordered: brake','Duplicate: either key','Two-tick rule','Supplied outcomes','Relevant supplied rule','Irrelevant note','Reversed supplied rule']
    y=np.arange(len(vals));ax.barh(y,[12]*len(y),color='#edf0ef',height=.62)
    for i,v in enumerate(vals):
        ax.barh(i,v,color='#137e82' if i in (0,2,3,4) else '#a9b4b6',height=.62)
        ax.text(v+.15,i,f'{v}/12',va='center',fontsize=10)
    ax.set(yticks=y,yticklabels=labels,xlim=(0,13.4),xticks=[0,3,6,9,12],xlabel='Matches to original reference action',title='A  Reading context can help or misdirect the action')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
    ax=axs[1];cats=['prediction_planning','memory_transfer'];labels=['Two-tick rule','Relevant supplied rule'];ys=np.arange(2)
    vals=[a[c]['action_transfer']/a[c]['recipient_cases']*100 for c in cats];ctrl=[a[c]['orthogonal_transfer']/a[c]['orthogonal_cases']*100 for c in cats]
    ax.barh(ys-.17,vals,height=.28,color='#b96126',label='Against axis')
    ax.barh(ys+.17,ctrl,height=.28,color='#a9b4b6',label='Orthogonal ±')
    for i in range(2):ax.text(vals[i]+1,i-.17,'12/12',va='center');ax.text(ctrl[i]+1,i+.17,'0/24',va='center')
    ax.set(yticks=ys,yticklabels=labels,xlim=(0,114),xticks=[0,25,50,75,100],xlabel='Opposite-action transfer (%)',title='B  B63 axis manipulation transfers the decision')
    ax.invert_yaxis();ax.legend(loc='lower center',bbox_to_anchor=(.5,-.43),ncol=2,frameon=False);ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
    save(fig,out/'drex_context_results.svg','12 recipient cases per condition, six origins; ambiguous reference labels are not accuracy.')
def rescue(g,out):
    arms=['donor','opposite_explicit','orthogonal_plus','orthogonal_minus'];labels=['Right donor','Left matched control','Orthogonal +','Orthogonal −']
    fig,axs=plt.subplots(1,2,figsize=(8,4.4),sharey=True,layout='constrained')
    for ax,site in zip(axs,['30','45']):
        y=np.arange(4);l=[g['outcome_distribution'][site][a].get('hold ArrowLeft',0) for a in arms];other=[g['outcome_distribution'][site][a].get('other',0) for a in arms]
        ax.barh(y,l,color='#b96126',label='Wrong left hold',height=.58)
        ax.barh(y,other,left=l,color='#aeb8bf',label='Other action form',height=.58)
        for i in range(4):
            if l[i]:ax.text(l[i]/2,i,str(l[i]),ha='center',va='center',color='white',fontweight='bold')
            if other[i]:ax.text(l[i]+other[i]/2,i,str(other[i]),ha='center',va='center',color='#152e3f',fontweight='bold')
        ax.set(yticks=y,yticklabels=labels,xticks=[0,2,4,6],xlim=(0,6.35),xlabel='Selected origins',title=f'Block {site}')
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    axs[0].invert_yaxis()
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='outside lower center',frameon=False)
    fig.suptitle('No intervention recovered the required right hold',weight='bold')
    save(fig,out/'gemma_matched_rescue.svg','Six selected wrong-left recipients per block and arm; 0/48 correct patches.')
if __name__=='__main__':
    p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
    context(json.loads((p/'results/drex_context.json').read_text()),p/'figures')
    rescue(json.loads((p/'results/gemma_matched_neural.json').read_text()),p/'figures')
