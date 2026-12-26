"""Reproduce descriptive plots from the public derived Gemma statistics.
No model, raw activation vectors, GPU or new experimental observations required.
"""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def summarize(data):
    out={}
    for s,v in data['sites'].items():
        rows=v['rows']
        x=np.array([r['right_shift'] for r in rows],dtype=float)
        assert len(x)==6 and len({r['origin'] for r in rows})==6
        loo=[float(np.delete(x,i).mean()) for i in range(len(x))]
        out[s]={'n_origins':len(x),'mean':float(x.mean()),'min':float(x.min()),'max':float(x.max()),
                'negative':int((x<0).sum()),'leave_one_origin_out_mean_range':[min(loo),max(loo)]}
    return {'scope':'Descriptive robustness of already observed DEV origins; not an independent test or confidence interval.','sites':out}

def draw(data,path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#152e3f','text.color':'#152e3f','axes.edgecolor':'#90a3a8','xtick.color':'#526777','ytick.color':'#526777'})
    fig,axs=plt.subplots(2,1,figsize=(7.1,7.8),gridspec_kw={'height_ratios':[1,1]},layout='constrained')
    cols={'a':'#147e82','b':'#b96126'}
    ax=axs[0]; sites=['15','30','45']; xs=np.arange(3)
    ax.axhline(0,color='#87999c',lw=1,ls='--')
    for origin in data['semantic_test_origins']:
        rows=[next(r for r in data['sites'][s]['rows'] if r['origin']==origin) for s in sites]
        vals=[r['right_shift'] for r in rows]
        color=cols[rows[0]['normal_right_meaning']]
        ax.plot(xs,vals,color=color,alpha=.72,marker='o',linewidth=1.25)
    averages=[data['sites'][s]['overall']['right_shift']['mean'] for s in sites]
    ax.plot(xs,averages,'o-',c='#152e3f',lw=2.8,ms=7,label='Mean (six origins)')
    ax.set(xticks=xs,xticklabels=['15','30','45'],xlabel='Post-block site',ylabel='Right-required shift\n(reversed − normal)',title='A  Every right-required failure shifts down at B45')
    ax.legend(handles=[Line2D([0],[0],c=cols['a'],marker='o',label='Meaning A (3 origins)'),Line2D([0],[0],c=cols['b'],marker='o',label='Meaning B (3 origins)'),Line2D([0],[0],c='#152e3f',lw=2.8,marker='o',label='Mean')],frameon=False,fontsize=9,loc='lower left')
    ax.grid(axis='y',alpha=.15)
    ax=axs[1]; ax.axhline(0,color='#87999c',lw=1,ls='--')
    for i,group in enumerate(['a','b']):
        group_rows=[r for r in data['sites']['45']['rows'] if r['normal_right_meaning']==group]
        base=2.8*i
        for r in group_rows:
            ax.plot([base,base+1],[r['normal_right_minus_left'],r['reversed_right_minus_left']],c=cols[group],alpha=.75,lw=1.3,marker='o')
        v=[np.mean([r[k] for r in group_rows]) for k in ['normal_right_minus_left','reversed_right_minus_left']]
        ax.plot([base,base+1],v,c='#152e3f',lw=2.7,marker='D',ms=6)
    ax.set(xticks=[0,1,2.8,3.8],xticklabels=['Normal\nA','Reversed\nA','Normal\nB','Reversed\nB'],ylabel='B45 projection contrast\n(required right − left)',title='B  The reversed contrast depends on meaning assignment')
    ax.grid(axis='y',alpha=.15)
    fig.savefig(path,metadata={'Date':None,'Description':'Six synthetic origins. Projection is observational; no causal or native claim.'})
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('figure',type=Path);p.add_argument('summary',type=Path);a=p.parse_args()
    data=json.loads(a.input.read_text());draw(data,a.figure);a.summary.write_text(json.dumps(summarize(data),indent=2)+'\n')
