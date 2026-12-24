"""Plot exploratory affine-logit boundary diagnostics, not neural dose response."""
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt

def plot(report,out):
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none'})
    fig,axs=plt.subplots(1,2,figsize=(10.6,4.6),gridspec_kw={'width_ratios':[1,1.55]})
    fig.suptitle('The full-menu boundary exposes directional resistance',x=.08,ha='left',fontweight='bold',fontsize=16,color='#183248')
    for x,site in enumerate((47,55,63)):
        for i,d in enumerate(('left','right')):
            g=report['groups'][f'{site}:{d}']; y=x+(i-.5)*.28
            axs[0].barh(y,g['affine_feasible'],height=.25,color=('#137e82','#b96126')[i],label=d.capitalize()+' donor' if x==0 else None)
            axs[0].text(g['affine_feasible']+.15,y,f"{g['affine_feasible']}/8",va='center',fontsize=9)
            rows=[r for r in report['rows'] if r['site']==site and r['donor_direction']==d and r['affine_entry'] is not None]
            for k,r in enumerate(rows):axs[1].scatter(r['affine_entry'],y+(k%4-1.5)*.035,c=('#137e82','#b96126')[i],s=23,alpha=.82,edgecolors='none')
    for ax in axs:
        ax.set_yticks(range(3),['Block 47','Block 55','Block 63']);ax.invert_yaxis();ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    axs[0].set_xlim(0,9.6);axs[0].set_xticks([0,2,4,6,8]);axs[0].set_title('Feasible strict donor win',fontsize=12,loc='left',fontweight='bold');axs[0].set_xlabel('Origins with nonempty affine interval');axs[0].legend(loc='lower left',bbox_to_anchor=(0,-.47),ncol=2,frameon=False,fontsize=9)
    axs[1].set_xscale('log');axs[1].axvline(1,c='#183248',ls='--',lw=1.3);axs[1].set_xlim(.4,35);axs[1].set_xticks([.5,1,2,5,10,20,30],[.5,1,2,5,10,20,30]);axs[1].set_title('Entry threshold when feasible',fontsize=12,loc='left',fontweight='bold');axs[1].set_xlabel('Affine multiplier t  (1 = observed patch)')
    fig.text(.08,.025,'Computed from actual 255-way logits. t > 1 is an untested extrapolation, not a neural intervention.',fontsize=9,color='#526777')
    fig.subplots_adjust(left=.12,right=.97,top=.80,bottom=.28,wspace=.38);fig.savefig(out);plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('report',type=Path);p.add_argument('out',type=Path);a=p.parse_args();plot(json.loads(a.report.read_text()),a.out)
