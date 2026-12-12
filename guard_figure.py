"""Plot three SDDD examples using the new production rules at original PTS."""
from itertools import groupby

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

from analysis_core import Engine, fit_reference
from guard_study import OUT, cases

COLORS = {'down':'#294E78','side':'#C77B2D','forward':'#91B5CC',None:'#E2E4E7'}


def draw():
    fig,axes = plt.subplots(3,1,figsize=(8,4.35))
    fig.subplots_adjust(left=.18,top=.98,right=.979,hspace=.71,bottom=.245)
    for group,uid,hz,cal,frames,base,seconds,marks,_ in cases():
        if group!='SDDD-review' or hz!='native' or uid=='E06':
            continue
        i = ('E01','E08','E12').index(uid)
        ax = axes[i]
        a,b = marks[1 if uid=='E08' else 0]
        begin,stop = a+base-.45, a+base+4.05
        ax.set_xlim(begin,stop)
        ax.set_ylim(-.3,1.35)
        ax.set_yticks([.95,.15], [uid+' · разметка','DriverLab'])
        ax.xaxis.set_major_locator(MultipleLocator(.5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
        ax.tick_params(axis='x',labelsize=10,length=2,pad=3)
        ax.tick_params(axis='y',labelsize=11,length=0,pad=7)
        for sp in ('left','right','top'):
            ax.spines[sp].set_visible(False)
        ax.spines['bottom'].set_color('#AFB9C1')
        ax.broken_barh([(x+base,y-x) for x,y in marks],(.70,.5),facecolors='#22262A')
        engine=Engine({'forward':fit_reference(cal)})
        labels=[engine.measure(r)['b'] for r in frames]
        pts=[r['t'] for r in frames]+[base+seconds]
        for k,it in groupby(range(len(labels)),lambda j:labels[j]):
            ids=list(it)
            x,y=pts[ids[0]],pts[ids[-1]+1]
            ax.broken_barh([(x,y-x)],(-.10,.5),facecolors=COLORS.get(k,COLORS['side']),antialiased=False)
    axes[-1].set_xlabel('Время от начала записи, с',fontsize=11,labelpad=5)
    keys=[('down','Вниз'),('forward','Вперёд'),('side','В сторону'),(None,'Нет оценки')]
    fig.legend(handles=[Patch(facecolor=COLORS[k],label=v) for k,v in keys],
               loc='lower center',ncol=4,frameon=False,fontsize=11,handlelength=1.3)
    fig.savefig(OUT/'episodes.png',dpi=270,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)


if __name__=='__main__':
    draw()
