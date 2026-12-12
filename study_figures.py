"""Generate the time diagrams and the printed comparison of phone models."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

OUT=Path('runs-v3')


def trace(pairs,filename):
    fig,axes=plt.subplots(2,1,figsize=(8.6,4.7))
    colors=['#efefef','#234d67','#a6aeb5']
    for ax,(uid,start,title,step) in zip(axes,pairs):
        old,new=[list(csv.DictReader((OUT/f'{uid}-{start}-224-{m}.csv').open())) for m in ['v2','v3']]
        times=[float(r['t']) for r in new]
        end=times[-1]+np.median(np.diff(times))
        series=lambda rr:[{'down':1,'forward':0}.get(r['B'],2) for r in rr]
        matrix=np.array([[int(r['visual']) for r in new],series(old),series(new)])
        ax.pcolormesh([*times,end],np.arange(4),matrix,cmap=matplotlib.colors.ListedColormap(colors),vmin=0,vmax=2)
        ax.set_yticks([.5,1.5,2.5],['Визуальная оценка','До изменений','После изменений'])
        ax.set_ylim(3,0)
        ax.set_xticks(np.arange(0,end,step))
        ax.set_xlim(0,end)
        ax.set_title(title,loc='left',fontsize=12,pad=8)
        ax.hlines([1,2],0,end,color='white',linewidth=3)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
        ax.set_xlabel('Время от начала фрагмента, с')
    fig.legend(handles=[Patch(facecolor=c,edgecolor='#aaa',label=l) for c,l in zip(colors,['Вперёд','Вниз','Нет решения в двух зонах'])],ncol=3,loc='lower center',frameon=False)
    fig.subplots_adjust(hspace=1.1,bottom=.22,top=.9,left=.22,right=.98)
    fig.savefig(OUT/filename,dpi=220,bbox_inches='tight')
    plt.close(fig)


def run():
    trace([('788',670,'788. Взгляд вниз с коротким возвратом вперёд',4),
           ('3379',360,'3379. Два отвода короче двух секунд',1)],'tune.png')
    trace([('3180',1330,'3180. Обнаруженный отвод',1),
           ('617',1420,'617. Пропущенный отвод',1)],'check.png')


if __name__=='__main__':run()
