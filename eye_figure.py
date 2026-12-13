"""Rebuild the timeline for the sole CNN-only match from saved measurements."""
from itertools import groupby
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from eye_study import recordings, intervals, replay, OUT


def plot():
    uid='P1043089_720'
    row=next(r for r in recordings() if r['uid']==uid)
    data=json.loads((OUT/'measurements'/(uid+'.json')).read_bytes())
    states,alerts=replay(data['rows'])
    lo,hi=200,320
    colors={None:'#d5d8de',False:'#ffffff',True:'#354861'}
    fig,ax=plt.subplots(figsize=(8.35,3.05))
    fig.subplots_adjust(left=.195,right=.96,bottom=.31,top=.96)
    for i,j in intervals(row['truth']):
        if i>=hi or j<lo:continue
        ax.axvspan(i/25,j/25,color='#dde7f2',zorder=0)
        ax.text((i+j)/50,2.68,'FL3D    10,64–12,08 с',ha='center',fontsize=11)
        for point in (i,j):
            ax.axvline(point/25,ls='--',lw=1,color='#63798e')
    for y,k in enumerate(('hybrid','cnn','ear')):
        a=lo
        for value,run in groupby(states[k][lo:hi]):
            n=len(list(run))
            ax.barh(y,n/25,left=a/25,height=.42,color=colors[value],edgecolor='none',zorder=2)
            a+=n
        ax.barh(y,(hi-lo)/25,left=lo/25,height=.42,color='none',edgecolor='#7b8593',lw=.8,zorder=3)
        for frame in alerts[k]:
            if lo<=frame<hi:
                ax.plot(frame/25,y,marker='D',ms=7,color='#b64312',mec='white',mew=.8,zorder=4)
                ax.text(frame/25,y+.3,('%0.2f'% (frame/25)).replace('.',','),fontsize=10.5,ha='center',color='#953109')
    ax.set_xlim(lo/25,hi/25)
    ax.set_ylim(-.47,3.0)
    ax.set_yticks([0,1,2],['Совместно','Нейросеть','Уточнённый EAR'])
    ax.set_xticks([8,9,10,11,12,12.8],['8','9','10','11','12','12,8'])
    ax.set_xlabel('Время от начала записи, с',labelpad=4,fontsize=11)
    ax.tick_params(labelsize=11,length=0,pad=6)
    ax.grid(axis='x',color='#b3bbc6',alpha=.45)
    ax.spines[['left','right','top']].set_visible(False)
    ax.spines['bottom'].set_color('#9098a4')
    keys=[Patch(facecolor=colors[v],edgecolor='#707781',label=l) for v,l in
          [(False,'Открыты'),(True,'Закрыты'),(None,'Нет оценки')]]
    keys.append(Line2D([],[],marker='D',color='#b64312',linestyle='',label='Предупреждение'))
    fig.legend(handles=keys,ncol=4,loc='lower center',frameon=False,fontsize=10.5,columnspacing=1.6,handlelength=1.5)
    fig.savefig(OUT/'episode.png',dpi=260,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot()
