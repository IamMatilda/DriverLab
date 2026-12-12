"""Plot measured alarms, intervals and MAR, without distributing subjects' images."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from study_replay import data, OUT

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.right':False,
                     'axes.spines.top':False, 'axes.spines.left':False, 'axes.edgecolor':'#6d7379'})
ink='#23394e'
amber='#a14520'
blue='#426f97'


def timelines():
    fig,axes=plt.subplots(2,1,figsize=(7.1,3.8))
    for ax,uid,title in zip(axes,('1228','3975a'),('Запись 1228','Запись 3975а')):
        rows={r['method']:r for r in data('windows.csv') if r['hz']=='10' and r['uid']==uid}
        for level,segs,color in [(2,json.loads(rows['A']['reference']),ink),
                                 (1,json.loads(rows['A']['predicted']),blue),
                                 (0,json.loads(rows['B']['predicted']),amber)]:
            for a,b,*mark in segs:
                ax.barh(level,b-a,left=a,height=.47,color=color)
                if mark:
                    ax.scatter(mark,[level],marker='D',c='white',s=26,edgecolors='black',linewidths=.8,zorder=3)
                for boundary in (a,b):
                    if level==2:
                        ax.axvline(boundary,ls=':',lw=.8,color='#596b7c',zorder=0)
        ax.set_yticks([0,1,2],['Вариант Б','Вариант А','Разметка'])
        ax.tick_params(axis='y',length=0)
        ax.set_xlim(0,float(rows['A']['seconds']))
        ax.set_ylim(-.6,2.52)
        ax.set_title(title,loc='left',fontsize=11,color=ink)
    axes[1].set_xlabel('Время от начала фрагмента, с')
    fig.tight_layout(pad=.45,h_pad=1)
    fig.savefig(OUT/'intervals.png',dpi=300)
    plt.close(fig)


def mouth():
    fig,axes=plt.subplots(2,1,figsize=(7.1,3.9))
    for ax,label,title in zip(axes,['Normal','Yawning'],['Обычное состояние','Зевок']):
        r=next(r for r in data('yaw.csv') if r['hz']=='10' and r['person']=='12M' and r['label']==label)
        samples=json.loads((OUT/'mouth'/(r['file'][:-4]+'.json')).read_text())['rows']
        x=[s[1] for s in samples]
        y=[s[2] for s in samples]
        ax.plot(x,y,color=ink,lw=1.35)
        ax.axhline(.65,ls='--',color=blue,lw=1.05)
        ax.axvline(float(r['first_time']),ls=':',color=amber,lw=1.4)
        ax.scatter(float(r['first_time']),np.interp(float(r['first_time']),x,y),marker='D',c=amber,s=24,zorder=4)
        ax.set_yticks([.2,.4,.65,1.0],['0,2','0,4','0,65','1,0'])
        ax.set_ylabel('MAR')
        ax.set_xlim(0,21)
        ax.set_xticks(range(0,22,3))
        ax.set_ylim(.11,1.1)
        ax.set_title(title,loc='left',fontsize=11,color=ink)
    axes[1].set_xlabel('Время от начала записи, с')
    fig.tight_layout(pad=.45,h_pad=1)
    fig.savefig(OUT/'mouth.png',dpi=300)
    plt.close(fig)


if __name__=='__main__':
    timelines()
    mouth()
