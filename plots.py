"""Reproduce the two plots in chapter four from the experiment and benchmark logs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import csv
p=Path('runs-v2')
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans'})
def read(file):
 return list(csv.DictReader((p/file).open(encoding='utf-8-sig')))
fig,axes=plt.subplots(2,1,figsize=(8.6,4.6))
colors=['#f1f1f1','#25485d','#acafb7']
for ax,uid,title in zip(axes,['602','788'],['602. Калибровка по двум направлениям','788. Калибровка по взгляду вперёд']):
 x,y=[read(f'trace-{uid}-{m}.csv') for m in (0,1)]
 times=[float(r['seconds']) for r in x]
 end=times[-1]+np.median(np.diff(times))
 k=lambda r: {'down':1,'forward':0}.get(r['b'],2)
 z=np.array([[int(r['visual']) for r in x],[k(r) for r in x],[k(r) for r in y]])
 ax.pcolormesh([*times,end],np.arange(4),z,cmap=matplotlib.colors.ListedColormap(colors),vmin=0,vmax=2)
 ax.set_yticks([.5,1.5,2.5],['Визуальная оценка','Исходный Б','Обновлённый Б'])
 ax.set_ylim(3,0);ax.set_xlim(0,end)
 ax.set_title(title,loc='left',fontsize=12,pad=8)
 ax.hlines([1,2],0,end,color='white',linewidth=3)
 ax.spines[:].set_visible(False)
 ax.tick_params(length=0,pad=5)
 ax.set_xlabel('Время от начала фрагмента, с')
fig.legend(handles=[Patch(facecolor=c,edgecolor='#aaa',label=l) for c,l in zip(colors,['Вперёд','Вниз','Нет решения в двух зонах'])],ncol=3,loc='lower center',frameon=False)
fig.subplots_adjust(hspace=1.1,bottom=.22,top=.9,left=.22,right=.98)
fig.savefig(p/'gaze.png',dpi=230,bbox_inches='tight')
plt.close(fig)
rr=read('speed.csv')
fig,ax=plt.subplots(figsize=(8,3.25))
for name,c in [('CPU','#9d5322'),('DirectML','#244f68')]:
 y=[float(r['ms']) for r in rr if r['provider']==name]
 if len(y)!=200:
  raise SystemExit('Для графика нужно по 200 измерений на CPU и DirectML. Повторите benchmark.py с активным DirectML.')
 ax.plot(range(1,201),y,label=name,color=c,lw=1.35)
ax.axvline(100.5,color='#808080',ls='--',lw=1)
ax.set_xlim(1,200);ax.set_ylim(bottom=0)
ax.grid(axis='y',color='#d9d9d9')
ax.spines[['top','right']].set_visible(False)
ax.set_ylabel('Время измерения, мс')
ax.set_xlabel('Порядковый номер кадра в тесте')
ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.23))
fig.tight_layout()
fig.savefig(p/'speed.png',dpi=220,bbox_inches='tight')
plt.close(fig)
