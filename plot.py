import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import PercentFormatter
out=Path('Reference')
navy='#13334b';teal='#008578';gold='#ba641c';grey='#617887'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True})
names=['TOPSIS','VIKOR','EDAS','WASPAS','COPRAS']
D=np.array([np.loadtxt(n+'.csv',delimiter=',')[-4:] for n in names])
fig,ax=plt.subplots(figsize=(11,5.8))
fig.subplots_adjust(left=.12,right=.86,bottom=.18,top=.73)
fig.text(.035,.91,'How often did the entire ranking match?',fontsize=21,weight='bold')
fig.text(.036,.837,'Python reference run   /   1,500 held-out matrices   /   Four alternatives ranked per matrix',fontsize=12,color=grey)
ax.set_xlim(0,1);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='x',color='#dce5eb')
for i,n in enumerate(names):
    y=4-i;v=D[i,:,1]
    ax.plot([v[1],v[3]],[y,y],lw=2,c='#b5cad2')
    for j,lab,marker,col in [(1,'Best fixed pair','o',navy),(3,'Best grid pair with target known','D',gold),(2,'Neural network','s',teal)]:
        ax.scatter(v[j],y+(j==2)*.16,s=56,color=col,marker=marker,label=lab if not i else None,zorder=5)
    ax.text(1.035,y+.05,f'{v[2]:.1%}',ha='left',va='center',color=teal,weight='bold',size=13)
ax.text(1.035,4.55,'Neural',color=teal,weight='bold')
ax.set_yticks(range(5),names[::-1]);ax.set_ylim(-.38,4.46);ax.tick_params(length=0,pad=8)
ax.legend(ncol=3,loc='lower left',bbox_to_anchor=(-.02,1.01),frameon=False,fontsize=10)
fig.text(.035,.041,'The grid benchmark chooses a pair after seeing the answer. It measures what is achievable on this grid.',color=grey,fontsize=10)
fig.savefig(out/'Comparison.png',dpi=150);fig.savefig('Comparison.png',dpi=95);plt.close(fig)
for i,n in enumerate(names):
    f=np.load(n+'.npz');h=f['hist'];ep=int(f['ep']);t=f['T'];idx=f['sel']
    fig,axs=plt.subplots(2,2,figsize=(11,7))
    fig.subplots_adjust(hspace=.54,wspace=.25,left=.09,right=.95,bottom=.10,top=.82)
    fig.text(.048,.923,'IF-'+n+'    /    Bonferroni parameter selection',fontsize=20,weight='bold')
    fig.text(.049,.87,'Python reference   ?   7,000 train   /   1,500 validation   /   1,500 test     ?     Grid best uses the known target',color=grey)
    for j,ax in enumerate(axs[0]):
        v=D[i,:,j];ax.bar(['Default','Fixed','Network','Grid best'],v,color=[grey,navy,teal,gold],width=.63)
        ax.set_ylim(0,1.13);ax.grid(axis='y',color='#e0e8ec');ax.set_title(['Test Kendall ?-b','Exact test ranking'][j],loc='left',weight='bold')
        if j:ax.yaxis.set_major_formatter(PercentFormatter(1))
        for k,y in enumerate(v):ax.text(k,y+.035,(f'{y:.1%}' if j else f'{y:.3f}'),ha='center')
    ax=axs[1,0];ax.plot(h[:,0],h[:,1],label='Train',c=navy);ax.plot(h[:,0],h[:,2],label='Validation',c=teal);ax.legend(frameon=False);ax.set_title('Mean squared error',loc='left',weight='bold')
    ax=axs[1,1];ax.plot(h[:,0],h[:,3],color=teal);ax.scatter(ep,h[ep-1,3],c=gold,zorder=4);ax.set_title('Validation ?-b   /   selected epoch '+str(ep),loc='left',weight='bold')
    for ax in axs[1]:ax.grid(color='#e0e8ec');ax.set_xlabel('Epoch')
    fig.savefig(out/(n+'.png'),dpi=130);plt.close(fig)
