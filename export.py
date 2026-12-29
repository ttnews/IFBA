from pathlib import Path
import numpy as np, openpyxl as xl, csv
from openpyxl.styles import PatternFill,Font
from openpyxl.utils import get_column_letter
from openpyxl.cell import WriteOnlyCell
from openpyxl.worksheet.filters import AutoFilter
out=Path("Reference")
C=np.load('common.npz');mu=C['mu'];nu=C['nu'];P=C['P'];Q=C['Q'];B=C['B']
ids=np.arange(10000);sp=1+(ids>=7000).astype(int)+(ids>=8500)
def rank(x):return 1+(x[:,None,:]>x[:,:,None]).sum(-1)+.5*((x[:,None,:]==x[:,:,None]).sum(-1)-1)
def add(name,header,rows,width=15):
    s=wb.create_sheet(name);s.freeze_panes="C2"
    for i,k in enumerate(header):s.column_dimensions[get_column_letter(i+1)].width=max(width,len(k)+3)
    def cell(k):
        v=WriteOnlyCell(s,value=k);v.fill=PatternFill("solid",fgColor="17435A");v.font=Font(color="FFFFFF",bold=True);return v
    s.append([cell(k) for k in header])
    for row in rows:s.append(row.tolist() if isinstance(row,np.ndarray) else row)
    s.auto_filter.ref="A1:"+get_column_letter(len(header))+str(len(rows)+1)
def tags(k):return [k+str(j+1) for j in range(4)]
allstats=[]
for name in ['TOPSIS','VIKOR','EDAS','WASPAS','COPRAS']:
    f=np.load(name+'.npz');T=f['T'];R=f['R'];a=f['sel'];b=f['oracle'];k=int(f['static']);h=f['hist']
    y=rank(R);bm=B[ids,a];z=rank(bm)
    stats=[]
    for si,s in enumerate(['Train','Validation','Test'],1):
        ix=sp==si
        for mi,(m,w) in enumerate(zip(['Default','Fixed','Neural','Grid best'],[0,k,a,b]),1):
            r=rank(B[ids,w]);t=T[ids,w]
            exact=(y==r).all(1);top=((y==y.min(1,keepdims=True))==(r==r.min(1,keepdims=True))).all(1)
            rho=((y-2.5)*(r-2.5)).sum(1)/np.sqrt(((y-2.5)**2).sum(1)*((r-2.5)**2).sum(1))
            if mi==3:rn=rho;et=exact;wt=top
            stats.append([s,m,int(ix.sum()),t[ix].mean().item(),exact[ix].mean().item(),top[ix].mean().item(),rho[ix].mean().item()])
            if si==3:allstats.append([name]+stats[-1][1:])
    np.savetxt(name+'.csv',np.array([x[3:] for x in stats]),delimiter=',')
    print(name,stats[-2],flush=True)
    wb=xl.Workbook(write_only=True)
    add('Summary',['Split','Model','Count','MeanTauB','ExactRate','TopRate','MeanRho'],stats)
    add('Notes',['Field','Description'],[['Run','Python reference for IF-'+name+'. See accompanying guide.'],['Split','1 train / 2 validation / 3 test. Rank 1 is best.'],['Default','p = q = 1'],['Fixed','Training optimum p=%s and q=%s'%(P[k],Q[k])],['Neural','Validation selected epoch '+str(int(f['ep']))],['Grid best','Uses target ranking per matrix. Diagnostic only.'],['Rates','0 to 1. Top rate requires identical winner sets.'],['Pi','1 - Mu - Nu. Criterion 4 is a cost.'],['Seed','314159. See guide for simulation details.']],66)
    add('Predictions',['ID','Split','NN_p','NN_q','Grid_p','Grid_q']+tags('Target')+tags('Rank')+tags('BM')+tags('PredRank')+['Tau11','TauFixed','TauNN','TauGrid','ExactNN','TopNN','RhoNN','GridGap'],np.c_[ids+1,sp,P[a],Q[a],P[b],Q[b],R,y,bm,z,T[:,0],T[:,k],T[ids,a],T[ids,b],et,wt,rn,T[ids,b]-T[ids,a]])
    add('Inputs',['ID','Split','Alternative']+tags('Mu')+tags('Nu')+tags('Pi'),np.c_[np.repeat(ids+1,4),np.repeat(sp,4),np.tile(np.arange(1,5),10000),mu.reshape(-1,4),nu.reshape(-1,4),(1-mu-nu).reshape(-1,4)])
    add('Training',['Epoch','TrainMSE','ValidMSE','ValidTauB'],h)
    add('Pairs',['PairID','p','q','TrainingTau','NNtestCount','GridTestCount'],np.c_[np.arange(1,56),P,Q,T[:7000].mean(0),np.bincount(a[8500:],minlength=55),np.bincount(b[8500:],minlength=55)])
    add('GridTau',['ID','Split']+['p%d_q%d'%z0 for z0 in zip(P,Q)],np.c_[ids+1,sp,T])
    wb.save(out/(name+'.xlsx'))
with open(out/'Test_metrics.csv','w',newline='') as fp:
    w=csv.writer(fp);w.writerow(['Target','Model','N','MeanTauB','ExactRate','WinnerRate','MeanRho']);w.writerows(allstats)

