function Compare_IFBM_Save(root)
% MATLAB R2010a. Save inside either experiment folder or their parent.
% Run Compare_IFBM_Save once. No retraining. Existing MAT files are read only.
% Primary endpoint: paired difference in mean Kendall tau-b.
% Approximate 95% family coverage: ten Bonferroni-adjusted normal intervals.
% Fixed optimizer: log grid plus multistart shrinking local search.
% A numerical benchmark, with no claim of a global optimum.
if nargin==0, root=fileparts(mfilename('fullpath')); end
methods={'TOPSIS','VIKOR','EDAS','WASPAS','COPRAS'};
folders={'Continuous_IFBM','NearZero_IFBM'};
prefix={'ContinuousResults_','NearZeroResults_'};
home=fileparts(mfilename('fullpath'));
out=fullfile(home,['Comparison_' datestr(now,'yyyymmdd_HHMMSS')]);
if exist(out,'dir'), error('Output already exists'); end
mkdir(out);
fprintf('Output folder: %s\n',out);
logname=fullfile(out,'Status.txt');
report(logname,['Started in ' home]);
if ispc, try, winopen(out); catch, disp(out); end; end
N=10000; [M,V]=fresh(N);
f=fullfile(out,'Summary.csv');
fid=fopen(f,'wt'); assert(fid>0);
fprintf(fid,['Method,Run,Epoch,FixedP,FixedQ,NNtau,FixedTau,DeltaTau,Lower,Upper,' ...
'NNexact,FixedExact,NNwinner,FixedWinner,ShuffledTau,NNonly,FixedOnly,McNemarP,TrainFixedTau,ValidFixedTau,N\n']);
fclose(fid);
fallback=fullfile(getenv('USERPROFILE'),'OneDrive','Desktop','new research');
roots={root,fileparts(root),fileparts(fileparts(root)),fallback};
for level=1:length(roots)
    base=roots{level};
    if exist(fullfile(base,folders{1}),'dir') && exist(fullfile(base,folders{2}),'dir')
        root=base; break;
    end
end
report(logname,['Searching ' root]);
done=0;
for k=1:5
 for r=1:2
  name=methods{k};
  try
    report(logname,['Checking ' folders{r} ' / ' name]);
    candidates=findModels(root,[prefix{r} name '_*'],[name '.mat'],2);
    if isempty(candidates)
        error('Missing %s*. Search root: %s',[prefix{r} name '_'],root);
    end
    if length(candidates)>1
        [choice,ok]=listdlg('ListString',candidates,'SelectionMode','single','ListSize',[750 250],'PromptString',['Choose ' name ' ' folders{r}]);
        if ~ok, error('Selection cancelled'); end
    else
        choice=1;
    end
    src=candidates{choice};
    report(logname,['Reading ' src]);
    fprintf('%s %s\n',name,folders{r});
    d=load(src,'net','target','mu','nu','split','pq','continuous');
    if isfield(d.net,'bounds')~=(r==2), error('Unexpected model type'); end
    m=d.mu; v=d.nu; m(:,:,4)=d.nu(:,:,4); v(:,:,4)=d.mu(:,:,4);
    ix=1:128;
    assert(max(max(abs(target(m(ix,:,:),v(ix,:,:),k)-d.target(ix,:))))<1e-9);
    check=network(m(ix,:,:),v(ix,:,:),d.net,r);
    assert(max(max(abs(check-d.pq(ix,:))))<1e-7);
    assert(max(max(abs(bm(log(m(ix,:,:)),log(1-v(ix,:,:)),check)-d.continuous(ix,:))))<1e-8);
    tr=find(d.split==1); va=find(d.split==2);
    assert(length(tr)==7000 && length(va)==1500);
    low=[-2 -8];
    [pair,search]=fitFixed(log(m),log(1-v),d.target,tr,va,low(r));
    % Fresh targets enter only after both predictors have been frozen.
    pq=network(M,V,d.net,r);
    A=log(M); B=log(1-V); R=target(M,V,k);
    adaptive=bm(A,B,pq); fixed=bm(A,B,pair);
    % One deterministic cyclic reassignment preserves the predicted distribution.
    shuffled=bm(A,B,pq([2:N 1],:));
    [ta,ea,wa]=metrics(R,adaptive); [tf,ef,wf]=metrics(R,fixed);
    ts=metrics(R,shuffled); delta=ta-tf; gain=mean(delta);
    half=2.807034*std(delta)/sqrt(N);
    a=sum(ea & ~ef); b=sum(ef & ~ea); pval=1;
    if a+b>0, pval=min(1,2*betainc(.5,max(a,b),min(a,b)+1)); end
    row=[d.net.epoch pair mean(ta) mean(tf) gain gain-half gain+half ...
        mean(ea) mean(ef) mean(wa) mean(wf) mean(ts) a b pval search(1,3:4) N];
    assert(all(isfinite(row)));
    fid=fopen(f,'at'); fprintf(fid,'%s,%s',name,folders{r});
    fprintf(fid,',%.12g',row); fprintf(fid,'\n'); fclose(fid);
    save(fullfile(out,[name '_' folders{r} '.mat']),'src','pair','search','pq',...
        'R','adaptive','fixed','shuffled','ta','tf','ts','ea','ef','wa','wf','row','-v7');
    fprintf('NN minus fixed tau = %.5f, interval [%.5f, %.5f]\n',gain,gain-half,gain+half);
    done=done+1;
    report(logname,['Saved ' name ' ' folders{r}]);
  catch problem
    report(logname,sprintf('FAILED %s %s: %s',name,folders{r},problem.message));
    for h=1:length(problem.stack)
        report(logname,sprintf('%s line %d',problem.stack(h).name,problem.stack(h).line));
    end
  end
 end
end
report(logname,sprintf('Finished %d of 10 comparisons.',done));
save(fullfile(out,'FreshInputs.mat'),'M','V','-v7');
fprintf('Share %s\n',f);
end

function [M,V]=fresh(n)
% Skip the original 10000 matrices in the same Park-Miller sequence.
seed=314159;
for i=1:320000, seed=mod(16807*seed,2147483647); end
U=zeros(32*n,1);
for i=1:length(U)
    seed=mod(16807*seed,2147483647); U(i)=seed/2147483647;
end
a=.02+.96*permute(reshape(U(1:2:end),[4 4 n]),[3 2 1]);
b=.02+.96*permute(reshape(U(2:2:end),[4 4 n]),[3 2 1]);
M=min(a,b); V=1-max(a,b); tmp=M(:,:,4);
M(:,:,4)=V(:,:,4); V(:,:,4)=tmp;
end

function pq=network(M,V,net,r)
D=M-V; n=size(M,1);
G=cat(3,mean(D,3),std(D,1,3),min(D,[],3),max(D,[],3),...
    mean(1-M-V,3),D(:,:,4),mean(M,3),mean(V,3));
[tmp,order]=sort(mean(D,3),2); F=zeros(n,32);
for j=1:4
 for k=1:8
    F(:,8*(j-1)+k)=G(sub2ind(size(G),(1:n)',order(:,j),k*ones(n,1)));
 end
end
X=bsxfun(@rdivide,bsxfun(@minus,F,net.center),net.scale);
o=ones(n,1); z=[tanh([X o]*net.A) o]*net.C;
if r==1, pq=exp(log(100)*tanh(z));
else, pq=exp(log(10)*(-3+5*tanh(z/3))); end
end

function [pair,history]=fitFixed(A,B,R,tr,va,lo)
% Training drives all local refinements. Validation selects among finalists.
a=A(tr,:,:); b=B(tr,:,:); y=R(tr,:);
g=unique([lo:1:2 -2:.5:1 log10(4)]);
[x,z]=ndgrid(g,g); cand=[x(:) z(:)]; cand=cand(cand(:,1)<=cand(:,2),:);
history=zeros(0,3); steps=[.25 .1 .04 .016 .0064 .00256 .001024];
for level=1:8
 for j=1:size(cand,1)
    w=cand(j,:);
    if ~isempty(history) && any(all(bsxfun(@eq,history(:,1:2),w),2)), continue; end
    score=mean(metrics(y,bm(a,b,10.^w)));
    history(end+1,:)=[w score];
 end
 history=sortrows(history,-3);
 if level==8, break; end
 [x,z]=ndgrid(-1:1,-1:1); offsets=steps(level)*[x(:) z(:)];
 cand=[];
 for h=1:4
    cand=[cand;bsxfun(@plus,offsets,history(h,1:2))];
 end
 cand=unique(sort(max(lo,min(2,cand)),2),'rows');
end
history=history(1:10,:); history(:,1:2)=10.^history(:,1:2);
for j=1:10
 history(j,4)=mean(metrics(R(va,:),bm(A(va,:,:),B(va,:,:),history(j,1:2))));
end
history=sortrows(history,[-4 -3]); pair=history(1,1:2);
end

function s=bm(a,b,pq)
s=part(a,pq)+part(b,pq)-1;
end

function Y=part(L,pq)
i=[1 1 1 2 2 2 3 3 3 4 4 4]; j=[2 3 4 1 3 4 1 2 4 1 2 3];
z=bsxfun(@times,L(:,:,i),pq(:,1))+bsxfun(@times,L(:,:,j),pq(:,2));
% log of -log(1-exp(z)), with a small-exponential asymptote.
w=z; ix=z>-30; w(ix)=log(-log(-expm1(z(ix))));
% Use log1p outside the cancellation region.
ix=z<=-.5 & z>-30; w(ix)=log(-log1p(-exp(z(ix))));
m=max(w,[],3); lh=m+log(mean(exp(bsxfun(@minus,w,m)),3));
g=lh; ix=lh>-30; g(ix)=log(-expm1(-exp(lh(ix))));
ix=lh>0; g(ix)=log1p(-exp(-exp(lh(ix))));
Y=exp(bsxfun(@rdivide,g,sum(pq,2)));
end

function [t,e,w]=metrics(x,y)
i=[1 1 1 2 2 3]; j=[2 3 4 3 4 4];
a=sign(x(:,i)-x(:,j)); b=sign(y(:,i)-y(:,j));
t=sum(a.*b,2)./max(1,sqrt(sum(a.^2,2).*sum(b.^2,2)));
if nargout>1
 e=all(a==b,2);
 w=all(bsxfun(@eq,x,max(x,[],2))==bsxfun(@eq,y,max(y,[],2)),2);
end
end

function s=target(M,V,k)
if k<=2
 a=max(M,[],2); b=min(V,[],2); c=min(M,[],2); f=max(V,[],2);
 d=distIF(M,V,a,b);
 if k==1
    x=sqrt(mean(d.^2,3)); y=sqrt(mean(distIF(M,V,c,f).^2,3));
    s=y./max(x+y,eps);
 else
    g=bsxfun(@rdivide,d,max(distIF(a,b,c,f),1e-15));
    s=1-.5*(normrows(mean(g,3))+normrows(max(g,[],3)));
 end
elseif k==3
 D=M-V; z=distIF(M,V,mean(M,2),mean(V,2)).*sign(bsxfun(@minus,D,mean(D,2)));
 x=mean(max(z,0),3); y=mean(max(-z,0),3);
 s=.5*(1+bsxfun(@rdivide,x,max(max(x,[],2),eps))-bsxfun(@rdivide,y,max(max(y,[],2),eps)));
elseif k==4
 s=.5*(wa(M,V)-wa(V,M));
else
 x=.75*(1+wa(M(:,:,1:3),V(:,:,1:3)))/2;
 y=.25*(1+V(:,:,4)-M(:,:,4))/2;
 s=x+bsxfun(@rdivide,sum(y,2)./sum(1./y,2),y);
end
end

function y=wa(a,b)
y=1-exp(mean(log(1-a),3))-exp(mean(log(b),3));
end

function s=normrows(x)
s=bsxfun(@rdivide,bsxfun(@minus,x,min(x,[],2)),max(max(x,[],2)-min(x,[],2),1e-15));
end

function d=distIF(M,V,a,b)
d=sqrt((bsxfun(@minus,M,a).^2+bsxfun(@minus,V,b).^2+bsxfun(@minus,1-M-V,1-a-b).^2)/2);
end

function report(logname,msg)
fprintf('%s\n',msg);
fid=fopen(logname,'at'); assert(fid>0);
fprintf(fid,'%s  %s\n',datestr(now),msg); fclose(fid);
end

function found=findModels(base,pattern,file,depth)
found={}; files=dir(fullfile(base,pattern));
for j=1:length(files)
    p=fullfile(base,files(j).name,file);
    if files(j).isdir && exist(p,'file')==2, found{end+1}=p; end
end
if depth==0, return; end
sub=dir(base);
for j=1:length(sub)
    n=sub(j).name;
    if sub(j).isdir && n(1)~='.' && isempty(strfind(lower(n),'results_')) && ~strncmpi(n,'Comparison_',11)
        found=[found findModels(fullfile(base,n),pattern,file,depth-1)];
    end
end
end
