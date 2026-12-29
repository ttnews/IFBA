function case_study(stage)
base=fileparts(mfilename('fullpath')); root=fileparts(base);
out=fullfile(base,'results'); if ~exist(out,'dir'), mkdir(out); end
D=decision_matrix; N=D.methods; A=D.models;
M=reshape(D.mu,[1 4 4]); V=reshape(D.nu,[1 4 4]);
% Candidate pairs fitted on the earlier synthetic training and validation data.
% No application ranking enters the selection. All five targets count equally.
pairs=zeros(5,2); adaptive=pairs; validation=zeros(5);
folder=fullfile(root,'Continuous_IFBM');
for k=1:5
 f=fullfile(folder,'Comparison_20261221_211211',[N{k} '_Continuous_IFBM.mat']);
 c=load(f,'pair'); pairs(k,:)=c.pair(:)';
 z=dir(fullfile(folder,['ContinuousResults_' N{k} '_*']));
 assert(length(z)==1);
 t=load(fullfile(folder,z.name,[N{k} '.mat']),'net','mu','nu','split','target');
 adaptive(k,:)=network(M,V,t.net,1);
 if k==1
  vi=find(t.split==2); assert(length(vi)==1500);
  X=t.mu(vi,:,:); Y=t.nu(vi,:,:);
  X(:,:,4)=t.nu(vi,:,4); Y(:,:,4)=t.mu(vi,:,4);
 else
  assert(isequal(vi,find(t.split==2)));
  assert(isequal(X(:,:,1:3),t.mu(vi,:,1:3)) && isequal(Y(:,:,1:3),t.nu(vi,:,1:3)));
  assert(isequal(X(:,:,4),t.nu(vi,:,4)) && isequal(Y(:,:,4),t.mu(vi,:,4)));
 end
 R{k}=t.target(vi,:);
 assert(max(max(abs(target(X,Y,k)-R{k})))<1e-9);
end
for i=1:5
 pred=bm(log(X),log(1-Y),pairs(i,:));
 for k=1:5,validation(i,k)=mean(metrics(R{k},pred));end
end
objective=mean(validation,2); [best,ix]=max(objective);
% First in N breaks exact selection ties. Finite shortlist, no global claim.
params=[pairs(ix,:);1 1;pairs;adaptive];
variants={'Selected','Default'};
for k=1:5,variants{end+1}=['Fixed_' N{k}];end
for k=1:5,variants{end+1}=['Adaptive_' N{k}];end
for j=1:size(params,1)
 [s,m,v]=bm(log(M),log(1-V),params(j,:));
 assert(all(isfinite(s)) && all(m>=0 & v>=0 & m+v<=1+1e-12));
 agg(:,:,j)=[m' v' 1-m'-v' s' ranks(s)'];
end
primary=agg(:,:,1);
if stage==1
 f=openout(out,'matrix.csv');
 fprintf(f,'Model,Criterion,Type,Low,High,RawMu,RawNu,OrientedMu,OrientedNu,Hesitation,OrientedScore,Weight\n');
 for i=1:4,for j=1:4
 kind='Benefit';if j==4,kind='Cost';end
 fprintf(f,'%s,%s,%s',A{i},D.criteria{j},kind);
 nums(f,[D.low(i,j) D.high(i,j) D.rawMu(i,j) D.rawNu(i,j) D.mu(i,j) D.nu(i,j) D.pi(i,j) D.mu(i,j)-D.nu(i,j) D.weights(j)]);
 end;end
 fclose(f);
 f=openout(out,'parameter_selection.csv');
 fprintf(f,'Candidate,p,q,TOPSIS,VIKOR,EDAS,WASPAS,COPRAS,MeanValidationTau,Selected\n');
 for i=1:5,fprintf(f,'%s',N{i});nums(f,[pairs(i,:) validation(i,:) objective(i) i==ix]);end
 fclose(f);
 files={'ifbm_ranking.csv','sensitivity.csv'};
 counts=[1 size(params,1)];
 for h=1:2
  f=openout(out,files{h});
  fprintf(f,'Variant,Model,p,q,Mu,Nu,Hesitation,Score,Rank\n');
  for j=1:counts(h)
   [tmp,order]=sort(agg(:,5,j));
   for i=order'
    fprintf(f,'%s,%s',variants{j},A{i});
    nums(f,[params(j,:) agg(i,:,j)]);
   end
  end
  fclose(f);
 end
 save(fullfile(out,'ifbm.mat'),'D','params','variants','agg','primary','validation','objective','ix','N','-v7');
 drawmatrix(D,out); drawrank(D,primary,params(1,:),out);
else
 names=[{'IFBM'} N]; scores=primary(:,4);
 for k=1:5,scores(:,k+1)=target(M,V,k)';end
 assert(all(isfinite(scores(:))));
 f=openout(out,'comparison.csv');fprintf(f,'Method,Model,Score,Rank\n');
 for k=1:6
 rankTable(:,k)=ranks(scores(:,k)')';
 [tmp,order]=sort(rankTable(:,k));
 for i=order',fprintf(f,'%s,%s',names{k},A{i});nums(f,[scores(i,k) rankTable(i,k)]);end
 end
 fclose(f);
 f=openout(out,'agreement.csv');fprintf(f,'Method1,Method2,KendallTauB,SpearmanRho,SameFullRanking,SameWinners,MeanAbsoluteRankChange\n');
 for i=1:6,for j=1:6
 [tau(i,j),exact(i,j),winner(i,j)]=metrics(scores(:,i)',scores(:,j)');
 x=rankTable(:,i);y=rankTable(:,j);u=x-mean(x);v=y-mean(y);
 rho(i,j)=u'*v/max(eps,norm(u)*norm(v));
 shift(i,j)=mean(abs(x-y));
 fprintf(f,'%s,%s',names{i},names{j});nums(f,[tau(i,j) rho(i,j) exact(i,j) winner(i,j) shift(i,j)]);
 end;end
 fclose(f);
 save(fullfile(out,'comparison.mat'),'D','params','ix','names','scores','rankTable','tau','rho','exact','winner','shift','primary','-v7');
 f=openout(out,'case_summary.txt');
 fprintf(f,'Illustrative campus study with assumed inputs. No phone measurements.\nLatency anchors %.2f and %.2f ms. Equal criterion weights.\n',D.anchors);
 fprintf(f,'Selected %s continuous candidate, p = %.12g and q = %.12g.\nMean validation tau-b across five targets = %.6f.\n',N{ix},params(1,1),params(1,2),best);
 for k=1:6
 fprintf(f,'\n%s  ',names{k});
 rr=unique(rankTable(:,k));
 for j=1:numel(rr)
 ids=find(rankTable(:,k)==rr(j));
 if j>1,fprintf(f,' > ');end
 for h=1:numel(ids),if h>1,fprintf(f,' = ');end;fprintf(f,'A%d',ids(h));end
 end
 fprintf(f,'\n');
 end
 fprintf(f,'\nOf five reference methods, %d agree on the winner set and %d on all ranks.\n',sum(winner(1,2:6)),sum(exact(1,2:6)));
 fprintf(f,'Descriptive comparison only. Selection targets share the reference methods. Scores use different scales.\n');
 fclose(f);
 drawcomparison(D,names,rankTable,tau,out);
end
disp(['Saved results in ' out]);
end

function r=ranks(s)
r=zeros(size(s));
for i=1:length(s),r(i)=1+sum(s>s(i))+.5*(sum(s==s(i))-1);end
end
function f=openout(out,name)
f=fopen(fullfile(out,name),'wt');assert(f>=0);
end
function nums(f,x)
fprintf(f,',%.17g',x);fprintf(f,'\n');
end

function h=canvas(name)
h=figure('Color','w','Name',name,'NumberTitle','off','Position',[70 80 1060 570],'PaperPositionMode','auto');
annotation(h,'textbox',[.03 .905 .94 .08],'String',name,'EdgeColor','none','FontWeight','bold','FontSize',16,'Color',[.13 .22 .32],'HorizontalAlignment','center');
end

function styleplot
set(gca,'FontName','Arial','FontSize',11,'Box','off','TickLength',[0 0],'XColor',[.15 .21 .29],'YColor',[.15 .21 .29]);
end

function exportplot(h,out,name)
drawnow;
hgsave(h,fullfile(out,[name '.fig']));
print(h,fullfile(out,[name '.png']),'-dpng','-r300');
end

function drawmatrix(D,out)
h=canvas('Campus study   /   Illustrative decision matrix');
axes('Position',[.19 .19 .72 .66]);
S=D.mu-D.nu;imagesc(S,[-1 1]);
colormap(interp1([0 .5 1],[.82 .36 .17;.985 .97 .92;.02 .36 .39],linspace(0,1,256)));
set(gca,'XTick',1:4,'XTickLabel',D.criteria,'YTick',1:4,'YTickLabel',D.models);
styleplot; colorbar;
for i=1:4,for j=1:4
 col=[.1 .16 .22];if S(i,j)>.60,col=[1 1 1];end
 text(j,i,sprintf('(%.2f, %.2f)',D.mu(i,j),D.nu(i,j)),'Color',col,'FontWeight','bold','HorizontalAlignment','center','FontSize',13);
end;end
annotation(h,'textbox',[.04 .02 .92 .08],'String','Cells show (membership, non-membership). Color shows their difference after reversing latency once.','HorizontalAlignment','center','EdgeColor','none','FontSize',11);
exportplot(h,out,'01_matrix');
end

function drawrank(D,A,pq,out)
h=canvas('Campus study   /   IFBM ranking');
axes('Position',[.22 .17 .7 .62]);hold on
[tmp,o]=sort(A(:,5));
for j=1:4
 i=o(j);s=A(i,4);y=5-j;
 col=[.07 .45 .47];if A(i,5)==min(A(:,5)),col=[.81 .33 .13];end
 patch([0 s s 0],y+[-.24 -.24 .24 .24],col,'EdgeColor','none');
 text(s+.025,y,sprintf('%.4f   (rank %g)',s,A(i,5)),'FontSize',11);
end
axis([min(0,min(A(:,4))-.1) max(.4,max(A(:,4)))+.32 .5 4.5]);
set(gca,'YTick',1:4,'YTickLabel',D.models(o(4:-1:1)));styleplot;
xlabel('IFBM membership minus non-membership');
title(sprintf('Validation-selected parameters     p = %.6g      q = %.6g',pq(1),pq(2)));
exportplot(h,out,'02_ifbm_ranking');
end

function drawcomparison(D,names,T,tau,out)
h=canvas('Campus study   /   Agreement across six ranking methods');
axes('Position',[.18 .33 .78 .47]);
imagesc(T,[1 4]);colormap(interp1([1 2 3 4],[.04 .35 .38;.36 .67 .66;.77 .87 .83;.96 .94 .88],linspace(1,4,128)));
set(gca,'XTick',1:6,'XTickLabel',names,'YTick',1:4,'YTickLabel',D.models);styleplot;
title('Alternative ranks     /     1 = most preferred');
for i=1:4,for j=1:6
 col=[.1 .16 .24];if T(i,j)<1.8,col=[1 1 1];end
 text(j,i,sprintf('%g',T(i,j)),'Color',col,'FontWeight','bold','HorizontalAlignment','center','FontSize',15);
end;end
axes('Position',[.18 .09 .78 .10]);axis([.5 6.5 0 1]);axis off
text(.95,.5,'Kendall \tau_b vs IFBM','HorizontalAlignment','right','FontSize',11);
for j=2:6,text(j,.5,sprintf('%.3f',tau(1,j)),'HorizontalAlignment','center','FontSize',12,'Color',[.07 .35 .4]);end
exportplot(h,out,'03_comparison');
end

% Local numerical routines adapted from Continuous_IFBM/Compare_IFBM_Auto.m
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

function [s,m,v]=bm(a,b,pq)
m=part(a,pq); v=1-part(b,pq); s=m-v;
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


