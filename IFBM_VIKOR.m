function outputDir = IFBM_VIKOR()
% IFBM_VIKOR  Standalone synthetic rank imitation study for MATLAB R2010a.
% Run IFBM_VIKOR from a writable current folder. No toolboxes or Excel required.
% Scores always favor larger values. All model choices precede test reporting.
% See README for specific fuzzy conventions. Local functions are private.
method = 'VIKOR';
N = 10000; tr = 1:7000; va = 7001:8500; te = 8501:N;
split = [ones(7000,1);2*ones(1500,1);3*ones(1500,1)];
outputDir = fullfile(pwd,['Results_' method '_' datestr(now,'yyyymmdd_HHMMSS')]);
if exist(outputDir,'dir'), error('Output folder exists. Retry in one second.'); end
mkdir(outputDir);
fprintf('IF-%s | Generating %d shared matrices...\n',method,N);
% The 4 columns index alternatives, dimension 3 indexes criteria.
Z = reshape(uniforms(32*N,314159),[2 4 4 N]);
a = .02+.96*permute(reshape(Z(1,:,:,:),[4 4 N]),[3 2 1]);
b = .02+.96*permute(reshape(Z(2,:,:,:),[4 4 N]),[3 2 1]);
mu = min(a,b); nu = 1-max(a,b); hes = 1-mu-nu;
assert(all(mu(:)>0 & nu(:)>0 & hes(:)>=-1e-14));
% C1-C3 are benefits. C4 is a cost. Complement it for oriented methods.
M = mu; V = nu; M(:,:,4) = nu(:,:,4); V(:,:,4) = mu(:,:,4);
target = targetScores(M,V,mu,nu);
assert(all(isfinite(target(:))));
F = matrixFeatures(M,V);
center = mean(F(tr,:),1); scale = max(std(F(tr,:),1,1),1e-12);
X = bsxfun(@rdivide,bsxfun(@minus,F,center),scale);
% Ordered products imply symmetry in p,q. Evaluate all 55 distinct pairs.
grid = zeros(55,2); B = zeros(N,4,55); T = zeros(N,55); k = 0;
fprintf('Scoring the IFBM grid...\n');
for p = 1:10
    for q = p:10
        k = k+1; grid(k,:) = [p q];
        B(:,:,k) = bonf(M,p,q)+bonf(1-V,p,q)-1;
        T(:,k) = kendall(target,B(:,:,k));
    end
end
assert(all(isfinite(B(:))) && all(abs(B(:))<=1+1e-10));
assert(max(max(abs(bonf(.4*ones(5,4,4),3,5)-.4)))<1e-10);
assert(max(max(abs(bonf(M(1:5,:,:),2,5)-bonf(M(1:5,:,:),5,2))))<1e-10);
[ignore,fixed] = max(mean(T(tr,:),1));
fprintf('Training 32-48-55 network with validation selection...\n');
[net,history] = trainNet(X(tr,:),T(tr,:),X(va,:),T(va,:));
net.center = center; net.scale = scale; net.grid = grid;
predictedAdvantages = predictNet(X,net);
[ignore,chosen] = max(predictedAdvantages,[],2);
[ceiling,oracle] = max(T,[],2);
ids = (1:N)'; choices = [ones(N,1),fixed*ones(N,1),chosen,oracle];
rt = rank4(target); stats = zeros(12,7);
sets = {tr,va,te}; tau = zeros(N,4); exact = tau; winner = tau; rho = tau;
detail = [ids split grid(chosen,:) grid(oracle,:) target rt];
for m = 1:4
    picked = zeros(N,4);
    for j = 1:4
        picked(:,j) = B(sub2ind(size(B),ids,j*ones(N,1),choices(:,m)));
    end
    rp = rank4(picked);
    tau(:,m) = kendall(target,picked);
    exact(:,m) = all(rp==rt,2);
    winner(:,m) = all((rp==minRows(rp))==(rt==minRows(rt)),2);
    d = bsxfun(@minus,rp,2.5); e = bsxfun(@minus,rt,2.5);
    rho(:,m) = sum(d.*e,2)./max(sqrt(sum(d.^2,2).*sum(e.^2,2)),eps);
    for s = 1:3
        ix = sets{s};
        stats(4*(s-1)+m,:) = [s m length(ix) mean(tau(ix,m)) ...
            mean(exact(ix,m)) mean(winner(ix,m)) mean(rho(ix,m))];
    end
    if m==3, detail = [detail picked rp]; end
end
assert(all(tau(:,3)<=ceiling+1e-12));
detail = [detail tau exact(:,3) winner(:,3) rho(:,3) ceiling-tau(:,3)];
fprintf('Held-out tau-b | default %.4f, fixed %.4f, neural %.4f, grid %.4f\n',stats(9:12,4));
% Save before exporting. No target scores or oracle values enter inference.
save(fullfile(outputDir,[method '.mat']),'method','mu','nu','hes','split',...
    'target','F','net','history','predictedAdvantages','grid','B','T',...
    'choices','fixed','stats','detail','tau','exact','winner','rho','-v7');
inputs = zeros(N*4,15);
for j = 1:4
    inputs(j:4:end,:) = [ids split j*ones(N,1) reshape(mu(:,j,:),N,4) ...
        reshape(nu(:,j,:),N,4) reshape(hes(:,j,:),N,4)];
end
gridNames = {'ID','Split'};
for j=1:55
    gridNames{j+2} = sprintf('p%d_q%d',grid(j,1),grid(j,2));
end
heads = {{'Split','Model','Count','MeanTauB','ExactRate','TopRate','MeanRho'},...
    {'ID','Split','NN_p','NN_q','Grid_p','Grid_q','Target1','Target2','Target3','Target4',...
    'Rank1','Rank2','Rank3','Rank4','BM1','BM2','BM3','BM4','PredRank1','PredRank2','PredRank3','PredRank4',...
    'Tau11','TauFixed','TauNN','TauGrid','ExactNN','TopNN','RhoNN','GridGap'},...
    {'ID','Split','Alternative','Mu1','Mu2','Mu3','Mu4','Nu1','Nu2','Nu3','Nu4','Pi1','Pi2','Pi3','Pi4'},...
    {'Epoch','TrainMSE','ValidMSE','ValidTauB'},...
    {'PairID','p','q','TrainingTau','NNtestCount','GridTestCount'},gridNames,...
    {'FixedP','FixedQ','BestEpoch','DataSeed','TrainN','ValidN','TestN'}};
counts = [(1:55)' grid mean(T(tr,:),1)' accumarray(chosen(te),1,[55 1]) accumarray(oracle(te),1,[55 1])];
tables = {stats,detail,inputs,history,counts,[ids split T],[grid(fixed,:) net.epoch 314159 7000 1500 1500]};
names = {'Summary','Predictions','Inputs','Training','Pairs','GridTau','Settings'};
fprintf('Writing Excel workbook and PNG charts...\n');
try
    workbook(outputDir,method,names,heads,tables);
catch problem
    warning('Workbook export failed: %s. Exporting CSV sheets.',problem.message);
    for j=1:length(names)
        f = fopen(fullfile(outputDir,[names{j} '.csv']),'wt');
        fprintf(f,'%s',heads{j}{1}); fprintf(f,',%s',heads{j}{2:end}); fprintf(f,'\n');
        fprintf(f,[repmat('%.15g,',1,size(tables{j},2)-1) '%.15g\n'],tables{j}');
        fclose(f);
    end
end
charts(outputDir,method,stats,history,net.epoch,counts);
fprintf('Finished. Results saved in %s\n',outputDir);
end

function U = uniforms(n,seed)
% Park-Miller integer arithmetic stays below 2^53.
U = zeros(n,1);
for k=1:n
    seed = mod(16807*seed,2147483647);
    U(k) = seed/2147483647;
end
end

function A = minRows(x)
A = repmat(min(x,[],2),1,size(x,2));
end

function s = targetScores(M,V,mu,nu)
% IF-VIKOR: higher utility is 1-Q, compromise coefficient 0.5.
[d,e,w] = idealDistances(M,V);
g = bsxfun(@rdivide,d,max(w,1e-15));
s = 1-.5*(normalizeRows(mean(g,3))+normalizeRows(max(g,[],3)));
end

function [d,e,w] = idealDistances(M,V)
a = max(M,[],2); b = min(V,[],2);
c = min(M,[],2); f = max(V,[],2);
d = distanceIF(M,V,a,b); e = distanceIF(M,V,c,f);
w = distanceIF(a,b,c,f);
end

function d = distanceIF(M,V,a,b)
d = sqrt((bsxfun(@minus,M,a).^2+bsxfun(@minus,V,b).^2+...
    bsxfun(@minus,1-M-V,1-a-b).^2)/2);
end

function s = normalizeRows(x)
s = bsxfun(@rdivide,x-minRows(x),max(max(x,[],2)-min(x,[],2),1e-15));
end

function Y = bonf(X,p,q)
% Xu & Yager (2011), DOI 10.1109/TSMCB.2010.2072918.
% Membership is Y(M); nonmembership is 1-Y(1-V).
% Logarithms retain precision when high powers are small.
A = X.^p; C = X.^q; L = zeros(size(X,1),4);
for j=1:3
    for k=j+1:4
        L = L+log1p(-A(:,:,j).*C(:,:,k));
        L = L+log1p(-A(:,:,k).*C(:,:,j));
    end
end
Y = (-expm1(L/12)).^(1/(p+q));
end

function R = rank4(x)
R = ones(size(x));
for i=1:4
    for j=1:4
        if i~=j
            R(:,i) = R(:,i)+(x(:,j)>x(:,i))+.5*(x(:,j)==x(:,i));
        end
    end
end
end

function t = kendall(x,y)
a = [1 1 1 2 2 3]; b = [2 3 4 3 4 4];
u = sign(x(:,a)-x(:,b)); v = sign(y(:,a)-y(:,b));
t = sum(u.*v,2)./max(1,sqrt(sum(u.^2,2).*sum(v.^2,2)));
end

function F = matrixFeatures(M,V)
% Sort alternatives by mean score so row permutations do not affect p,q
% for distinct means. Features come exclusively from the decision matrix.
D = M-V; n = size(M,1);
G = cat(3,mean(D,3),std(D,1,3),min(D,[],3),max(D,[],3),...
    mean(1-M-V,3),D(:,:,4),mean(M,3),mean(V,3));
[ignore,order] = sort(mean(D,3),2);
F = zeros(n,32);
for j=1:4
    for k=1:8
        F(:,8*(j-1)+k) = G(sub2ind(size(G),(1:n)',order(:,j),k*ones(n,1)));
    end
end
end

function [net,history] = trainNet(X,T,V,W)
% Predict relative Kendall advantages of the 55 symmetric parameter pairs.
% Backpropagation uses only training examples. Select by validation tau-b.
n = size(X,1); nv = size(V,1);
Y = bsxfun(@minus,T,mean(T,2)); Z = bsxfun(@minus,W,mean(W,2));
A = (reshape(uniforms(33*48,27182),48,33)'-.5)*.48; A(end,:) = 0;
C = (reshape(uniforms(49*55,86753),55,49)'-.5)*.04; C(end,:) = 0;
ma = zeros(size(A)); va = ma; mc = zeros(size(C)); vc = mc;
U = [X ones(n,1)]; history = zeros(60,4); best = -Inf; t = 0;
for ep=1:60
    [ignore,order] = sort(uniforms(n,79001+ep));
    for first=1:128:n
        ix = order(first:min(first+127,n)); b = length(ix);
        H = tanh(U(ix,:)*A); L = [H ones(b,1)];
        E = (L*C-Y(ix,:))/b;
        ga = U(ix,:)'*((E*C(1:end-1,:)').*(1-H.^2)); gc = L'*E;
        t = t+1;
        [A,ma,va] = adam(A,ga,ma,va,t);
        [C,mc,vc] = adam(C,gc,mc,vc,t);
    end
    current.A = A; current.C = C; current.epoch = ep;
    trainErr = predictNet(X,current)-Y; values = predictNet(V,current);
    validErr = values-Z; [ignore,idx] = max(values,[],2);
    val = mean(W(sub2ind(size(W),(1:nv)',idx)));
    history(ep,:) = [ep mean(trainErr(:).^2) mean(validErr(:).^2) val];
    if val>best+1e-12, net = current; best = val; end
    if mod(ep,10)==0, fprintf('Epoch %d/60 | validation tau %.4f\n',ep,val); end
end
end

function S = predictNet(X,net)
o = ones(size(X,1),1);
S = [tanh([X o]*net.A) o]*net.C;
end

function [w,m,v] = adam(w,g,m,v,t)
m = .9*m+.1*g; v = .999*v+.001*g.^2;
w = w-.003*(m/(1-.9^t))./(sqrt(v/(1-.999^t))+1e-8);
end

function workbook(folder,method,names,headers,tables)
% Minimal Office Open XML. The built-in ZIP utility uses MATLAB's JVM.
% No ActiveX, installed Excel, third-party code or newer table API.
root = tempname; mkdir(root); mkdir(fullfile(root,'_rels'));
mkdir(fullfile(root,'xl')); mkdir(fullfile(root,'xl','_rels'));
mkdir(fullfile(root,'xl','worksheets'));
rel = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main';
start = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">';
types = ['<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' ...
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>' ...
    '<Default Extension="xml" ContentType="application/xml"/>' ...
    '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'];
book = ['<workbook xmlns="' ns '" xmlns:r="' rel '"><sheets>'];
links = start;
files = {'[Content_Types].xml','_rels/.rels','xl/workbook.xml','xl/_rels/workbook.xml.rels'};
put(root,files{2},[start '<Relationship Id="rId1" Type="' rel '/officeDocument" Target="xl/workbook.xml"/></Relationships>']);
for j = 1:length(names)
    id = num2str(j); path = ['worksheets/sheet' id '.xml'];
    files{end+1} = ['xl/' path];
    book = [book '<sheet name="' names{j} '" sheetId="' id '" r:id="rId' id '"/>'];
    types = [types '<Override PartName="/xl/' path '" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'];
    links = [links '<Relationship Id="rId' id '" Type="' rel '/worksheet" Target="' path '"/>'];
    writeSheet(fullfile(root,files{end}),ns,headers{j},tables{j});
end
put(root,files{1},[types '</Types>']);
put(root,files{3},[book '</sheets></workbook>']);
put(root,files{4},[links '</Relationships>']);
archive = fullfile(folder,[method '.zip']);
included = zip(archive,files,root);
if numel(included)~=numel(files), error('Incomplete ZIP archive.'); end
movefile(archive,fullfile(folder,[method '.xlsx']));
% Only the new files created by this call are removed.
for k=1:numel(files), delete(fullfile(root,files{k})); end
rmdir(fullfile(root,'xl','worksheets')); rmdir(fullfile(root,'xl','_rels'));
rmdir(fullfile(root,'xl')); rmdir(fullfile(root,'_rels')); rmdir(root);
end

function put(root,path,contents)
f = fopen(fullfile(root,path),'w');
if f<0, error('Cannot create XML part.'); end
fprintf(f,'%s',contents); fclose(f);
end

function writeSheet(path,ns,head,A)
[n,k] = size(A); assert(k==length(head) && all(isfinite(A(:))));
f = fopen(path,'w'); if f<0, error('Cannot create worksheet.'); end
fprintf(f,'<worksheet xmlns="%s"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>',ns);
fprintf(f,'<cols><col min="1" max="%d" width="16" customWidth="1"/></cols><sheetData><row r="1">',k);
for j=1:k, fprintf(f,'<c t="inlineStr"><is><t>%s</t></is></c>',head{j}); end
fprintf(f,'</row>');
fmt = ['<row r="%d">' repmat('<c><v>%.15g</v></c>',1,k) '</row>'];
for i=1:500:n
    ix = i:min(i+499,n);
    fprintf(f,fmt,[ix+1;A(ix,:)']);
end
fprintf(f,'</sheetData></worksheet>');
if fclose(f)~=0, error('Worksheet write failed.'); end
end

function charts(folder,method,stats,h,ep,counts)
f = figure('Visible','off','Color','w','Position',[50 50 1100 720]);
set(f,'PaperPositionMode','auto');
names = {'Default','Fixed','Network','Grid best'};
subplot(2,2,1); bar(stats(9:12,4),.68,'FaceColor',[.07 .38 .50]);
set(gca,'XTick',1:4,'XTickLabel',names); ylim([0 1]); grid on;
title([method '  |  Test Kendall tau-b']);
subplot(2,2,2); bar(100*stats(9:12,5:6)); ylim([0 100]);
set(gca,'XTick',1:4,'XTickLabel',names); ylabel('Percent');
legend('Exact ranking','Winner set','Location','SouthEast'); title('Test agreement'); grid on;
subplot(2,2,3); plot(h(:,1),h(:,4),'LineWidth',1.5); hold on;
plot(ep,h(ep,4),'ro','MarkerFaceColor','r'); xlabel('Epoch'); ylabel('Validation tau-b');
title(sprintf('Selected epoch %d',ep)); grid on;
subplot(2,2,4); mat = zeros(10);
for j=1:55, mat(counts(j,2),counts(j,3)) = counts(j,5); end
imagesc(1:10,1:10,mat); axis xy; colorbar; xlabel('q'); ylabel('p');
title('Network pair counts on test matrices');
print(f,'-dpng','-r150',fullfile(folder,[method '_overview.png'])); close(f);
f = figure('Visible','off','Color','w','Position',[60 60 800 440]);
set(f,'PaperPositionMode','auto');
plot(h(:,1),h(:,2:3),'LineWidth',1.5); grid on;
title([method '  |  Relative tau prediction error']);
xlabel('Epoch'); ylabel('Mean squared error'); legend('Training','Validation');
print(f,'-dpng','-r150',fullfile(folder,[method '_loss.png'])); close(f);
end

