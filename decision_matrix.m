function D=decision_matrix
% Hypothetical campus study. Rows A1-A4 and columns C1-C4.
% Assumed lower and upper percentiles, not observed UCI measurements.
% First three columns are F1 values. Fourth column is p95 latency in ms.
D.models={'A1 Random forest','A2 RBF SVM','A3 KNN','A4 MLP'};
D.criteria={'C1 Walking','C2 Stairs','C3 Posture','C4 Latency'};
D.methods={'TOPSIS','VIKOR','EDAS','WASPAS','COPRAS'};
D.low=[.90 .81 .86 12; .92 .84 .90 21; .87 .75 .84 30; .88 .79 .89 8];
D.high=[.96 .91 .94 19; .97 .93 .96 32; .94 .88 .93 46; .95 .90 .95 16];
D.anchors=[5 55]; % illustrative fast and slow anchors in milliseconds
a=D.low; b=D.high;
assert(all(a(:)<=b(:)) && diff(D.anchors)>0);
a(:,4)=max(0,min(1,(a(:,4)-D.anchors(1))/diff(D.anchors)));
b(:,4)=max(0,min(1,(b(:,4)-D.anchors(1))/diff(D.anchors)));
assert(all(a(:)>0 & b(:)<1)); % log-domain routine uses interior values
D.rawMu=a; D.rawNu=1-b; D.mu=a; D.nu=1-b;
D.mu(:,4)=D.rawNu(:,4); D.nu(:,4)=D.rawMu(:,4);
D.pi=1-D.mu-D.nu;
assert(all(D.pi(:)>=-1e-12));
D.weights=ones(1,4)/4;
end
