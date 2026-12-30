%% Step 3h: Final Source-Tuned 2x2 Matrix + Paired Tests + Collapse Check
% Strict inductive protocol:
%   - F437 tuned on fluoTrain -> t_fg* = 0.95 (already selected in Step 3g)
%   - F80  tuned on fluoTrain -> t_fg* = 0.90 (already selected in Step 3g)
%   - H78  tuned on histoTrain (inverted) -> selected here, then applied blind
%
% Methods log / limitations:
%   1. Only t_fg is tuned; seeds = (probInt >= 0.5) & (probBnd < 0.4) remains
%      hardcoded identically across all arms.
%   2. Source-tuning sample sizes differ: H78 selects t_fg* on 78 images,
%      while F437 and F80 select on 437 images (noisier selection for H78).
%   3. h_rel = 0.15 is doubly transplanted: tuned on the classical pipeline
%      with r_est from a provisional foreground mask, whereas here r_est is
%      computed from eroded seeds (smaller at high t_fg such as 0.95).
%      Applied identically across U-Net arms, not optimized for this pipeline.
clear; clc;
imformats('factory');

dataDir   = '/tmp/stage1_train';
patchSize = [128 128];
stride    = patchSize(1) / 2;

load('dsb_splits.mat', 'fluoTest', 'histoTrain', 'histoTest');
load('unet_3class_models.mat', 'net_F437', 'net_F80', 'net_H78', 'bestHRel');
load('classical_adaptive.mat', 'ad_F_raw');

tFgGrid = [0.30 0.40 0.50 0.60 0.70 0.80 0.85 0.90 0.95];

%% 1. Tune H78 on its OWN source domain (histoTrain, inverted)
fprintf('=== 1. Tuning H78 on histoTrain (%d images, inverted) ===\n', numel(histoTrain));
gtHTr = preload_gt(dataDir, histoTrain);
pHTr  = cache_probs(net_H78, histoTrain, dataDir, patchSize, stride, true);

medHTr = zeros(size(tFgGrid));
for g = 1:numel(tFgGrid)
    s = eval_from_cache(pHTr, gtHTr, tFgGrid(g), bestHRel);
    medHTr(g) = median(s.mAP);
    fprintf('  [histoTrain] t_fg=%.2f -> med mAP=%.3f | Dice=%.3f | M=%d | S=%d\n', ...
        tFgGrid(g), medHTr(g), median(s.dice), sum(s.merges), sum(s.splits));
end
[~, bestIdx] = max(medHTr);
t_H78  = tFgGrid(bestIdx);
t_F437 = 0.95;
t_F80  = 0.90;
fprintf('>> Selected source-tuned t_fg*: F437=%.2f | F80=%.2f | H78=%.2f (histoTrain mAP=%.3f)\n\n', ...
    t_F437, t_F80, t_H78, medHTr(bestIdx));
clear pHTr gtHTr;

%% 2. Evaluate all 3 models on BOTH test sets at source-tuned t_fg*
fprintf('=== 2. Evaluating Source-Tuned 2x2 Matrix ===\n');
gtFTe = preload_gt(dataDir, fluoTest);
gtHTe = preload_gt(dataDir, histoTest);

pF437_F = cache_probs(net_F437, fluoTest,  dataDir, patchSize, stride, false);
pF437_H = cache_probs(net_F437, histoTest, dataDir, patchSize, stride, true);
s_F437_F = eval_from_cache(pF437_F, gtFTe, t_F437, bestHRel);
s_F437_H = eval_from_cache(pF437_H, gtHTe, t_F437, bestHRel);
clear pF437_F pF437_H;

pF80_F = cache_probs(net_F80, fluoTest,  dataDir, patchSize, stride, false);
pF80_H = cache_probs(net_F80, histoTest, dataDir, patchSize, stride, true);
s_F80_F = eval_from_cache(pF80_F, gtFTe, t_F80, bestHRel);
s_F80_H = eval_from_cache(pF80_H, gtHTe, t_F80, bestHRel);
clear pF80_F pF80_H;

pH78_H = cache_probs(net_H78, histoTest, dataDir, patchSize, stride, true);
pH78_F = cache_probs(net_H78, fluoTest,  dataDir, patchSize, stride, false);
s_H78_H = eval_from_cache(pH78_H, gtHTe, t_H78, bestHRel);
s_H78_F = eval_from_cache(pH78_F, gtFTe, t_H78, bestHRel);
clear pH78_H pH78_F;

fprintf('\n--- Source-Tuned 2x2 Matrix (imhmin, h_rel=%.2f) ---\n', bestHRel);
print_summary(sprintf('F437 (t=%.2f) -> Fluo  (In)', t_F437), s_F437_F);
print_summary(sprintf('F437 (t=%.2f) -> Histo (X)',  t_F437), s_F437_H);
print_summary(sprintf('F80  (t=%.2f) -> Fluo  (In)', t_F80),  s_F80_F);
print_summary(sprintf('F80  (t=%.2f) -> Histo (X)',  t_F80),  s_F80_H);
print_summary(sprintf('H78  (t=%.2f) -> Histo (In)', t_H78),  s_H78_H);
print_summary(sprintf('H78  (t=%.2f) -> Fluo  (X)',  t_H78),  s_H78_F);

%% 3. Paired Wilcoxon Signed-Rank Tests on fluoTest (n=109)
fprintf('\n--- Paired Tests on fluoTest (n=%d, source-tuned t_fg*) ---\n', numel(fluoTest));
run_pair('F437 - H78', s_F437_F.mAP, s_H78_F.mAP);
run_pair('F437 - F80', s_F437_F.mAP, s_F80_F.mAP);
run_pair('F80  - H78', s_F80_F.mAP,  s_H78_F.mAP);

assert(height(ad_F_raw) == numel(fluoTest), 'classical result length mismatch');
run_pair('F437 - Classical', s_F437_F.mAP, ad_F_raw.mAP);

%% 4. Paired Wilcoxon Signed-Rank Tests on histoTest (n=27)
fprintf('\n--- Paired Tests on histoTest (n=%d, source-tuned t_fg*) ---\n', numel(histoTest));
run_pair('H78 - F437', s_H78_H.mAP, s_F437_H.mAP);
run_pair('H78 - F80',  s_H78_H.mAP, s_F80_H.mAP);

%% 5. Pre-registered collapse check (>= 50% relative drop vs in-domain)
fprintf('\n--- Pre-Registered Collapse Criterion (>=50%% relative drop) ---\n');
check_collapse('H78->Histo vs F437->Histo', median(s_H78_H.mAP),  median(s_F437_H.mAP));
check_collapse('H78->Histo vs F80->Histo',  median(s_H78_H.mAP),  median(s_F80_H.mAP));
check_collapse('F437->Fluo vs H78->Fluo',   median(s_F437_F.mAP), median(s_H78_F.mAP));
check_collapse('F80->Fluo  vs H78->Fluo',   median(s_F80_F.mAP),  median(s_H78_F.mAP));

save('final_source_tuned_2x2.mat', 't_F437', 't_F80', 't_H78', 'tFgGrid', 'medHTr', ...
    's_F437_F', 's_F437_H', 's_F80_F', 's_F80_H', 's_H78_H', 's_H78_F');
fprintf('\nSaved final_source_tuned_2x2.mat\n');

%% Local helpers
function gtCache = preload_gt(dataDir, idList)
    n = numel(idList); gtCache = cell(n, 1);
    for i = 1:n
        mFiles = dir(fullfile(dataDir, idList{i}, 'masks', '*.png'));
        firstM = imread(fullfile(dataDir, idList{i}, 'masks', mFiles(1).name));
        gtL = zeros(size(firstM), 'uint16');
        for k = 1:numel(mFiles)
            mk = imread(fullfile(dataDir, idList{i}, 'masks', mFiles(k).name)) > 0;
            gtL(mk & (gtL == 0)) = k;
        end
        gtCache{i} = gtL;
    end
end

function probCache = cache_probs(net, idList, dataDir, pSz, stride, doInvert)
    n = numel(idList); probCache = cell(n, 1);
    for i = 1:n
        imgFile = dir(fullfile(dataDir, idList{i}, 'images', '*.png'));
        I = imread(fullfile(dataDir, idList{i}, 'images', imgFile(1).name));
        if size(I,3) == 4, I = I(:,:,1:3); end
        if size(I,3) == 3, I = rgb2gray(I); end
        I = im2single(I); if doInvert, I = imcomplement(I); end
        I = mat2gray(I);
        [H, W] = size(I);
        padH = max(0, pSz(1) - H); padW = max(0, pSz(2) - W);
        Ipad = padarray(I, [padH padW], 'symmetric', 'post');
        [Hp, Wp] = size(Ipad);
        probSum = zeros(Hp, Wp, 3, 'single'); cntMap = zeros(Hp, Wp, 'single');
        rS = unique([1:stride:(Hp - pSz(1) + 1), Hp - pSz(1) + 1]);
        cS = unique([1:stride:(Wp - pSz(2) + 1), Wp - pSz(2) + 1]);
        for r0 = rS
            for c0 = cS
                sc = predict(net, Ipad(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1));
                probSum(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1, :) = probSum(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1, :) + sc;
                cntMap(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1) = cntMap(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1) + 1;
            end
        end
        probCache{i} = probSum(1:H, 1:W, :) ./ max(cntMap(1:H, 1:W), 1);
    end
end

function T = eval_from_cache(probCache, gtCache, t_fg, h_rel)
    n = numel(probCache);
    mAP = zeros(n,1); dice = zeros(n,1); merges = zeros(n,1); splits = zeros(n,1);
    for i = 1:n
        probs = probCache{i}; probInt = probs(:,:,2); probBnd = probs(:,:,3);
        fg = bwareaopen(imfill((probInt + probBnd) >= t_fg, 'holes'), 20);
        seeds = bwareaopen((probInt >= 0.5) & (probBnd < 0.4) & fg, 10);
        if any(seeds(:))
            D = -bwdist(~seeds);
            props = regionprops(seeds, 'Area');
            r_est = median(sqrt([props.Area] / pi), 'omitnan');
            if isnan(r_est) || r_est < 3, r_est = 7; end
            L = watershed(imhmin(D, h_rel * r_est));
            L(~fg) = 0; prL = double(bwlabel(L > 0));
        else
            prL = double(bwlabel(fg));
        end
        s = eval_instances(prL, double(gtCache{i}));
        mAP(i) = s.mAP; dice(i) = s.dice; merges(i) = s.merges; splits(i) = s.splits;
    end
    T = table(mAP, dice, merges, splits);
end

function print_summary(label, T)
    fprintf('%-30s | mAP=%.3f [%.3f, %.3f] | Dice=%.3f | Merges=%d | Splits=%d\n', ...
        label, median(T.mAP), quantile(T.mAP,0.25), quantile(T.mAP,0.75), ...
        median(T.dice), sum(T.merges), sum(T.splits));
end

function run_pair(label, a, b)
    d = a(:) - b(:);
    fprintf('%-18s | med diff=%+.3f | first>second: %5.1f%% | p=%.4f\n', ...
        label, median(d), 100*mean(d > 0), signrank(a, b));
end

function check_collapse(label, inDom, xDom)
    relDrop = 100 * (inDom - xDom) / max(inDom, 1e-6);
    flag = "NO"; if relDrop >= 50, flag = "COLLAPSE"; end
    fprintf('%-28s | in=%.3f -> x=%.3f | rel drop=%5.1f%% | %s\n', ...
        label, inDom, xDom, relDrop, flag);
end