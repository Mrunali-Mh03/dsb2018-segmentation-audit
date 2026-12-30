%% Step 3i: Final Two Checks (H78 vs Classical on Histo + F437->Histo Target-Calibrated Decomposition)
clear; clc;
imformats('factory');

dataDir   = '/tmp/stage1_train';
patchSize = [128 128];
stride    = patchSize(1) / 2;

load('dsb_splits.mat', 'histoTrain', 'histoTest');
load('unet_3class_models.mat', 'net_F437', 'bestHRel');
load('classical_adaptive.mat', 'ad_H_inv');
load('final_source_tuned_2x2.mat', 's_H78_H', 's_F437_H');

%% 1. Paired Wilcoxon test: H78 (t=0.85) vs Classical Adaptive Histo-Inv (n=27)
% Note: Verify in your classical script that ad_H_inv iterated histoTest in order.
assert(numel(ad_H_inv.mAP) == numel(histoTest), 'ad_H_inv length mismatch');
d_cls = s_H78_H.mAP(:) - ad_H_inv.mAP(:);
fprintf('=== 1. Paired Test on histoTest (n=%d) ===\n', numel(histoTest));
fprintf('H78 (t=0.85) - Classical Histo-Inv | med diff=%+.3f | H78>Classical: %5.1f%% | p=%.4f\n\n', ...
    median(d_cls), 100*mean(d_cls > 0), signrank(s_H78_H.mAP, ad_H_inv.mAP));

%% 2. Target-calibrated decomposition: F437 tuned on labelled histoTrain
% Unified grid with Step_3h; max() selects the first index on exact ties.
fprintf('=== 2. Target-Calibrated Tuning: F437 on histoTrain (%d images, inverted) ===\n', numel(histoTrain));
tFgGrid = [0.30 0.40 0.50 0.60 0.70 0.80 0.85 0.90 0.95];
gtHTr = preload_gt(dataDir, histoTrain);
pHTr  = cache_probs(net_F437, histoTrain, dataDir, patchSize, stride, true);

medTr = zeros(size(tFgGrid));
for g = 1:numel(tFgGrid)
    s = eval_from_cache(pHTr, gtHTr, tFgGrid(g), bestHRel);
    medTr(g) = median(s.mAP);
    fprintf('  [histoTrain target-cal] t_fg=%.2f -> med mAP=%.3f | Dice=%.3f\n', ...
        tFgGrid(g), medTr(g), median(s.dice));
end
[~, bestIdx] = max(medTr);
t_cal = tFgGrid(bestIdx);
clear pHTr gtHTr;

gtHTe = preload_gt(dataDir, histoTest);
pHTe  = cache_probs(net_F437, histoTest, dataDir, patchSize, stride, true);
s_cal = eval_from_cache(pHTe, gtHTe, t_cal, bestHRel);
clear pHTe gtHTe;

srcMed = median(s_F437_H.mAP);
calMed = median(s_cal.mAP);
inMed  = median(s_H78_H.mAP);
totGap = inMed - srcMed;

fprintf('\n--- F437 -> Histo Gap Decomposition ---\n');
fprintf('Source-tuned     (t=0.95, inductive) : %.3f\n', srcMed);
fprintf('Target-calibrated(t=%.2f, histoTrain): %.3f (Dice=%.3f)\n', t_cal, calMed, median(s_cal.dice));
fprintf('H78 in-domain    (t=0.85, ceiling)   : %.3f\n', inMed);

if calMed > inMed
    fprintf('NOTE: target-calibrated F437 (%.3f) exceeds H78 in-domain (%.3f).\n', calMed, inMed);
    fprintf('Threshold mismatch accounts for the entire gap; no representation penalty.\n');
else
    fprintf('Total gap: %.3f | Threshold mismatch: %+.3f (%.1f%%) | Representation mismatch: %+.3f (%.1f%%)\n', ...
        totGap, calMed - srcMed, 100*(calMed - srcMed)/max(totGap, 1e-6), ...
        inMed - calMed, 100*(inMed - calMed)/max(totGap, 1e-6));
end

save('final_two_checks.mat', 'd_cls', 't_cal', 's_cal', 'tFgGrid', 'medTr');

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