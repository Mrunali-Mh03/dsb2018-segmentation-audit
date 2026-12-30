%% Step 3i (Part 2): Extend F437 -> Histo Target-Calibrated Grid past 0.95
% Grid-selection rule:
%   Each threshold is selected by sweeping a grid extended until the
%   optimum is interior. All main-matrix arms had interior optima on their
%   first grid (F437-fluo: 0.95, F80-fluo: 0.90, H78-fluo: 0.70,
%   H78-histo: 0.85). Only this supplementary cross-domain calibration
%   needed extension past 0.95.
clear; clc;
imformats('factory');

dataDir   = '/tmp/stage1_train';
patchSize = [128 128];
stride    = patchSize(1) / 2;

load('dsb_splits.mat', 'histoTrain', 'histoTest');
load('unet_3class_models.mat', 'net_F437', 'bestHRel');
load('final_source_tuned_2x2.mat', 's_H78_H', 's_F437_H');

tFgGrid = [0.90 0.95 0.97 0.98 0.99 0.995];

fprintf('=== Extended Target-Calibrated Sweep: F437 on histoTrain (%d images, inverted) ===\n', numel(histoTrain));
gtHTr = preload_gt(dataDir, histoTrain);
pHTr  = cache_probs(net_F437, histoTrain, dataDir, patchSize, stride, true);

medTr = zeros(size(tFgGrid));
for g = 1:numel(tFgGrid)
    s = eval_from_cache(pHTr, gtHTr, tFgGrid(g), bestHRel);
    medTr(g) = median(s.mAP);
    fprintf('  [histoTrain] t_fg=%.3f -> med mAP=%.3f | Dice=%.3f | M=%d | S=%d\n', ...
        tFgGrid(g), medTr(g), median(s.dice), sum(s.merges), sum(s.splits));
end
[~, bestIdx] = max(medTr);
t_cal = tFgGrid(bestIdx);
clear pHTr gtHTr;

if bestIdx == numel(tFgGrid)
    fprintf('WARNING: optimum still on upper grid edge (t_fg=%.3f)!\n', t_cal);
end

gtHTe = preload_gt(dataDir, histoTest);
pHTe  = cache_probs(net_F437, histoTest, dataDir, patchSize, stride, true);
s_cal = eval_from_cache(pHTe, gtHTe, t_cal, bestHRel);
clear pHTe gtHTe;

srcMed = median(s_F437_H.mAP);
calMed = median(s_cal.mAP);
inMed  = median(s_H78_H.mAP);
totGap = inMed - srcMed;

fprintf('\n--- F437 -> Histo Gap Decomposition (Extended Grid) ---\n');
fprintf('Source-tuned      (t=0.950, inductive) : %.3f\n', srcMed);
fprintf('Target-calibrated (t=%.3f, histoTrain): %.3f [%.3f, %.3f] | Dice=%.3f\n', ...
    t_cal, calMed, quantile(s_cal.mAP,0.25), quantile(s_cal.mAP,0.75), median(s_cal.dice));
fprintf('H78 in-domain     (t=0.850, ceiling)   : %.3f\n', inMed);

d_thr = s_cal.mAP(:) - s_F437_H.mAP(:);
fprintf('Paired (target-cal - source-tuned) on histoTest: med=%+.3f | better on %.1f%% | p=%.4f\n', ...
    median(d_thr), 100*mean(d_thr > 0), signrank(s_cal.mAP, s_F437_H.mAP));

if calMed > inMed
    fprintf('NOTE: target-calibrated F437 (%.3f) exceeds H78 in-domain (%.3f).\n', calMed, inMed);
    fprintf('Threshold mismatch accounts for the entire gap; no representation penalty.\n');
elseif calMed < srcMed
    fprintf('NOTE: target-calibrated (%.3f) underperforms source-tuned (%.3f) on test.\n', calMed, srcMed);
    fprintf('Threshold calibration on %d images did not generalise; decomposition not reported.\n', numel(histoTrain));
else
    fprintf('Total gap: %.3f | Threshold mismatch: %+.3f (%.1f%%) | Representation mismatch: %+.3f (%.1f%%)\n', ...
        totGap, calMed - srcMed, 100*(calMed - srcMed)/max(totGap, 1e-6), ...
        inMed - calMed, 100*(inMed - calMed)/max(totGap, 1e-6));
end

save('final_f437_histo_ext.mat', 'tFgGrid', 'medTr', 't_cal', 's_cal', 'd_thr');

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