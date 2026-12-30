%% Step 3g: Leakage-Free t_fg Tuning on fluoTrain -> Single Eval on fluoTest
clear; clc;
imformats('factory');

dataDir = '/tmp/stage1_train';
patchSize = [128 128];
stride = patchSize(1) / 2;

load('dsb_splits.mat', 'fluoTrain', 'fluoTest');
load('unet_3class_models.mat', 'net_F437', 'net_F80', 'net_H78', 'bestHRel');

tFgGrid = [0.50 0.60 0.70 0.80 0.85 0.90 0.95 0.97 0.98];

% Preload GT labels once (uint16)
nTr = numel(fluoTrain); nTe = numel(fluoTest);
gtTr = cell(nTr, 1); for i=1:nTr, gtTr{i} = uint16(load_gt_label(dataDir, fluoTrain{i})); end
gtTe = cell(nTe, 1); for i=1:nTe, gtTe{i} = uint16(load_gt_label(dataDir, fluoTest{i}));  end

models = {'F437', net_F437; 'F80', net_F80; 'H78', net_H78};
finalResults = struct();

for m = 1:size(models, 1)
    name = models{m, 1}; net = models{m, 2};
    fprintf('\n=== Tuning %s on fluoTrain (%d images) ===\n', name, nTr);

    % 1. Cache fluoTrain predictions & pick t_fg*
    pTr = cache_probs(net, fluoTrain, dataDir, patchSize, stride);
    medTr = zeros(size(tFgGrid));
    for g = 1:numel(tFgGrid)
        s = eval_from_cache(pTr, gtTr, tFgGrid(g), bestHRel);
        medTr(g) = median(s.mAP);
        fprintf('  [TRAIN] t_fg=%.2f -> med mAP=%.3f | Dice=%.3f\n', ...
            tFgGrid(g), medTr(g), median(s.dice));
    end
    [~, bestIdx] = max(medTr);
    bestTFg = tFgGrid(bestIdx);
    fprintf('>> Selected %s t_fg* = %.2f (train med mAP = %.3f)\n', name, bestTFg, medTr(bestIdx));
    clear pTr;

    % 2. Single locked-in evaluation on fluoTest (report both fixed 0.50 and tuned t_fg*)
    pTe = cache_probs(net, fluoTest, dataDir, patchSize, stride);
    te_fixed = eval_from_cache(pTe, gtTe, 0.50,    bestHRel);
    te_tuned = eval_from_cache(pTe, gtTe, bestTFg, bestHRel);
    clear pTe;

    fprintf('  [TEST fixed 0.50]   %-5s -> mAP=%.3f [%.3f, %.3f] | Dice=%.3f | M=%d | S=%d\n', ...
        name, median(te_fixed.mAP), quantile(te_fixed.mAP,0.25), quantile(te_fixed.mAP,0.75), ...
        median(te_fixed.dice), sum(te_fixed.merges), sum(te_fixed.splits));
    fprintf('  [TEST tuned %.2f]   %-5s -> mAP=%.3f [%.3f, %.3f] | Dice=%.3f | M=%d | S=%d\n', ...
        bestTFg, name, median(te_tuned.mAP), quantile(te_tuned.mAP,0.25), quantile(te_tuned.mAP,0.75), ...
        median(te_tuned.dice), sum(te_tuned.merges), sum(te_tuned.splits));

    finalResults.(name) = struct('bestTFg', bestTFg, 'trainMed', medTr, ...
        'te_fixed', te_fixed, 'te_tuned', te_tuned);
end

save('unet_3class_tuned_fluoTest.mat', 'finalResults', 'tFgGrid');
fprintf('\nSaved unet_3class_tuned_fluoTest.mat\n');

function probCache = cache_probs(net, idList, dataDir, pSz, stride)
    n = numel(idList); probCache = cell(n, 1);
    for i = 1:n
        imgFile = dir(fullfile(dataDir, idList{i}, 'images', '*.png'));
        I = imread(fullfile(dataDir, idList{i}, 'images', imgFile(1).name));
        if size(I,3) == 4, I = I(:,:,1:3); end
        if size(I,3) == 3, I = rgb2gray(I); end
        I = mat2gray(im2single(I));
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

function gtL = load_gt_label(dataDir, imgID)
    mFiles = dir(fullfile(dataDir, imgID, 'masks', '*.png'));
    firstM = imread(fullfile(dataDir, imgID, 'masks', mFiles(1).name));
    gtL = zeros(size(firstM), 'double');
    for k = 1:numel(mFiles)
        mk = imread(fullfile(dataDir, imgID, 'masks', mFiles(k).name)) > 0;
        gtL(mk & (gtL == 0)) = k;
    end
end