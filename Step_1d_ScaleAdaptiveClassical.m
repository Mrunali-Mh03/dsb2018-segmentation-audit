%% Step 1d: Scale-Adaptive Classical Baseline (Cached Sweep + r_est Validation)
clear; clc; rng(42);
imformats('factory');

dataDir = '/tmp/stage1_train';
load('dsb_splits.mat', 'fluoTrain', 'fluoTest', 'histoTest');

%% 1. Precompute D, bw, r_est, gt ONCE per fluoTrain image (memory-safe types)
nTr = numel(fluoTrain);
cache = cell(nTr, 1);
r_est_all = zeros(nTr, 1);
r_gt_all  = zeros(nTr, 1);

fprintf('Precomputing D, bw, r_est for %d fluoTrain images...\n', nTr);
tic;
for i = 1:nTr
    [D, bw, r_est] = classical_presegment(dataDir, fluoTrain{i}, false);
    gtL = load_gt_label(dataDir, fluoTrain{i});
    props = regionprops(gtL, 'Area');
    if isempty(props)
        r_gt = NaN;
    else
        r_gt = median(sqrt([props.Area] / pi));
    end
    r_est_all(i) = r_est;
    r_gt_all(i)  = r_gt;
    cache{i} = struct('D', single(D), 'bw', bw, 'r_est', r_est, 'gt', uint16(gtL));
end
fprintf('Precompute done in %.1f s\n', toc);

%% 2. Validate r_est vs r_gt on fluoTrain
validR = ~isnan(r_gt_all) & (r_gt_all > 0);
ratio = r_est_all(validR) ./ r_gt_all(validR);
rhoR = corr(r_est_all(validR), r_gt_all(validR), 'Type', 'Spearman');
fprintf('\n--- r_est Validation (fluoTrain, n=%d) ---\n', sum(validR));
fprintf('Median r_est/r_gt = %.2f [IQR %.2f, %.2f] | Spearman rho = %+.3f\n', ...
    median(ratio), quantile(ratio,0.25), quantile(ratio,0.75), rhoR);

figR = figure('Visible', 'off', 'Position', [100 100 600 500]);
scatter(r_gt_all(validR), r_est_all(validR), 22, 'filled', 'MarkerFaceAlpha', 0.6);
hold on;
mx = max([r_gt_all(validR); r_est_all(validR)]);
plot([0 mx], [0 mx], '--r', 'LineWidth', 1.4);
xlabel('Ground-truth median radius r_{gt} (px)');
ylabel('Estimated radius r_{est} (px)');
title(sprintf('Scale Estimator Check (\\rho = %+.3f, median ratio = %.2f)', rhoR, median(ratio)));
grid on;
exportgraphics(figR, 'r_est_validation.png', 'Resolution', 150);
close(figR);
fprintf('Saved r_est_validation.png\n');

%% 3. Fast sweep of h_rel over cached D and bw
hRelGrid = [0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.50];
medMapTrain = zeros(size(hRelGrid));

fprintf('\n--- Sweeping h_rel on cached fluoTrain (%d images) ---\n', nTr);
for g = 1:numel(hRelGrid)
    hr = hRelGrid(g);
    mAPs = zeros(nTr, 1);
    for i = 1:nTr
        L = watershed_from_D(cache{i}.D, cache{i}.bw, hr * cache{i}.r_est);
        mAPs(i) = eval_instances(L, double(cache{i}.gt)).mAP;
    end
    medMapTrain(g) = median(mAPs);
    fprintf('  h_rel = %.2f -> fluoTrain median mAP = %.3f\n', hr, medMapTrain(g));
end

[bestTrainMap, bestIdx] = max(medMapTrain);
bestHRel = hRelGrid(bestIdx);
fprintf('Best h_rel* = %.2f (fluoTrain median mAP = %.3f)\n', bestHRel, bestTrainMap);

figS = figure('Visible', 'off', 'Position', [100 100 650 400]);
plot(hRelGrid, medMapTrain, '-o', 'LineWidth', 1.8, 'MarkerFaceColor', 'b');
hold on; xline(bestHRel, '--r', sprintf('h_{rel}* = %.2f', bestHRel));
xlabel('Relative imhmin parameter (h_{rel} \times r_{est})');
ylabel('Median mAP (fluoTrain)');
title('Scale-Adaptive Classical Sensitivity'); grid on;
exportgraphics(figS, 'h_rel_sweep.png', 'Resolution', 150);
close(figS);
fprintf('Saved h_rel_sweep.png\n');

clear cache; % free memory before test evaluation

%% 4. Re-evaluate Naive (d=15, h=0.75) & Adaptive (h_rel*) with NEW coverage metrics
fprintf('\n--- Test Set (NEW Coverage Merge/Split Criteria) ---\n');
nv_F_raw = eval_arm_naive(fluoTest,  dataDir, false, 0.75);
ad_F_raw = eval_arm_adaptive(fluoTest,  dataDir, false, bestHRel);
nv_H_raw = eval_arm_naive(histoTest, dataDir, false, 0.75);
ad_H_raw = eval_arm_adaptive(histoTest, dataDir, false, bestHRel);
nv_H_inv = eval_arm_naive(histoTest, dataDir, true,  0.75);
ad_H_inv = eval_arm_adaptive(histoTest, dataDir, true,  bestHRel);

print_summary('Naive (d=15, h=0.75) | Fluo Raw',    nv_F_raw);
print_summary(sprintf('Adapt (h_rel=%.2f)  | Fluo Raw', bestHRel),  ad_F_raw);
print_summary('Naive (d=15, h=0.75) | Histo Raw',   nv_H_raw);
print_summary(sprintf('Adapt (h_rel=%.2f)  | Histo Raw', bestHRel), ad_H_raw);
print_summary('Naive (d=15, h=0.75) | Histo Inv',   nv_H_inv);
print_summary(sprintf('Adapt (h_rel=%.2f)  | Histo Inv', bestHRel), ad_H_inv);

fprintf('\nFluo Test failures (mAP < 0.10): Naive=%d/109 -> Adaptive=%d/109\n', ...
    sum(nv_F_raw.mAP < 0.10), sum(ad_F_raw.mAP < 0.10));

save('classical_adaptive.mat', 'bestHRel', 'hRelGrid', 'medMapTrain', ...
    'nv_F_raw', 'ad_F_raw', 'nv_H_raw', 'ad_H_raw', 'nv_H_inv', 'ad_H_inv', ...
    'r_est_all', 'r_gt_all');

%% Local helpers
function [D, bw, r_est] = classical_presegment(dataDir, imgID, doInvert)
    imgFile = dir(fullfile(dataDir, imgID, 'images', '*.png'));
    I = imread(fullfile(dataDir, imgID, 'images', imgFile(1).name));
    if size(I, 3) == 4, I = I(:, :, 1:3); end
    if size(I, 3) == 3, I = rgb2gray(I); end
    I = im2single(I);
    if doInvert, I = imcomplement(I); end

    bw0 = imbinarize(I, 'global');
    bw0 = bwareaopen(imfill(bw0, 'holes'), 20);
    props = regionprops(bw0, 'Area');
    if isempty(props)
        r_est = 7;
    else
        r_est = median(sqrt([props.Area] / pi), 'omitnan');
        if isnan(r_est) || r_est < 3, r_est = 7; end
    end

    diskR = min(max(round(3 * r_est), 5), 60);
    bg = imopen(I, strel('disk', diskR));
    Icorr = mat2gray(max(I - bg, 0));
    bw = imbinarize(Icorr, 'global');
    bw = imfill(bw, 'holes');
    bw = bwareaopen(bw, 20);
    D = -bwdist(~bw);
end

function L = watershed_from_D(D, bw, h_abs)
    L = watershed(imhmin(D, h_abs));
    L(~bw) = 0;
    L = double(bwlabel(L > 0));
end

function statsTbl = eval_arm_adaptive(idList, dataDir, doInvert, h_rel)
    n = numel(idList);
    mAP = zeros(n,1); dice = zeros(n,1); merges = zeros(n,1); splits = zeros(n,1);
    for i = 1:n
        gtL = load_gt_label(dataDir, idList{i});
        [D, bw, r_est] = classical_presegment(dataDir, idList{i}, doInvert);
        prL = watershed_from_D(D, bw, h_rel * r_est);
        s = eval_instances(prL, gtL);
        mAP(i) = s.mAP; dice(i) = s.dice; merges(i) = s.merges; splits(i) = s.splits;
    end
    statsTbl = table(mAP, dice, merges, splits);
end

function statsTbl = eval_arm_naive(idList, dataDir, doInvert, h)
    n = numel(idList);
    mAP = zeros(n,1); dice = zeros(n,1); merges = zeros(n,1); splits = zeros(n,1);
    for i = 1:n
        gtL = load_gt_label(dataDir, idList{i});
        imgFile = dir(fullfile(dataDir, idList{i}, 'images', '*.png'));
        I = imread(fullfile(dataDir, idList{i}, 'images', imgFile(1).name));
        if size(I, 3) == 4, I = I(:, :, 1:3); end
        if size(I, 3) == 3, I = rgb2gray(I); end
        I = im2single(I);
        if doInvert, I = imcomplement(I); end
        bg = imopen(I, strel('disk', 15));
        Icorr = mat2gray(max(I - bg, 0));
        bw = imbinarize(Icorr, 'global');
        bw = imfill(bw, 'holes');
        bw = bwareaopen(bw, 20);
        D = -bwdist(~bw);
        prL = watershed_from_D(D, bw, h);
        s = eval_instances(prL, gtL);
        mAP(i) = s.mAP; dice(i) = s.dice; merges(i) = s.merges; splits(i) = s.splits;
    end
    statsTbl = table(mAP, dice, merges, splits);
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

function print_summary(label, T)
    fprintf('%-30s | mAP=%.3f [%.3f, %.3f] | Dice=%.3f | Merges=%d | Splits=%d\n', ...
        label, median(T.mAP), quantile(T.mAP,0.25), quantile(T.mAP,0.75), ...
        median(T.dice), sum(T.merges), sum(T.splits));
end