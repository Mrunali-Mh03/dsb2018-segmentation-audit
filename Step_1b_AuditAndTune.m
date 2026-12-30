%% Step 1b: Split Assert, Brightfield Audit, Fluo Distribution & imhmin Sweep
clear; clc; rng(42);
imformats('factory');

dataDir = '/tmp/stage1_train';
load('dsb_splits.mat', 'fluoTrain', 'fluoTrain80', 'fluoTest', 'histoTrain', 'histoTest');

%% 1. Re-run classifier + lock counts with assert
d = dir(dataDir);
ids = {d([d.isdir] & ~startsWith({d.name}, '.')).name};
n = numel(ids);
modality = strings(n, 1);
medVs = zeros(n, 1);
meanSs = zeros(n, 1);

for i = 1:n
    imgFile = dir(fullfile(dataDir, ids{i}, 'images', '*.png'));
    I = imread(fullfile(dataDir, ids{i}, 'images', imgFile(1).name));
    if size(I, 3) == 4, I = I(:, :, 1:3); end
    if size(I, 3) == 1
        medVs(i) = median(im2single(I), 'all');
        meanSs(i) = 0;
    else
        hsv = rgb2hsv(I);
        medVs(i) = median(hsv(:,:,3), 'all');
        meanSs(i) = mean(hsv(:,:,2), 'all');
    end
    if medVs(i) < 0.45
        modality(i) = "fluo";
    elseif meanSs(i) > 0.08
        modality(i) = "histo";
    else
        modality(i) = "brightfield";
    end
end

nF = sum(modality=="fluo"); nH = sum(modality=="histo"); nB = sum(modality=="brightfield");
fprintf('Modality counts -> Fluo: %d | Histo: %d | Brightfield: %d\n', nF, nH, nB);
assert(nF == 546 && nH == 105 && nB == 19, ...
    'Modality split shifted! Expected 546/105/19, got %d/%d/%d', nF, nH, nB);

%% 2. Print & montage the 19 Brightfield IDs for visual check
bfIdx = find(modality == "brightfield");
fprintf('\n--- 19 Brightfield IDs (medV, meanS) ---\n');
bfImgs = cell(numel(bfIdx), 1);
for k = 1:numel(bfIdx)
    idx = bfIdx(k);
    fprintf('%2d) %s | medV=%.3f | meanS=%.3f\n', k, ids{idx}, medVs(idx), meanSs(idx));
    imgFile = dir(fullfile(dataDir, ids{idx}, 'images', '*.png'));
    I = imread(fullfile(dataDir, ids{idx}, 'images', imgFile(1).name));
    if size(I,3) == 4, I = I(:,:,1:3); end
    if size(I,3) == 1, I = repmat(I, 1, 1, 3); end
    bfImgs{k} = imresize(im2uint8(I), [160 160]);
end
figBF = figure('Visible', 'off', 'Position', [100 100 1000 800]);
montage(bfImgs, 'Size', [4 5]);
title('19 Brightfield-classified Images (Audit)');
exportgraphics(figBF, 'brightfield_audit.png', 'Resolution', 150);
close(figBF);
fprintf('Saved brightfield_audit.png\n');

%% 3. Fluo Test Distribution: per-image mAP vs Area and vs GT Nucleus Count
nFT = numel(fluoTest);
f_mAP = zeros(nFT, 1); f_area = zeros(nFT, 1); f_nGT = zeros(nFT, 1);
for i = 1:nFT
    gtL = load_gt_label(dataDir, fluoTest{i});
    prL = classical_seg(dataDir, fluoTest{i}, false, 1.5); % current untuned h=1.5
    s = eval_instances(prL, gtL);
    f_mAP(i) = s.mAP;
    f_area(i) = numel(gtL);
    f_nGT(i) = s.nGT;
end

figF = figure('Visible', 'off', 'Position', [100 100 1100 420]);
subplot(1,3,1);
histogram(f_mAP, 15); xlabel('mAP (Fluo Test, h=1.5)'); ylabel('Count');
title(sprintf('Fluo mAP (median=%.3f)', median(f_mAP)));
subplot(1,3,2);
scatter(f_area / 1e5, f_mAP, 28, 'filled', 'MarkerFaceAlpha', 0.7);
xlabel('Image Area (\times 10^5 px)'); ylabel('mAP'); title('mAP vs Image Size');
subplot(1,3,3);
scatter(f_nGT, f_mAP, 28, 'filled', 'MarkerFaceAlpha', 0.7);
xlabel('GT Nucleus Count'); ylabel('mAP'); title('mAP vs Density');
exportgraphics(figF, 'fluo_bimodal_audit.png', 'Resolution', 150);
close(figF);
fprintf('Saved fluo_bimodal_audit.png\n');
fprintf('Fluo Test mAP < 0.10: %d / %d images\n', sum(f_mAP < 0.10), nFT);

%% 4. Leakage-free imhmin sweep on fluoTrain (437 images)
hGrid = [0.25 0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0 3.5];
medMapTrain = zeros(size(hGrid));
fprintf('\n--- Sweeping imhmin on fluoTrain (%d images) ---\n', numel(fluoTrain));
for g = 1:numel(hGrid)
    h = hGrid(g);
    mAPs = zeros(numel(fluoTrain), 1);
    for i = 1:numel(fluoTrain)
        gtL = load_gt_label(dataDir, fluoTrain{i});
        prL = classical_seg(dataDir, fluoTrain{i}, false, h);
        s = eval_instances(prL, gtL);
        mAPs(i) = s.mAP;
    end
    medMapTrain(g) = median(mAPs);
    fprintf('  h = %.2f -> fluoTrain median mAP = %.3f\n', h, medMapTrain(g));
end

[bestTrainMap, bestIdx] = max(medMapTrain);
bestH = hGrid(bestIdx);
fprintf('Best h* = %.2f (fluoTrain median mAP = %.3f)\n', bestH, bestTrainMap);

figS = figure('Visible', 'off', 'Position', [100 100 650 400]);
plot(hGrid, medMapTrain, '-o', 'LineWidth', 1.8, 'MarkerFaceColor', 'b');
hold on; xline(bestH, '--r', sprintf('h* = %.2f', bestH));
xlabel('imhmin parameter h'); ylabel('Median mAP (fluoTrain)');
title('Classical Baseline Parameter Sensitivity'); grid on;
exportgraphics(figS, 'imhmin_sweep.png', 'Resolution', 150);
close(figS);
fprintf('Saved imhmin_sweep.png\n');

%% 5. Re-evaluate all test arms with fixed h*
fprintf('\n--- Test Set Evaluation with Tuned h* = %.2f ---\n', bestH);
res_F_raw = eval_arm(fluoTest,  dataDir, false, bestH);
res_H_raw = eval_arm(histoTest, dataDir, false, bestH);
res_H_inv = eval_arm(histoTest, dataDir, true,  bestH);

print_summary(sprintf('Classical(h=%.2f) | Fluo Raw', bestH),   res_F_raw);
print_summary(sprintf('Classical(h=%.2f) | Histo Raw', bestH),  res_H_raw);
print_summary(sprintf('Classical(h=%.2f) | Histo Inv', bestH),  res_H_inv);

save('classical_tuned.mat', 'bestH', 'hGrid', 'medMapTrain', ...
    'res_F_raw', 'res_H_raw', 'res_H_inv');

%% Local helpers
function statsTbl = eval_arm(idList, dataDir, doInvert, h)
    n = numel(idList);
    mAP = zeros(n,1); dice = zeros(n,1); merges = zeros(n,1); splits = zeros(n,1);
    for i = 1:n
        gtL = load_gt_label(dataDir, idList{i});
        prL = classical_seg(dataDir, idList{i}, doInvert, h);
        s = eval_instances(prL, gtL);
        mAP(i) = s.mAP; dice(i) = s.dice; merges(i) = s.merges; splits(i) = s.splits;
    end
    statsTbl = table(mAP, dice, merges, splits);
end

function L = classical_seg(dataDir, imgID, doInvert, h)
    imgFile = dir(fullfile(dataDir, imgID, 'images', '*.png'));
    I = imread(fullfile(dataDir, imgID, 'images', imgFile(1).name));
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
    D = imhmin(D, h);
    L = watershed(D);
    L(~bw) = 0;
    L = double(bwlabel(L > 0));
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