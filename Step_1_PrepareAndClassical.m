%% Step 1: Modality Split + Classical Otsu/Watershed Baseline (Symmetric 2x2)
clear; clc; rng(42);
imformats('factory');
dataDir = '/tmp/stage1_train';
d = dir(dataDir);
ids = {d([d.isdir] & ~startsWith({d.name}, '.')).name};
fprintf('Found %d folders in stage1_train.\n', numel(ids));

% Modality classifier:
%   - Fluorescence: dark background (low median intensity)
%   - Histology (H&E): bright background, colored stain
%   - Brightfield: bright background, near-zero color sat (excluded)
n = numel(ids);
modality = strings(n, 1);
for i = 1:n
    imgDir = fullfile(dataDir, ids{i}, 'images');
    imgFile = dir(fullfile(imgDir, '*.png'));
    I = read_png_fast(fullfile(imgDir, imgFile(1).name));
    if size(I, 3) == 4, I = I(:, :, 1:3); end
    if size(I, 3) == 1
        medV = median(im2single(I), 'all');
        meanS = 0;
    else
        hsv = rgb2hsv(I);
        medV = median(hsv(:,:,3), 'all');
        meanS = mean(hsv(:,:,2), 'all');
    end
    if medV < 0.45
        modality(i) = "fluo";
    elseif meanS > 0.08
        modality(i) = "histo";
    else
        modality(i) = "brightfield";
    end
end
fprintf('Detected -> Fluo: %d | Histo: %d | Brightfield: %d\n', ...
    sum(modality=="fluo"), sum(modality=="histo"), sum(modality=="brightfield"));

% Fixed splits (seed 42)
fluoIDs  = ids(modality == "fluo");
histoIDs = ids(modality == "histo");

pF = randperm(numel(fluoIDs));
nF_test = round(0.20 * numel(fluoIDs));
fluoTest  = fluoIDs(pF(1:nF_test));
fluoTrain = fluoIDs(pF(nF_test+1:end));
fluoTrain80 = fluoTrain(1:min(80, numel(fluoTrain)));

pH = randperm(numel(histoIDs));
nH_test = min(28, round(0.26 * numel(histoIDs)));
histoTest  = histoIDs(pH(1:nH_test));
histoTrain = histoIDs(pH(nH_test+1:end));

save('dsb_splits.mat', 'fluoTrain', 'fluoTrain80', 'fluoTest', 'histoTrain', 'histoTest');
fprintf('Saved dsb_splits.mat -> Fluo(%d/%d, matched=%d) | Histo(%d/%d)\n', ...
    numel(fluoTrain), numel(fluoTest), numel(fluoTrain80), numel(histoTrain), numel(histoTest));

%% Run Classical Baseline (Illumination correction -> Otsu -> Watershed)
fprintf('\n--- Evaluating Classical Baseline ---\n');
res_F_raw = eval_arm(fluoTest,  dataDir, false);
res_H_raw = eval_arm(histoTest, dataDir, false);
res_H_inv = eval_arm(histoTest, dataDir, true);

print_summary('Classical | Fluo (Raw)',       res_F_raw);
print_summary('Classical | Histo (Raw)',      res_H_raw);
print_summary('Classical | Histo (Inverted)', res_H_inv);

%% Local helper functions
function statsTbl = eval_arm(idList, dataDir, doInvert)
    n = numel(idList);
    mAP = zeros(n,1); dice = zeros(n,1); merges = zeros(n,1); splits = zeros(n,1);
    for i = 1:n
        gtL = load_gt_label(dataDir, idList{i});
        prL = classical_seg(dataDir, idList{i}, doInvert);
        s = eval_instances(prL, gtL);
        mAP(i) = s.mAP; dice(i) = s.dice; merges(i) = s.merges; splits(i) = s.splits;
    end
    statsTbl = table(mAP, dice, merges, splits);
end

function L = classical_seg(dataDir, imgID, doInvert)
    imgFile = dir(fullfile(dataDir, imgID, 'images', '*.png'));
    I = read_png_fast(fullfile(dataDir, imgID, 'images', imgFile(1).name));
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
    D = imhmin(D, 1.5);
    L = watershed(D);
    L(~bw) = 0;
    L = double(bwlabel(L > 0));
end

function gtL = load_gt_label(dataDir, imgID)
    mFiles = dir(fullfile(dataDir, imgID, 'masks', '*.png'));
    firstM = read_png_fast(fullfile(dataDir, imgID, 'masks', mFiles(1).name));
    gtL = zeros(size(firstM), 'double');
    for k = 1:numel(mFiles)
        mk = read_png_fast(fullfile(dataDir, imgID, 'masks', mFiles(k).name)) > 0;
        gtL(mk & (gtL == 0)) = k;
    end
end

function print_summary(label, T)
    fprintf('%-30s | mAP=%.3f [%.3f, %.3f] | Dice=%.3f | Merges=%d | Splits=%d\n', ...
        label, median(T.mAP), quantile(T.mAP,0.25), quantile(T.mAP,0.75), ...
        median(T.dice), sum(T.merges), sum(T.splits));
end