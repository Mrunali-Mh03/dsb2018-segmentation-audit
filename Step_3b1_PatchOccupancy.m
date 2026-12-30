%% Step 3b (Part 1): Patch Occupancy, Class Weights & Nuclei/Patch
clear; clc; rng(42);
imformats('factory');

dataDir = '/tmp/stage1_train';
patchSize = [128 128];
load('dsb_splits.mat', 'fluoTrain', 'fluoTrain80', 'histoTrain');

fprintf('Extracting patches from %s (expect several minutes for ~18k mask reads)...\n', dataDir);
tic;
[~, Y_F437] = build_patch_dataset(dataDir, fluoTrain,   patchSize, false, 4);
[~, Y_F80]  = build_patch_dataset(dataDir, fluoTrain80, patchSize, false, 10);
[~, Y_H78]  = build_patch_dataset(dataDir, histoTrain,  patchSize, true,  10);
fprintf('Patch extraction finished in %.1f s\n\n', toc);

fprintf('--- Patch Occupancy, Class Weights & Instance Density ---\n');
for nm = {'F437','F80','H78'}
    Y = eval(['Y_' nm{1}]);
    nPatch = size(Y, 3);

    fgFrac = squeeze(sum(Y > 0, [1 2])) / (patchSize(1) * patchSize(2));
    hasNuc = fgFrac > 0;

    nObj = zeros(nPatch, 1);
    for k = 1:nPatch
        nObj(k) = max(bwlabel(Y(:,:,k) == 1), [], 'all');
    end

    counts = [nnz(Y==0), nnz(Y==1), nnz(Y==2)];
    freqs  = counts / max(sum(counts), 1);
    w = min(1 ./ max(freqs, 1e-4), 10);
    w = w / mean(w);

    fprintf('%-5s | patches=%4d | with fg: %5.1f%% | med fg: %.4f | fg<1%%: %5.1f%% | w=[%.2f, %.2f, %.2f]\n', ...
        nm{1}, nPatch, 100*mean(hasNuc), median(fgFrac), 100*mean(fgFrac < 0.01), w(1), w(2), w(3));
    fprintf('      median nuclei/patch: %.1f | patches with 0 interior objects: %.1f%%\n', ...
        median(nObj), 100*mean(nObj == 0));
end

function [X, Y] = build_patch_dataset(dataDir, idList, pSz, doInvert, cropsPerImg)
n = numel(idList); total = n * cropsPerImg;
X = zeros([pSz 1 total], 'single');
Y = zeros([pSz total], 'uint8');
idx = 0;
se = strel('disk', 1);
for i = 1:n
    imgFile = dir(fullfile(dataDir, idList{i}, 'images', '*.png'));
    I = imread(fullfile(dataDir, idList{i}, 'images', imgFile(1).name));
    if size(I,3) == 4, I = I(:,:,1:3); end
    if size(I,3) == 3, I = rgb2gray(I); end
    I = im2single(I); if doInvert, I = imcomplement(I); end
    I = mat2gray(I);

    gtL = load_gt_label(dataDir, idList{i});
    bnd = false(size(gtL));
    lblIDs = unique(gtL); lblIDs(lblIDs == 0) = [];
    for k = 1:numel(lblIDs)
        mk = (gtL == lblIDs(k));
        bnd = bnd | (mk & ~imerode(mk, se));
    end
    lbl = zeros(size(gtL), 'uint8');
    lbl(gtL > 0) = 1;
    lbl(bnd)     = 2;

    [H, W] = size(I);
    padH = max(0, pSz(1) - H); padW = max(0, pSz(2) - W);
    if padH > 0 || padW > 0
        I   = padarray(I,   [padH padW], 'symmetric', 'post');
        lbl = padarray(lbl, [padH padW], 'symmetric', 'post');
        [H, W] = size(I);
    end
    for c = 1:cropsPerImg
        r0 = randi([1, H - pSz(1) + 1]);
        c0 = randi([1, W - pSz(2) + 1]);
        idx = idx + 1;
        X(:,:,1,idx) = I(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1);
        Y(:,:,idx)   = lbl(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1);
    end
end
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