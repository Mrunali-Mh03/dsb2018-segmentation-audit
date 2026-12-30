%% Step 3b (Part 2): Seed Survival Check (matches eval_patch_unet line-for-line)
clear; clc;
imformats('factory');

dataDir = '/tmp/stage1_train';
patchSize = [128 128];
stride = patchSize(1) / 2;

whos('-file', 'unet_3class_models.mat');
load('dsb_splits.mat', 'fluoTest');
load('unet_3class_models.mat', 'net_F437', 'net_H78');

fprintf('\n--- Seed Survival on Fluo Test (first 10 images) ---\n');
fprintf('%-10s | %5s | %14s | %14s\n', 'Image', 'nGT', 'F437 (seed/fg)', 'H78 (seed/fg)');
for i = 1:min(10, numel(fluoTest))
    gtL = load_gt_label(dataDir, fluoTest{i});
    nGT = numel(unique(gtL)) - 1;

    imgFile = dir(fullfile(dataDir, fluoTest{i}, 'images', '*.png'));
    I = imread(fullfile(dataDir, fluoTest{i}, 'images', imgFile(1).name));
    if size(I,3) == 4, I = I(:,:,1:3); end
    if size(I,3) == 3, I = rgb2gray(I); end
    I = mat2gray(im2single(I));

    [sF, fF] = count_seeds(net_F437, I, patchSize, stride);
    [sH, fH] = count_seeds(net_H78,  I, patchSize, stride);

    fprintf('%-10s | %5d | %6d / %-5d | %6d / %-5d\n', ...
        fluoTest{i}(1:8), nGT, sF, fF, sH, fH);
end

function [nSeed, nFg] = count_seeds(net, I, pSz, stride)
[H, W] = size(I);
padH = max(0, pSz(1) - H); padW = max(0, pSz(2) - W);
Ipad = padarray(I, [padH padW], 'symmetric', 'post');
[Hp, Wp] = size(Ipad);
probSum = zeros(Hp, Wp, 3, 'single');
cntMap  = zeros(Hp, Wp, 'single');
rStarts = unique([1:stride:(Hp - pSz(1) + 1), Hp - pSz(1) + 1]);
cStarts = unique([1:stride:(Wp - pSz(2) + 1), Wp - pSz(2) + 1]);
for r0 = rStarts
    for c0 = cStarts
        sc = predict(net, Ipad(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1));
        probSum(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1, :) = ...
            probSum(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1, :) + sc;
        cntMap(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1) = ...
            cntMap(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1) + 1;
    end
end
probs = probSum(1:H, 1:W, :) ./ max(cntMap(1:H, 1:W), 1);
probInt = probs(:,:,2);
probBnd = probs(:,:,3);
fg = bwareaopen(imfill((probInt + probBnd) >= 0.5, 'holes'), 20);
seeds = bwareaopen((probInt >= 0.5) & (probBnd < 0.4) & fg, 10);
nSeed = max(bwlabel(seeds), [], 'all');
nFg   = max(bwlabel(fg),    [], 'all');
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