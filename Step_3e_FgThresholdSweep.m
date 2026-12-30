%% Step 3e: Sweep F437 Foreground Threshold (t_fg) on Cached Probabilities
% Keeps Step 3 decoding unchanged:
%   seeds = (probInt >= 0.5) & (probBnd < 0.4) & fg
%   watershed(imhmin(-bwdist(~seeds), bestHRel * r_est))
clear; clc;
imformats('factory');

dataDir = '/tmp/stage1_train';
patchSize = [128 128];
stride = patchSize(1) / 2;

load('dsb_splits.mat', 'fluoTest');
load('unet_3class_models.mat', 'net_F437', 'bestHRel');

n = numel(fluoTest);
tFgGrid = [0.30 0.40 0.50 0.60 0.70];

%% 1. Run F437 sliding-window inference ONCE per image and cache probs
fprintf('Running F437 inference once for %d fluoTest images...\n', n);
tic;
probCache = cell(n, 1);
gtCache   = cell(n, 1);
for i = 1:n
    gtCache{i} = uint16(load_gt_label(dataDir, fluoTest{i}));
    imgFile = dir(fullfile(dataDir, fluoTest{i}, 'images', '*.png'));
    I = imread(fullfile(dataDir, fluoTest{i}, 'images', imgFile(1).name));
    if size(I,3) == 4, I = I(:,:,1:3); end
    if size(I,3) == 3, I = rgb2gray(I); end
    I = mat2gray(im2single(I));

    [H, W] = size(I);
    padH = max(0, patchSize(1) - H); padW = max(0, patchSize(2) - W);
    Ipad = padarray(I, [padH padW], 'symmetric', 'post');
    [Hp, Wp] = size(Ipad);

    probSum = zeros(Hp, Wp, 3, 'single');
    cntMap  = zeros(Hp, Wp, 'single');
    rStarts = unique([1:stride:(Hp - patchSize(1) + 1), Hp - patchSize(1) + 1]);
    cStarts = unique([1:stride:(Wp - patchSize(2) + 1), Wp - patchSize(2) + 1]);

    for r0 = rStarts
        for c0 = cStarts
            sc = predict(net_F437, Ipad(r0:r0+patchSize(1)-1, c0:c0+patchSize(2)-1));
            probSum(r0:r0+patchSize(1)-1, c0:c0+patchSize(2)-1, :) = ...
                probSum(r0:r0+patchSize(1)-1, c0:c0+patchSize(2)-1, :) + sc;
            cntMap(r0:r0+patchSize(1)-1, c0:c0+patchSize(2)-1) = ...
                cntMap(r0:r0+patchSize(1)-1, c0:c0+patchSize(2)-1) + 1;
        end
    end
    probCache{i} = probSum(1:H, 1:W, :) ./ max(cntMap(1:H, 1:W), 1);
end
fprintf('Inference cached in %.1f s\n\n', toc);

%% 2. Sweep foreground threshold t_fg over cached probabilities
fprintf('--- F437 -> Fluo Foreground Threshold Sweep (imhmin, h_rel = %.2f) ---\n', bestHRel);
fprintf('%-6s | %-20s | %-6s | %-6s | %-6s\n', 't_fg', 'Median mAP [IQR]', 'Dice', 'Merges', 'Splits');
fprintf('%s\n', repmat('-', 1, 56));

for g = 1:numel(tFgGrid)
    t_fg = tFgGrid(g);
    mAP = zeros(n,1); dice = zeros(n,1); merges = zeros(n,1); splits = zeros(n,1);
    for i = 1:n
        probs   = probCache{i};
        probInt = probs(:,:,2);
        probBnd = probs(:,:,3);

        fg = (probInt + probBnd) >= t_fg;
        fg = imfill(fg, 'holes');
        fg = bwareaopen(fg, 20);

        seeds = (probInt >= 0.5) & (probBnd < 0.4) & fg;
        seeds = bwareaopen(seeds, 10);

        if any(seeds(:))
            D = -bwdist(~seeds);
            props = regionprops(seeds, 'Area');
            r_est = median(sqrt([props.Area] / pi), 'omitnan');
            if isnan(r_est) || r_est < 3, r_est = 7; end
            D = imhmin(D, bestHRel * r_est);
            L = watershed(D);
            L(~fg) = 0;
            prL = double(bwlabel(L > 0));
        else
            prL = double(bwlabel(fg));
        end

        s = eval_instances(prL, double(gtCache{i}));
        mAP(i) = s.mAP; dice(i) = s.dice; merges(i) = s.merges; splits(i) = s.splits;
    end
    fprintf('%.2f   | %.3f [%.3f, %.3f] | %.3f  | %6d | %6d\n', ...
        t_fg, median(mAP), quantile(mAP,0.25), quantile(mAP,0.75), ...
        median(dice), sum(merges), sum(splits));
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