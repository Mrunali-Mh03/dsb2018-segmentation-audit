%% Step 1c: Diagnose 3 Borderline Histo/BF Images & 33 Fluo Failure Cases
clear; clc;
imformats('factory');

dataDir = '/tmp/stage1_train';
load('dsb_splits.mat', 'fluoTest');
load('classical_tuned.mat', 'bestH'); % 0.75

%% 1. Side-by-side view of the 3 borderline images (meanS = 0.057 - 0.073)
borderIDs = { ...
    '1d02c4b5921e916b9ddfb2f741fd6cf8d0e571ad51eb20e021c826b5fb87350e', ... % #5  meanS=0.073
    '92f31f591929a30e4309ab75185c96ff4314ce0a7ead2ed2c2171897ad1da0c7', ... % #17 meanS=0.062
    'f4b7c24baf69b8752c49d0eb5db4b7b5e1524945d48e54925bff401d5658045d'  ... % #19 meanS=0.057
    };
figB = figure('Visible', 'off', 'Position', [100 100 1200 400]);
for k = 1:3
    imgFile = dir(fullfile(dataDir, borderIDs{k}, 'images', '*.png'));
    I = imread(fullfile(dataDir, borderIDs{k}, 'images', imgFile(1).name));
    if size(I, 3) == 4, I = I(:, :, 1:3); end
    subplot(1, 3, k);
    imshow(I);
    title(sprintf('%s...', borderIDs{k}(1:8)));
end
exportgraphics(figB, 'borderline_3_audit.png', 'Resolution', 150);
close(figB);
fprintf('Saved borderline_3_audit.png\n\n');

%% 2. Characterize Fluo Test images: Failures (mAP < 0.10) vs Rest
n = numel(fluoTest);
mAP = zeros(n,1); dice = zeros(n,1);
imgArea = zeros(n,1); nGT = zeros(n,1); meanNucArea = zeros(n,1);
fgFrac = zeros(n,1); medInt = zeros(n,1); p99_p10 = zeros(n,1);

for i = 1:n
    imgFile = dir(fullfile(dataDir, fluoTest{i}, 'images', '*.png'));
    Iraw = imread(fullfile(dataDir, fluoTest{i}, 'images', imgFile(1).name));
    if size(Iraw, 3) == 4, Iraw = Iraw(:, :, 1:3); end
    if size(Iraw, 3) == 3, I = rgb2gray(Iraw); else, I = Iraw; end
    I = im2single(I);

    gtL = load_gt_label(dataDir, fluoTest{i});
    prL = classical_seg_from_gray(I, bestH);
    s = eval_instances(prL, gtL);

    mAP(i) = s.mAP;
    dice(i) = s.dice;
    imgArea(i) = numel(I);
    nGT(i) = s.nGT;
    fgFrac(i) = nnz(gtL > 0) / numel(gtL);
    meanNucArea(i) = nnz(gtL > 0) / max(s.nGT, 1);
    medInt(i) = median(I, 'all');
    p99_p10(i) = prctile(I(:), 99) - prctile(I(:), 10);
end

isFail = mAP < 0.10;
fprintf('--- Fluo Test (h*=%.2f): %d failures (mAP<0.10) vs %d others ---\n', ...
    bestH, sum(isFail), sum(~isFail));
fprintf('%-16s | %-12s | %-12s | Spearman rho with mAP\n', 'Feature', 'Fail median', 'Rest median');
fprintf('%s\n', repmat('-', 1, 66));

feats = {imgArea, nGT, meanNucArea, fgFrac, medInt, p99_p10, dice};
names = {'Image area (px)', 'GT nucleus cnt', 'Mean nuc area', ...
    'FG fraction', 'Median intens.', 'Contrast (p99-10)', 'Pixel Dice'};
for k = 1:numel(feats)
    x = feats{k};
    rho = corr(x, mAP, 'Type', 'Spearman');
    fprintf('%-16s | %12.3f | %12.3f | %+.3f\n', ...
        names{k}, median(x(isFail)), median(x(~isFail)), rho);
end

%% Local helpers
function L = classical_seg_from_gray(I, h)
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