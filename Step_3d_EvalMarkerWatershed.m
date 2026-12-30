%% Step 3d: Re-evaluate Step 3 Models with Marker-Controlled Watershed (no retraining)
% Protocol log:
%   - Only decoding changes vs Step 3: imimposemin(-bwdist(~fg), seeds)
%     replaces watershed(imhmin(-bwdist(~seeds), h_rel * r_est)).
%   - bestHRel (h_rel = 0.15) is UNUSED here; it remains a parameter of
%     the classical pipeline only.
clear; clc;
imformats('factory');

dataDir = '/tmp/stage1_train';
patchSize = [128 128];

load('dsb_splits.mat', 'fluoTest', 'histoTest');
load('unet_3class_models.mat', 'net_F437', 'net_F80', 'net_H78');
load('unet_3class_results.mat', 'u3_F437_F', 'u3_F437_H', ...
    'u3_F80_F', 'u3_F80_H', 'u3_H78_H', 'u3_H78_F');

fprintf('--- Step 3 Models | Marker-Controlled Watershed (h_rel unused) ---\n');
mk_F437_F = eval_marker(net_F437, fluoTest,  dataDir, patchSize, false);
mk_F437_H = eval_marker(net_F437, histoTest, dataDir, patchSize, true);
mk_F80_F  = eval_marker(net_F80,  fluoTest,  dataDir, patchSize, false);
mk_F80_H  = eval_marker(net_F80,  histoTest, dataDir, patchSize, true);
mk_H78_H  = eval_marker(net_H78,  histoTest, dataDir, patchSize, true);
mk_H78_F  = eval_marker(net_H78,  fluoTest,  dataDir, patchSize, false);

print_summary('Marker 3C F437 -> Fluo  (In)', mk_F437_F);
print_summary('Marker 3C F437 -> Histo (X)',  mk_F437_H);
print_summary('Marker 3C F80  -> Fluo  (In)', mk_F80_F);
print_summary('Marker 3C F80  -> Histo (X)',  mk_F80_H);
print_summary('Marker 3C H78  -> Histo (In)', mk_H78_H);
print_summary('Marker 3C H78  -> Fluo  (X)',  mk_H78_F);

%% 1. Decoding effect (marker - imhmin) on the EXACT SAME trained weights
fprintf('\n--- Decoding Effect (marker - imhmin), same models ---\n');
pairs = {'F437->Fluo',  mk_F437_F, u3_F437_F; ...
         'F80->Fluo',   mk_F80_F,  u3_F80_F;  ...
         'H78->Fluo',   mk_H78_F,  u3_H78_F;  ...
         'H78->Histo',  mk_H78_H,  u3_H78_H;  ...
         'F80->Histo',  mk_F80_H,  u3_F80_H;  ...
         'F437->Histo', mk_F437_H, u3_F437_H};
for k = 1:size(pairs,1)
    dk = pairs{k,2}.mAP(:) - pairs{k,3}.mAP(:);
    fprintf('%-12s | med delta=%+.3f | better on %5.1f%% | p=%.4f\n', pairs{k,1}, ...
        median(dk), 100*mean(dk>0), signrank(pairs{k,2}.mAP, pairs{k,3}.mAP));
end

%% 2. Cross-model paired tests under marker-controlled watershed
d_80  = mk_H78_F.mAP(:) - mk_F80_F.mAP(:);
d_437 = mk_H78_F.mAP(:) - mk_F437_F.mAP(:);
fprintf('\nPaired (H78 - F80)  on Fluo (marker): med=%+.3f | H78>F80: %.1f%% | p=%.4f\n', ...
    median(d_80),  100*mean(d_80  > 0), signrank(mk_H78_F.mAP, mk_F80_F.mAP));
fprintf('Paired (H78 - F437) on Fluo (marker): med=%+.3f | H78>F437: %.1f%% | p=%.4f\n', ...
    median(d_437), 100*mean(d_437 > 0), signrank(mk_H78_F.mAP, mk_F437_F.mAP));

save('unet_3class_marker_results.mat', 'mk_F437_F', 'mk_F437_H', ...
    'mk_F80_F', 'mk_F80_H', 'mk_H78_H', 'mk_H78_F');

function statsTbl = eval_marker(net, idList, dataDir, pSz, doInvert)
    n = numel(idList); stride = pSz(1) / 2;
    mAP = zeros(n,1); dice = zeros(n,1); merges = zeros(n,1); splits = zeros(n,1);
    nPred = zeros(n,1); nGT = zeros(n,1);
    for i = 1:n
        gtL = load_gt_label(dataDir, idList{i});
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
        probs   = probSum(1:H, 1:W, :) ./ max(cntMap(1:H, 1:W), 1);
        probInt = probs(:,:,2);
        probBnd = probs(:,:,3);

        fg = bwareaopen(imfill((probInt + probBnd) >= 0.5, 'holes'), 20);
        seeds = bwareaopen((probInt >= 0.5) & (probBnd < 0.4) & fg, 10);

        if any(seeds(:))
            D = imimposemin(-bwdist(~fg), seeds);
            L = watershed(D);
            L(~fg) = 0;
            prL = double(bwlabel(L > 0));
        else
            prL = double(bwlabel(fg));
        end

        s = eval_instances(prL, gtL);
        mAP(i) = s.mAP; dice(i) = s.dice; merges(i) = s.merges; splits(i) = s.splits;
        nPred(i) = max(prL(:));
        nGT(i)   = numel(unique(gtL)) - 1;
    end
    statsTbl = table(mAP, dice, merges, splits, nPred, nGT);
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
    ratio = median(T.nPred ./ max(T.nGT, 1));
    fprintf('%-30s | mAP=%.3f [%.3f, %.3f] | Dice=%.3f | Merges=%d | Splits=%d | nPred/nGT=%.2f\n', ...
        label, median(T.mAP), quantile(T.mAP,0.25), quantile(T.mAP,0.75), ...
        median(T.dice), sum(T.merges), sum(T.splits), ratio);
end