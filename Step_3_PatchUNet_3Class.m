%% Step 3: Native-Resolution Patch-Based 3-Class U-Net (F437, F80, H78)
clear; clc; rng(42);
imformats('factory');

dataDir = '/tmp/stage1_train';
load('dsb_splits.mat', 'fluoTrain', 'fluoTrain80', 'fluoTest', 'histoTrain', 'histoTest');
load('classical_adaptive.mat', 'bestHRel'); % 0.15

patchSize = [128 128];
batchSize = 16;

%% 1. Extract native-resolution random patches with 3-class targets
%  Classes: 0 = bg, 1 = nucleus interior, 2 = nucleus boundary
fprintf('Extracting native-resolution 128x128 patches (3-class)...\n');
[X_F437, Y_F437] = build_patch_dataset(dataDir, fluoTrain,   patchSize, false, 4);  % ~1,748 patches
[X_F80,  Y_F80]  = build_patch_dataset(dataDir, fluoTrain80, patchSize, false, 10); % ~800 patches
[X_H78,  Y_H78]  = build_patch_dataset(dataDir, histoTrain,  patchSize, true,  10); % ~780 patches
fprintf('Patches -> F437: %d | F80: %d | H78: %d\n', ...
    size(X_F437,4), size(X_F80,4), size(X_H78,4));

%% 2. Train all 3 models (class-weighted to prevent all-background collapse)
fprintf('\n--- Training 3-Class Patch U-Net: F437 (25 epochs) ---\n');
net_F437 = train_patch_unet(X_F437, Y_F437, patchSize, 25, batchSize);

fprintf('\n--- Training 3-Class Patch U-Net: F80 (25 epochs) ---\n');
net_F80  = train_patch_unet(X_F80,  Y_F80,  patchSize, 25, batchSize);

fprintf('\n--- Training 3-Class Patch U-Net: H78 (25 epochs) ---\n');
net_H78  = train_patch_unet(X_H78,  Y_H78,  patchSize, 25, batchSize);

save('unet_3class_models.mat', 'net_F437', 'net_F80', 'net_H78', 'patchSize', 'bestHRel');
fprintf('Saved unet_3class_models.mat\n');

%% 3. Full-resolution sliding-window evaluation on Test Sets
fprintf('\n--- Evaluating 3-Class Patch U-Nets (native resolution) ---\n');
u3_F437_F = eval_patch_unet(net_F437, fluoTest,  dataDir, patchSize, false, bestHRel);
u3_F437_H = eval_patch_unet(net_F437, histoTest, dataDir, patchSize, true,  bestHRel);
u3_F80_F  = eval_patch_unet(net_F80,  fluoTest,  dataDir, patchSize, false, bestHRel);
u3_F80_H  = eval_patch_unet(net_F80,  histoTest, dataDir, patchSize, true,  bestHRel);
u3_H78_H  = eval_patch_unet(net_H78,  histoTest, dataDir, patchSize, true,  bestHRel);
u3_H78_F  = eval_patch_unet(net_H78,  fluoTest,  dataDir, patchSize, false, bestHRel);

print_summary('3C-UNet F437 -> Fluo  (In-dom)', u3_F437_F);
print_summary('3C-UNet F437 -> Histo (X-dom)',  u3_F437_H);
print_summary('3C-UNet F80  -> Fluo  (In-dom)', u3_F80_F);
print_summary('3C-UNet F80  -> Histo (X-dom)',  u3_F80_H);
print_summary('3C-UNet H78  -> Histo (In-dom)', u3_H78_H);
print_summary('3C-UNet H78  -> Fluo  (X-dom)',  u3_H78_F);

save('unet_3class_results.mat', 'u3_F437_F', 'u3_F437_H', ...
    'u3_F80_F', 'u3_F80_H', 'u3_H78_H', 'u3_H78_F');

%% Local helper functions
function [X, Y] = build_patch_dataset(dataDir, idList, pSz, doInvert, cropsPerImg)
    n = numel(idList);
    total = n * cropsPerImg;
    X = zeros([pSz 1 total], 'single');
    Y = zeros([pSz total], 'uint8');
    idx = 0;
    for i = 1:n
        imgFile = dir(fullfile(dataDir, idList{i}, 'images', '*.png'));
        I = imread(fullfile(dataDir, idList{i}, 'images', imgFile(1).name));
        if size(I,3) == 4, I = I(:,:,1:3); end
        if size(I,3) == 3, I = rgb2gray(I); end
        I = im2single(I);
        if doInvert, I = imcomplement(I); end
        I = mat2gray(I);

        gtL = load_gt_label(dataDir, idList{i});
        % Build 3-class target at NATIVE resolution before cropping
        bnd = false(size(gtL));
        lblIDs = unique(gtL); lblIDs(lblIDs == 0) = [];
        se = strel('disk', 1);
        for k = 1:numel(lblIDs)
            mk = (gtL == lblIDs(k));
            bnd = bnd | (mk & ~imerode(mk, se));
        end
        lbl = zeros(size(gtL), 'uint8');
        lbl(gtL > 0) = 1;  % interior
        lbl(bnd)     = 2;  % boundary (overrides interior)

        % Pad if smaller than patchSize
        [H, W] = size(I);
        padH = max(0, pSz(1) - H);
        padW = max(0, pSz(2) - W);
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

function net = train_patch_unet(X, Y, pSz, numEpochs, batchSize)
    dsImg = arrayDatastore(X, 'IterationDimension', 4);
    Ycat = categorical(Y, [0 1 2], {'bg', 'int', 'bnd'});
    dsLbl = arrayDatastore(Ycat, 'IterationDimension', 3);
    ds = combine(dsImg, dsLbl);

    % Inverse-frequency class weights (capped so boundary doesn't explode)
    counts = [nnz(Y==0), nnz(Y==1), nnz(Y==2)];
    freqs = counts / max(sum(counts), 1);
    w = min(1 ./ max(freqs, 1e-4), 10);
    w = w / mean(w);

    lgraph = build_unet_3level([pSz 1], 3, 16, w);

    opts = trainingOptions('adam', ...
        'InitialLearnRate', 1e-3, ...
        'MaxEpochs', numEpochs, ...
        'MiniBatchSize', batchSize, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', true, ...
        'VerboseFrequency', 100, ...
        'Plots', 'none');

    net = trainNetwork(ds, lgraph, opts);
end

function lgraph = build_unet_3level(inputSize, numClasses, f1, classWeights)
    f2 = f1 * 2; f3 = f1 * 4; fB = f1 * 8;
    layers = [
        imageInputLayer(inputSize, 'Name', 'input', 'Normalization', 'none')
        convolution2dLayer(3, f1, 'Padding', 'same', 'Name', 'e1_c1')
        reluLayer('Name', 'e1_r1')
        convolution2dLayer(3, f1, 'Padding', 'same', 'Name', 'e1_c2')
        reluLayer('Name', 'e1_r2')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'p1')

        convolution2dLayer(3, f2, 'Padding', 'same', 'Name', 'e2_c1')
        reluLayer('Name', 'e2_r1')
        convolution2dLayer(3, f2, 'Padding', 'same', 'Name', 'e2_c2')
        reluLayer('Name', 'e2_r2')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'p2')

        convolution2dLayer(3, f3, 'Padding', 'same', 'Name', 'e3_c1')
        reluLayer('Name', 'e3_r1')
        convolution2dLayer(3, f3, 'Padding', 'same', 'Name', 'e3_c2')
        reluLayer('Name', 'e3_r2')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'p3')

        convolution2dLayer(3, fB, 'Padding', 'same', 'Name', 'b_c1')
        reluLayer('Name', 'b_r1')
        convolution2dLayer(3, fB, 'Padding', 'same', 'Name', 'b_c2')
        reluLayer('Name', 'b_r2')

        transposedConv2dLayer(2, f3, 'Stride', 2, 'Name', 'u3')
        depthConcatenationLayer(2, 'Name', 'cat3')
        convolution2dLayer(3, f3, 'Padding', 'same', 'Name', 'd3_c1')
        reluLayer('Name', 'd3_r1')
        convolution2dLayer(3, f3, 'Padding', 'same', 'Name', 'd3_c2')
        reluLayer('Name', 'd3_r2')

        transposedConv2dLayer(2, f2, 'Stride', 2, 'Name', 'u2')
        depthConcatenationLayer(2, 'Name', 'cat2')
        convolution2dLayer(3, f2, 'Padding', 'same', 'Name', 'd2_c1')
        reluLayer('Name', 'd2_r1')
        convolution2dLayer(3, f2, 'Padding', 'same', 'Name', 'd2_c2')
        reluLayer('Name', 'd2_r2')

        transposedConv2dLayer(2, f1, 'Stride', 2, 'Name', 'u1')
        depthConcatenationLayer(2, 'Name', 'cat1')
        convolution2dLayer(3, f1, 'Padding', 'same', 'Name', 'd1_c1')
        reluLayer('Name', 'd1_r1')
        convolution2dLayer(3, f1, 'Padding', 'same', 'Name', 'd1_c2')
        reluLayer('Name', 'd1_r2')

        convolution2dLayer(1, numClasses, 'Name', 'head')
        softmaxLayer('Name', 'softmax')
        pixelClassificationLayer('Name', 'pxOut', ...
            'Classes', {'bg','int','bnd'}, 'ClassWeights', classWeights)
    ];
    lgraph = layerGraph(layers);
    lgraph = connectLayers(lgraph, 'e3_r2', 'cat3/in2');
    lgraph = connectLayers(lgraph, 'e2_r2', 'cat2/in2');
    lgraph = connectLayers(lgraph, 'e1_r2', 'cat1/in2');
end

function statsTbl = eval_patch_unet(net, idList, dataDir, pSz, doInvert, h_rel)
    n = numel(idList);
    mAP = zeros(n,1); dice = zeros(n,1); merges = zeros(n,1); splits = zeros(n,1);
    stride = pSz(1) / 2; % 50% overlap

    for i = 1:n
        gtL = load_gt_label(dataDir, idList{i});
        imgFile = dir(fullfile(dataDir, idList{i}, 'images', '*.png'));
        I = imread(fullfile(dataDir, idList{i}, 'images', imgFile(1).name));
        if size(I,3) == 4, I = I(:,:,1:3); end
        if size(I,3) == 3, I = rgb2gray(I); end
        I = im2single(I);
        if doInvert, I = imcomplement(I); end
        I = mat2gray(I);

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
                tile = Ipad(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1);
                sc = predict(net, tile);
                probSum(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1, :) = ...
                    probSum(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1, :) + sc;
                cntMap(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1) = ...
                    cntMap(r0:r0+pSz(1)-1, c0:c0+pSz(2)-1) + 1;
            end
        end

        probs = probSum(1:H, 1:W, :) ./ max(cntMap(1:H, 1:W), 1);
        probInt = probs(:,:,2);
        probBnd = probs(:,:,3);

        % Foreground = interior or boundary; seeds = confident interior (not boundary)
        fg = (probInt + probBnd) >= 0.5;
        fg = imfill(fg, 'holes');
        fg = bwareaopen(fg, 20);

        seeds = (probInt >= 0.5) & (probBnd < 0.4) & fg;
        seeds = bwareaopen(seeds, 10);

        if any(seeds(:))
            D = -bwdist(~seeds);
            props = regionprops(seeds, 'Area');
            r_est = median(sqrt([props.Area] / pi), 'omitnan');
            if isnan(r_est) || r_est < 3, r_est = 7; end
            D = imhmin(D, h_rel * r_est);
            L = watershed(D);
            L(~fg) = 0;
            prL = double(bwlabel(L > 0));
        else
            prL = double(bwlabel(fg));
        end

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