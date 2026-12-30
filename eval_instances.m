function stats = eval_instances(predLabel, gtLabel)
% EVAL_INSTANCES Compute DSB2018 mAP, pixel Dice, merge count, and split count.
%   predLabel, gtLabel: 2D integer instance label matrices (0 = background)
%
% NOTE: 'mAP' follows the DSB2018 convention. It is the mean over IoU
% thresholds 0.50:0.05:0.95 of TP/(TP+FP+FN) -- a thresholded Jaccard,
% not mean average precision in the standard sense.
%
% Merge & split criteria (scale-invariant GT coverage, non-overlapping labels):
%   MERGE_COVER_T = 0.50 -> 1 pred covers >= 50% of >= 2 GT nuclei
%   SPLIT_COVER_T = 0.20 -> >= 2 preds each cover >= 20% of 1 GT nucleus

MERGE_COVER_T = 0.50;
SPLIT_COVER_T = 0.20;

predBin = predLabel > 0;
gtBin   = gtLabel > 0;

% Pixel Dice (reported as reference only)
inter = nnz(predBin & gtBin);
denom = nnz(predBin) + nnz(gtBin);
if denom == 0
    dice = 1.0;
else
    dice = 2 * inter / denom;
end

predIDs = unique(predLabel); predIDs(predIDs == 0) = [];
gtIDs   = unique(gtLabel);   gtIDs(gtIDs == 0) = [];
nP = numel(predIDs);
nG = numel(gtIDs);

if nP == 0 && nG == 0
    stats = struct('mAP', 1.0, 'dice', dice, 'merges', 0, 'splits', 0, 'nPred', 0, 'nGT', 0);
    return;
elseif nP == 0 || nG == 0
    stats = struct('mAP', 0.0, 'dice', dice, 'merges', 0, 'splits', 0, 'nPred', nP, 'nGT', nG);
    return;
end

% Pairwise intersection & IoU matrix (nP x nG)
[~, pIdx] = ismember(predLabel(:), predIDs);
[~, gIdx] = ismember(gtLabel(:), gtIDs);
valid = (pIdx > 0) & (gIdx > 0);
interMat = accumarray([pIdx(valid), gIdx(valid)], 1, [nP, nG]);

pArea = accumarray(pIdx(pIdx > 0), 1, [nP, 1]);
gArea = accumarray(gIdx(gIdx > 0), 1, [nG, 1]);
unionMat = pArea + gArea' - interMat;
iouMat = interMat ./ max(unionMat, 1);

% DSB2018 thresholded Jaccard averaged over IoU thresholds 0.50 : 0.05 : 0.95
thresholds = 0.50:0.05:0.95;
prec = zeros(size(thresholds));
for k = 1:numel(thresholds)
    t = thresholds(k);
    matches = iouMat > t;
    % Non-overlapping labels + IoU > 0.5 guarantees at most 1-to-1 matching
    tp = sum(any(matches, 2));
    fp = nP - tp;
    fn = nG - tp;
    prec(k) = tp / max(tp + fp + fn, 1);
end

% Scale-invariant GT coverage matrix (nP x nG)
coverGT = interMat ./ max(gArea', 1);
merges = sum(sum(coverGT >= MERGE_COVER_T, 2) >= 2);
splits = sum(sum(coverGT >= SPLIT_COVER_T, 1) >= 2);

stats = struct('mAP', mean(prec), 'dice', dice, ...
    'merges', merges, 'splits', splits, ...
    'nPred', nP, 'nGT', nG);
end