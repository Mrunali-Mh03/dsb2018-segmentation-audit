%% Step 0: Frozen Split Verification
% Verifies the published dsb_splits.mat split.
% The three low-saturation histology images sitting in the brightfield
% group were identified but deliberately NOT reassigned; all models and
% tables use 546 / 105 / 19. See README Section 1.

load('dsb_splits.mat', 'fluoTrain', 'fluoTest', 'fluoTrain80', 'histoTrain', 'histoTest');

% ---- Frozen split integrity checks -------------------------------------
assert(numel(fluoTrain) + numel(fluoTest) == 546, ...
    'Fluo count mismatch (got %d, expected 546)', numel(fluoTrain) + numel(fluoTest));
assert(numel(histoTrain) + numel(histoTest) == 105, ...
    ['Histo count mismatch (got %d; expected 105 pre-reassignment, ' ...
    '108 after moving the 3 low-saturation brightfield images)'], ...
    numel(histoTrain) + numel(histoTest));
assert(isempty(intersect(fluoTrain, fluoTest)),   'fluoTrain/fluoTest overlap');
assert(isempty(intersect(histoTrain, histoTest)), 'histoTrain/histoTest overlap');
assert(all(ismember(fluoTrain80, fluoTrain)),     'fluoTrain80 is not a subset of fluoTrain');

% ---- Split fingerprint (SHA-256, first 12 hex chars) -------------------
ids = strjoin(sort([fluoTrain(:); fluoTest(:); histoTrain(:); histoTest(:)]), ',');
md  = java.security.MessageDigest.getInstance('SHA-256');
fp  = lower(sprintf('%02x', typecast(md.digest(typecast(uint8(ids), 'int8')), 'uint8')));

fprintf('Split check passed: Fluo = %d (%d/%d, sub=%d) | Histo = %d (%d/%d) | 0 overlaps\n', ...
    numel(fluoTrain)+numel(fluoTest), numel(fluoTrain), numel(fluoTest), numel(fluoTrain80), ...
    numel(histoTrain)+numel(histoTest), numel(histoTrain), numel(histoTest));
fprintf('Split fingerprint (SHA-256, first 12): %s\n', fp(1:12));