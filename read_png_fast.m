function I = read_png_fast(filepath)
try
    I = imread(filepath, 'png');
    return
catch ME
    warning('read_png_fast:fallback', ...
        'imread failed on %s (%s) - using Java ImageIO', filepath, ME.identifier);
end
jFile = java.io.File(filepath);
bImg  = javax.imageio.ImageIO.read(jFile);
w = bImg.getWidth();
h = bImg.getHeight();
rgb = bImg.getRGB(0, 0, w, h, [], 0, w);
argb = typecast(int32(rgb), 'uint8');
argb = reshape(argb, 4, w, h);
argb = permute(argb, [3 2 1]);
I = argb(:, :, [3 2 1]);
if isequal(I(:,:,1), I(:,:,2)) && isequal(I(:,:,1), I(:,:,3))
    I = I(:, :, 1);   % match imread's HxW output for grayscale PNGs
end
end