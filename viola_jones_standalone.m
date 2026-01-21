%% Viola-Jones Face Detection

%% Configuration
IMAGE_PATH   = 'original.jpeg';
CASCADE_PATH = 'haarcascade_frontalface_alt.mat';
OUTPUT_PATH  = 'result.jpg';

SCALE_UPDATE   = 1/1.01;   % smaller = finer search, slower
RESIZE_IMAGE   = false;    % set true for speed, false for small faces
MAX_IMG_DIM    = 384;      % max dimension when RESIZE_IMAGE=true
MIN_HITS       = 4;        % min overlapping detections to keep
OVERLAP_THRESH = 0.5;      % IoU threshold for grouping

%% Main
global debugme;
debugme = 0;
options = struct('ScaleUpdate', SCALE_UPDATE, 'Resize', RESIZE_IMAGE, 'MaxDim', MAX_IMG_DIM, 'Verbose', false);

img = imread(IMAGE_PATH);
disp(['Image: ' num2str(size(img,1)) 'x' num2str(size(img,2))]);

haarCascade = vj_readHaar(CASCADE_PATH);
intImg = vj_integralImage(img, options);
objects = vj_multiScaleDetection(intImg, haarCascade, options);
disp(['Raw detections: ' num2str(size(objects,1))]);

objects_final = vj_groupDetections(objects, OVERLAP_THRESH, MIN_HITS);
disp(['Final: ' num2str(size(objects_final,1)) ' faces']);

vj_showBoundingBoxes(img, objects_final);
saveas(gcf, OUTPUT_PATH);


%% Functions

function cascade = vj_readHaar(filename)
    load(filename);
    f = fieldnames(opencv_storage);
    cascade = opencv_storage.(f{1});
    
    stages = cascade.stages;
    for i = 1:length(stages)
        stages2(i).stage_threshold = stages(i).stage_threshold;
        stages2(i).parent = stages(i).parent;
        stages2(i).next = stages(i).next;
        for j = 1:length(stages(i).trees)
            for k = 1:length(stages(i).trees(j).value)
                a = stages(i).trees(j).value(k);
                if ~isfield(a,'left_node'),  a.left_node = [];  end
                if ~isfield(a,'right_node'), a.right_node = []; end
                if ~isfield(a,'left_val'),   a.left_val = [];   end
                if ~isfield(a,'right_val'),  a.right_val = [];  end
                if isempty(a.left_val),  a.left_val = -1;  end
                if isempty(a.right_val), a.right_val = -1; end
                if isempty(a.left_node), a.left_node = -1; end
                if isempty(a.right_node), a.right_node = -1; end
                a.rects1 = a.feature.rects(1).value;
                a.rects2 = a.feature.rects(2).value;
                if length(a.feature.rects) > 2
                    a.rects3 = a.feature.rects(3).value;
                else
                    a.rects3 = [0 0 0 0 0];
                end
                a.tilted = a.feature.tilted;
                a = rmfield(a,'feature');
                stages2(i).trees(j).value(k,:) = [a.threshold a.left_val a.right_val a.left_node a.right_node a.rects1 a.rects2 a.rects3 a.tilted];
            end
        end
    end
    cascade.stages = stages2;
end

function integralImage = vj_integralImage(X, Options)
    if size(X,3) > 1
        X = rgb2gray(X);
    end
    X = im2double(X);
    
    if Options.Resize
        Ratio = max(size(X,1), size(X,2)) / Options.MaxDim;
        X = imresize(X, [size(X,1) size(X,2)] / Ratio);
    else
        Ratio = 1;
    end
    
    % Integral image: cumsum columns then rows, pad with zeros
    I = cumsum(cumsum(X, 2), 1);
    I2 = cumsum(cumsum(X.^2, 1), 2);
    I = [zeros(size(I,1), 1) I];
    I2 = [zeros(size(I2,1), 1) I2];
    I = [zeros(1, size(I,2)); I];
    I2 = [zeros(1, size(I2,2)); I2];
    
    integralImage = struct('ii', I, 'ii2', I2, 'width', size(X,2), 'height', size(X,1), 'Ratio', Ratio);
end

function obj = vj_multiScaleDetection(integralImages, haarCascade, options)
    global debugme;
    
    ScaleWidth = integralImages.width / haarCascade.size(1);
    ScaleHeight = integralImages.height / haarCascade.size(2);
    StartScale = min(ScaleHeight, ScaleWidth);
    
    obj = zeros(100,4);
    n = 0;
    
    itt = ceil(log(1/StartScale) / log(options.ScaleUpdate));
    if debugme == 1 && StartScale == 1 && itt == 0, itt = 1; end
    if itt < 1, error('No scales found'); end
    
    for i = 1:itt
        Scale = StartScale * options.ScaleUpdate^(i-1);
        w = floor(haarCascade.size(1) * Scale);
        h = floor(haarCascade.size(2) * Scale);
        step = floor(max(Scale, 2));
        
        [x,y] = ndgrid(0:step:(integralImages.width-w), 0:step:(integralImages.height-h));
        x = x(:); y = y(:);
        if isempty(x), continue; end
        
        [x,y] = vj_detectSingleScale(x, y, Scale, integralImages, w, h, haarCascade);
        
        for k = 1:length(x)
            n = n + 1;
            if n > size(obj,1), obj = [obj; zeros(100,4)]; end
            obj(n,:) = [x(k) y(k) w h];
        end
    end
    
    obj = obj(1:n,:) * integralImages.Ratio;
end

function [x,y] = vj_detectSingleScale(x, y, Scale, IntegralImage, w, h, HaarCascades)
    InverseArea = 1 / (w * h);
    
    average = vj_sumRect(IntegralImage.ii, x, y, w, h) * InverseArea;
    Variance = vj_sumRect(IntegralImage.ii2, x, y, w, h) * InverseArea - (average.^2);
    Variance(Variance < 1) = 1;
    StandardDeviation = sqrt(Variance);
    
    i_stage = 1;
    while i_stage <= length(HaarCascades.stages)
        stage = HaarCascades.stages(i_stage);
        strongClassifier = stage.trees;
        numWindows = length(x);
        strongOut = zeros(numWindows, 1);
        
        for iw = 1:length(strongClassifier)
            weakOut = vj_treeDetect(numWindows, strongClassifier(iw).value, Scale, x, y, IntegralImage.ii, StandardDeviation, InverseArea);
            strongOut = strongOut + weakOut;
        end
        
        keep = strongOut >= stage.stage_threshold;
        x = x(keep);
        if isempty(x), break; end
        y = y(keep);
        StandardDeviation = StandardDeviation(keep);
        i_stage = i_stage + 1;
    end
end

function weakOut = vj_treeDetect(numWindows, weakClassifier, Scale, x, y, integralImage, stddev, inverseArea)
    repeated = weakClassifier(ones(numWindows,1), :);
    response = zeros(numWindows, 1);
    
    % Each weak classifier has up to 3 rectangles
    for r = 1:3
        Rect = repeated(:, (1:5) + r*5);
        RectX = floor(Rect(:,1) * Scale + x);
        RectY = floor(Rect(:,2) * Scale + y);
        RectW = floor(Rect(:,3) * Scale);
        RectH = floor(Rect(:,4) * Scale);
        RectWeight = Rect(:,5);
        response = response + vj_sumRect(integralImage, RectX, RectY, RectW, RectH) .* RectWeight;
    end
    response = response * inverseArea;
    
    threshold = repeated(:,1);
    leftVal = repeated(:,2);
    rightVal = repeated(:,3);
    
    weakOut = zeros(numWindows, 1);
    check = response >= threshold .* stddev;
    weakOut(check) = rightVal(check);
    weakOut(~check) = leftVal(~check);
    
    % Handle tree classifiers (not just stumps)
    if repeated(1,4) ~= -1 || repeated(1,5) ~= -1
        Node = zeros(size(x));
        Node(check) = repeated(check,5);
        Node(~check) = repeated(~check,4);
        deeper = Node > -1;
        if any(deeper)
            weakOut(deeper) = vj_treeDetect(sum(deeper), weakClassifier, Scale, x(deeper), y(deeper), integralImage, stddev(deeper), inverseArea);
        end
    end
end

function PixelSum = vj_sumRect(IntegralImage, x, y, Width, Height)
    % Fast rectangle sum using integral image
    if length(x) ~= length(Height)
        Height = Height * ones(size(x));
        Width = Width * ones(size(x));
    end
    
    IIWidth = size(IntegralImage, 1);
    PixelSum = IntegralImage((x+Width)*IIWidth + y + Height + 1) + ...
               IntegralImage(x*IIWidth + y + 1) - ...
               IntegralImage((x+Width)*IIWidth + y + 1) - ...
               IntegralImage(x*IIWidth + y + Height + 1);
end

function result = vj_groupDetections(boxes, overlap_thresh, min_hits)
    % Group overlapping detections, keep only groups with min_hits
    if isempty(boxes) || size(boxes,1) < min_hits
        result = [];
        return;
    end
    
    n = size(boxes,1);
    x1 = boxes(:,1); y1 = boxes(:,2);
    x2 = x1 + boxes(:,3); y2 = y1 + boxes(:,4);
    area = boxes(:,3) .* boxes(:,4);
    
    % Build IoU matrix
    iou_matrix = zeros(n);
    for i = 1:n
        for j = i+1:n
            inter_w = max(0, min(x2(i),x2(j)) - max(x1(i),x1(j)));
            inter_h = max(0, min(y2(i),y2(j)) - max(y1(i),y1(j)));
            inter = inter_w * inter_h;
            iou = inter / (area(i) + area(j) - inter);
            iou_matrix(i,j) = iou;
            iou_matrix(j,i) = iou;
        end
    end
    
    % Find connected components (BFS)
    visited = false(n,1);
    groups = {};
    for i = 1:n
        if ~visited(i)
            queue = i; group = i;
            while ~isempty(queue)
                curr = queue(1); queue(1) = [];
                neighbors = find(iou_matrix(curr,:) > overlap_thresh);
                for nb = neighbors
                    if ~ismember(nb, group)
                        group = [group, nb];
                        queue = [queue, nb];
                    end
                end
            end
            visited(group) = true;
            groups{end+1} = group;
        end
    end
    
    % Average boxes in groups with enough hits
    result = [];
    for g = 1:length(groups)
        if length(groups{g}) >= min_hits
            result = [result; mean(boxes(groups{g}, :), 1)];
        end
    end
end

function vj_showBoundingBoxes(Picture, Objects)
    figure, imshow(Picture), hold on;
    for n = 1:size(Objects,1)
        x1 = Objects(n,1); y1 = Objects(n,2);
        x2 = x1 + Objects(n,3); y2 = y1 + Objects(n,4);
        plot([x1 x1 x2 x2 x1], [y1 y2 y2 y1 y1], 'g-', 'LineWidth', 2);
    end
    title([num2str(size(Objects,1)) ' faces detected']);
    hold off;
end
