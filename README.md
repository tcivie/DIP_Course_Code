# Viola-Jones Face Detection

MATLAB implementation of the Viola-Jones face detection algorithm for a Digital Image Processing course.

## Files

- `viola_jones_standalone.m` - Main detection script with all functions
- `haarcascade_frontalface_alt.mat` - Pre-trained Haar cascade for frontal faces
- `original.jpeg` - Sample input image
- `result.jpg` - Detection output

## Quick Start

1. Open MATLAB
2. Navigate to this folder
3. Run:
   ```matlab
   viola_jones_standalone
   ```

## Configuration

Edit the top of `viola_jones_standalone.m` to customize:

```matlab
IMAGE_PATH   = 'original.jpeg';  % Input image
OUTPUT_PATH  = 'result.jpg';     % Output path
MIN_HITS     = 4;                % Min detections to confirm face
SCALE_UPDATE = 1/1.01;           % Smaller = finer search (slower)
```

## Using Your Own Image

Replace `IMAGE_PATH` with your image file path and run the script.
