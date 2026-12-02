# CUDA Parallel Image Processing

A CUDA C++ project that processes a collection of images on an NVIDIA GPU. It demonstrates pixel-level parallelism with three image-processing operations: grayscale conversion, Gaussian blur, and Sobel edge detection.

> **Important:** This repository contains the project source and a sample-data generator. Run it on a machine or course lab with a CUDA-capable NVIDIA GPU and the CUDA Toolkit to produce genuine execution evidence. A CPU-only run is not a substitute for the required GPU execution.

## Features

- Processes every binary PPM (`.ppm`, P6) image in an input directory in one program run.
- Uses CUDA kernels for grayscale conversion, a 3x3 Gaussian blur, and Sobel edge detection.
- Uses a 16 x 16 CUDA thread block; each valid thread processes one image pixel.
- Copies image data to the GPU, launches the selected kernel, synchronizes, and copies the result back.
- Supports command-line selection of the input directory, output directory, and operation.
- Includes a Python standard-library script that generates 100 reproducible test images by default.

## Project structure

```text
CUDA-Parallel-Image-Processing/
├── src/
│   └── main.cu                 # CUDA kernels, PPM I/O, batch-processing CLI
├── scripts/
│   └── generate_dataset.py     # Generates sample PPM images
├── data/
│   ├── input/                  # Generated input images (not committed)
│   └── output/                 # Processed images (not committed)
├── evidence/                   # Put your real screenshots and logs here
├── CMakeLists.txt
├── Makefile
├── run.sh
└── README.md
```

## Requirements

- NVIDIA GPU that supports CUDA.
- NVIDIA driver compatible with the installed CUDA Toolkit.
- CUDA Toolkit (`nvcc`).
- C++17-capable CUDA compiler.
- Python 3.8 or later (only for generating sample images).
- GNU Make (for the Makefile workflow) or CMake 3.18 or later (optional CMake workflow).

Check your environment:

```bash
nvidia-smi
nvcc --version
python3 --version
```

If `nvidia-smi` or `nvcc` is unavailable, use the CUDA-enabled course lab or configure a supported NVIDIA CUDA environment. This project will not run its kernels on a CPU.

## Build and run (recommended)

Run these commands from the repository root:

```bash
make
python3 scripts/generate_dataset.py --output data/input --count 100 --width 512 --height 512
./build/cuda_image_processor --input data/input --output data/output --operation all
```

The `all` option produces three output sets:

```text
data/output/
├── grayscale/
├── blur/
└── sobel/
```

Each output directory contains one processed PPM image for every input PPM image.

You can also run the helper script, which builds the program, generates a dataset, and processes it:

```bash
./run.sh
```

Optional environment variables for `run.sh`:

```bash
IMAGE_COUNT=150 IMAGE_WIDTH=1024 IMAGE_HEIGHT=768 ./run.sh
```

## Command-line options

```text
./build/cuda_image_processor \
  --input <input-directory> \
  --output <output-directory> \
  --operation <all|grayscale|blur|sobel>
```

Examples:

```bash
./build/cuda_image_processor --input data/input --output data/output --operation grayscale
./build/cuda_image_processor --input data/input --output data/output --operation blur
./build/cuda_image_processor --input data/input --output data/output --operation sobel
./build/cuda_image_processor --input data/input --output data/output --operation all
```

## Build with CMake (alternative)

```bash
cmake -S . -B cmake-build
cmake --build cmake-build --config Release
./cmake-build/bin/cuda_image_processor --input data/input --output data/output --operation all
```

## Algorithms

### 1. Grayscale conversion

Each CUDA thread reads one RGB pixel and computes luminance using:

`Gray = 0.299R + 0.587G + 0.114B`

The gray value is written to all three output channels so the result remains an RGB PPM image.

### 2. Gaussian blur

Each thread applies a 3 x 3 Gaussian approximation:

```text
1 2 1
2 4 2   / 16
1 2 1
```

Image coordinates at the boundary are clamped to the nearest valid pixel.

### 3. Sobel edge detection

Each thread calculates horizontal and vertical gradients using the 3 x 3 Sobel masks, then computes the gradient magnitude:

`Magnitude = sqrt(Gx * Gx + Gy * Gy)`

The result is clamped to the 0-255 range and written as a grayscale RGB pixel.

## Proof of execution for the course assignment

After running the program on a CUDA-capable GPU:

1. Save a terminal screenshot showing the GPU name, the command used, and the number of processed images.
2. Save the output of `nvidia-smi` to a text file, for example: `nvidia-smi > evidence/gpu_info.txt`.
3. Save the actual program output to a log, for example:

   ```bash
   ./build/cuda_image_processor --input data/input --output data/output --operation all 2>&1 | tee evidence/run.log
   ```

4. Include a few original and processed images in your evidence ZIP, with clear filenames. Do not claim the program ran successfully until you have run it on a CUDA GPU.
5. Compress the evidence folder and selected output examples into a `.zip` file for the Coursera upload field.

The rubric asks for evidence that one execution processed multiple inputs, so make sure the log clearly shows the processed-image count. Keep your real screenshots, logs, and sample output files in `evidence/` or the evidence ZIP.

## Input image format

The program currently accepts binary PPM files with the `P6` header and a maximum channel value of 255. The included generator creates this format. JPEG, PNG, and other formats are not supported by this minimal implementation.

## Limitations and possible improvements

- The current implementation processes images one at a time, while batching refers to processing many files in a single application run. Each image is processed by many CUDA threads in parallel.
- The input and output are transferred for each image. Performance can be improved by reusing GPU buffers, using pinned memory, CUDA streams, or processing multiple images concurrently.
- The Gaussian and Sobel kernels use direct global-memory reads. Shared-memory tiling could reduce repeated memory access.
- CUDA NPP is not used; the image operations are implemented as custom CUDA kernels.

## License

This project is provided for educational use. Add a license file if you choose a specific open-source license for your repository.
