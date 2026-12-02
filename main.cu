#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Image {
    int width = 0;
    int height = 0;
    std::vector<unsigned char> pixels;
};

void CheckCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

std::string ReadToken(std::istream& input) {
    std::string token;
    char character;
    while (input.get(character)) {
        if (std::isspace(static_cast<unsigned char>(character))) {
            continue;
        }
        if (character == '#') {
            input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            continue;
        }
        token.push_back(character);
        break;
    }
    while (input.get(character)) {
        if (std::isspace(static_cast<unsigned char>(character))) {
            break;
        }
        token.push_back(character);
    }
    return token;
}

Image LoadPpm(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open input image: " + path.string());
    }

    const std::string magic = ReadToken(input);
    if (magic != "P6") {
        throw std::runtime_error("Only binary PPM (P6) files are supported: " + path.string());
    }

    Image image;
    image.width = std::stoi(ReadToken(input));
    image.height = std::stoi(ReadToken(input));
    const int max_value = std::stoi(ReadToken(input));
    if (image.width <= 0 || image.height <= 0 || max_value != 255) {
        throw std::runtime_error("Invalid PPM dimensions or max value: " + path.string());
    }

    const std::size_t byte_count = static_cast<std::size_t>(image.width) * image.height * 3;
    image.pixels.resize(byte_count);
    input.read(reinterpret_cast<char*>(image.pixels.data()), static_cast<std::streamsize>(byte_count));
    if (!input) {
        throw std::runtime_error("Image data is incomplete: " + path.string());
    }
    return image;
}

void SavePpm(const fs::path& path, const Image& image) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Cannot write output image: " + path.string());
    }
    output << "P6\n" << image.width << " " << image.height << "\n255\n";
    output.write(reinterpret_cast<const char*>(image.pixels.data()),
                 static_cast<std::streamsize>(image.pixels.size()));
    if (!output) {
        throw std::runtime_error("Failed while writing output image: " + path.string());
    }
}

__global__ void GrayscaleKernel(const unsigned char* input, unsigned char* output,
                                int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int index = (y * width + x) * 3;
    const float red = input[index];
    const float green = input[index + 1];
    const float blue = input[index + 2];
    const unsigned char gray = static_cast<unsigned char>(
        0.299f * red + 0.587f * green + 0.114f * blue);
    output[index] = gray;
    output[index + 1] = gray;
    output[index + 2] = gray;
}

__global__ void GaussianBlurKernel(const unsigned char* input, unsigned char* output,
                                   int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int weights[3][3] = {{1, 2, 1}, {2, 4, 2}, {1, 2, 1}};
    const int center = (y * width + x) * 3;
    for (int channel = 0; channel < 3; ++channel) {
        int sum = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int nx = min(max(x + dx, 0), width - 1);
                const int ny = min(max(y + dy, 0), height - 1);
                const int source = (ny * width + nx) * 3 + channel;
                sum += input[source] * weights[dy + 1][dx + 1];
            }
        }
        output[center + channel] = static_cast<unsigned char>((sum + 8) / 16);
    }
}

__global__ void SobelKernel(const unsigned char* input, unsigned char* output,
                            int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int gx_weights[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    const int gy_weights[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
    int gx = 0;
    int gy = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = min(max(x + dx, 0), width - 1);
            const int ny = min(max(y + dy, 0), height - 1);
            const int source = (ny * width + nx) * 3;
            const int gray = (input[source] + input[source + 1] + input[source + 2]) / 3;
            gx += gray * gx_weights[dy + 1][dx + 1];
            gy += gray * gy_weights[dy + 1][dx + 1];
        }
    }

    const unsigned char magnitude = static_cast<unsigned char>(
        min(255.0f, sqrtf(static_cast<float>(gx * gx + gy * gy))));
    const int destination = (y * width + x) * 3;
    output[destination] = magnitude;
    output[destination + 1] = magnitude;
    output[destination + 2] = magnitude;
}

Image RunKernel(const Image& source, const std::string& operation) {
    const std::size_t bytes = source.pixels.size();
    unsigned char* device_input = nullptr;
    unsigned char* device_output = nullptr;
    CheckCuda(cudaMalloc(&device_input, bytes), "cudaMalloc input");
    try {
        CheckCuda(cudaMalloc(&device_output, bytes), "cudaMalloc output");
        CheckCuda(cudaMemcpy(device_input, source.pixels.data(), bytes, cudaMemcpyHostToDevice),
                  "Copy image to GPU");

        const dim3 block(16, 16);
        const dim3 grid((source.width + block.x - 1) / block.x,
                        (source.height + block.y - 1) / block.y);
        if (operation == "grayscale") {
            GrayscaleKernel<<<grid, block>>>(device_input, device_output, source.width, source.height);
        } else if (operation == "blur") {
            GaussianBlurKernel<<<grid, block>>>(device_input, device_output, source.width, source.height);
        } else if (operation == "sobel") {
            SobelKernel<<<grid, block>>>(device_input, device_output, source.width, source.height);
        } else {
            throw std::runtime_error("Unknown operation: " + operation);
        }
        CheckCuda(cudaGetLastError(), "Launch CUDA kernel");
        CheckCuda(cudaDeviceSynchronize(), "Synchronize CUDA kernel");

        Image result = source;
        CheckCuda(cudaMemcpy(result.pixels.data(), device_output, bytes, cudaMemcpyDeviceToHost),
                  "Copy result from GPU");
        cudaFree(device_output);
        cudaFree(device_input);
        return result;
    } catch (...) {
        if (device_output != nullptr) cudaFree(device_output);
        if (device_input != nullptr) cudaFree(device_input);
        throw;
    }
}

void PrintUsage(const char* program) {
    std::cout << "Usage: " << program
              << " --input <directory> --output <directory> [--operation all|grayscale|blur|sobel]\n";
}

int main(int argc, char* argv[]) {
    try {
        fs::path input_directory;
        fs::path output_directory;
        std::string operation = "all";

        for (int index = 1; index < argc; ++index) {
            const std::string argument = argv[index];
            if (argument == "--help") {
                PrintUsage(argv[0]);
                return 0;
            }
            if (index + 1 >= argc) {
                throw std::runtime_error("Missing value for argument: " + argument);
            }
            const std::string value = argv[++index];
            if (argument == "--input") input_directory = value;
            else if (argument == "--output") output_directory = value;
            else if (argument == "--operation") operation = value;
            else throw std::runtime_error("Unknown argument: " + argument);
        }

        if (input_directory.empty() || output_directory.empty()) {
            PrintUsage(argv[0]);
            return 1;
        }
        if (!fs::exists(input_directory) || !fs::is_directory(input_directory)) {
            throw std::runtime_error("Input directory does not exist: " + input_directory.string());
        }
        if (operation != "all" && operation != "grayscale" && operation != "blur" && operation != "sobel") {
            throw std::runtime_error("Operation must be all, grayscale, blur, or sobel");
        }

        int device_count = 0;
        CheckCuda(cudaGetDeviceCount(&device_count), "Detect CUDA devices");
        if (device_count == 0) throw std::runtime_error("No CUDA-capable GPU was detected");
        cudaDeviceProp properties{};
        CheckCuda(cudaGetDeviceProperties(&properties, 0), "Get GPU properties");
        CheckCuda(cudaSetDevice(0), "Select CUDA device");

        fs::create_directories(output_directory);
        std::vector<std::string> operations = operation == "all"
            ? std::vector<std::string>{"grayscale", "blur", "sobel"}
            : std::vector<std::string>{operation};

        std::size_t processed_count = 0;
        std::cout << "GPU: " << properties.name << "\n";
        std::cout << "Input directory: " << input_directory << "\n";
        std::cout << "Output directory: " << output_directory << "\n";

        for (const auto& entry : fs::directory_iterator(input_directory)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".ppm") continue;
            const Image image = LoadPpm(entry.path());
            for (const std::string& current_operation : operations) {
                const Image result = RunKernel(image, current_operation);
                const fs::path operation_directory = output_directory / current_operation;
                fs::create_directories(operation_directory);
                const fs::path output_path = operation_directory /
                    (entry.path().stem().string() + "_" + current_operation + ".ppm");
                SavePpm(output_path, result);
            }
            ++processed_count;
            std::cout << "Processed " << processed_count << ": " << entry.path().filename().string()
                      << " (" << image.width << "x" << image.height << ")\n";
        }

        if (processed_count == 0) {
            std::cout << "No .ppm input files were found. Generate the sample dataset first.\n";
            return 2;
        }
        std::cout << "Completed: " << processed_count << " image(s), " << operations.size()
                  << " operation(s) per image.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}
