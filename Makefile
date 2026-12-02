NVCC ?= nvcc
TARGET := build/cuda_image_processor
SOURCE := src/main.cu
NVCC_FLAGS ?= -O2 -std=c++17

.PHONY: all clean dataset run

all: $(TARGET)

$(TARGET): $(SOURCE)
	mkdir -p build
	$(NVCC) $(NVCC_FLAGS) $(SOURCE) -o $(TARGET)

dataset:
	python3 scripts/generate_dataset.py --count 100 --width 512 --height 512

run: $(TARGET)
	$(TARGET) --input data/input --output data/output --operation all

clean:
	rm -rf build data/output
