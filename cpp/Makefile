CXX ?= g++
TRT_INC ?= ../third_party/trt_linux/include
TRT_LIB ?= ../third_party/trt_linux/lib
CUDA_INC ?= ../third_party/trt_linux/cuda_include
CUDA_LIB ?= ../third_party/trt_linux/cuda_lib

CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Iinclude -isystem $(TRT_INC) -isystem $(CUDA_INC)
LDFLAGS  := -L$(TRT_LIB) -L$(CUDA_LIB) -Wl,-rpath,$(TRT_LIB) -Wl,-rpath,$(CUDA_LIB) \
            -Wl,--no-as-needed -lnvinfer -lnvonnxparser -lcudart -lpthread

SRCS := src/trt_engine.cpp src/tiling_pipeline.cpp src/main_trt_demo.cpp
BIN  := build/trt_anomaly_demo

.PHONY: all clean

all: $(BIN)

$(BIN): $(SRCS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(BIN) $(LDFLAGS)

clean:
	rm -rf build
