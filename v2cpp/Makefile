# Citrus v2 in C++. Builds against the libtorch that ships inside the
# project's PyTorch install, so it runs the same kernels as the Python engine.
#
#   make            builds ./v2cpp, finding libtorch where the headers are
#   make package    builds ../citrus for the self-contained folder: it finds
#                   libtorch in ../lib (next to the binary) instead
#
# TORCH is PyTorch's folder (the one holding include/ and lib/). By default it
# is asked of the chessbot project's venv, wherever this folder sits.
PYTHON ?= $(firstword $(wildcard ../.venv/bin/python ../../chessbot/.venv/bin/python))
TORCH ?= $(shell $(PYTHON) -c "import torch, os; print(os.path.dirname(torch.__file__))")
CXX ?= clang++
# -O3 changes no arithmetic (no -ffast-math), so the search tree stays
# bit-identical. No -march/-mcpu=native on purpose: the binary is built on
# one machine and run on others (the cluster's login host and its GPU nodes;
# other Macs), and the search thread's speed is a few percent of the total.
CXXFLAGS = -std=c++20 -O3 -Wall -Wno-unused-function -Wno-sign-compare \
  -I$(TORCH)/include -I$(TORCH)/include/torch/csrc/api/include
LDLIBS = -ltorch -ltorch_cpu -lc10 -lpthread

UNAME := $(shell uname)
ifeq ($(UNAME), Darwin)
  # the Core ML backends (Neural Engine, GPU, CPU), Objective-C++
  EXTRA_OBJ = coreml_bridge.o
  LDLIBS += -framework CoreML -framework Foundation
else
  # Linux (the cluster): link the CUDA half of libtorch explicitly. Nothing
  # in the code names a CUDA symbol, so without --no-as-needed the linker
  # drops it and the engine silently runs on the CPU.
  ifneq ($(wildcard $(TORCH)/lib/libtorch_cuda.so),)
    LDLIBS += -Wl,--no-as-needed -ltorch_cuda -lc10_cuda -Wl,--as-needed
    # CUDA graphs for the torch lanes (net.h, V2CPP_CUDA_GRAPH=1) need the
    # CUDA runtime's headers and library; pip's PyTorch ships both under
    # site-packages/nvidia/cu13 (Nov 24)
    # (headers from the system toolkit when there is one: pip's include/
    # lacks crt/host_config.h, which cuda_runtime.h needs)
    CUDA_DIR ?= $(firstword $(wildcard $(TORCH)/../nvidia/cu13 $(TORCH)/../nvidia/cuda_runtime))
    CUDA_INC ?= $(firstword $(patsubst %/crt/host_config.h,%,$(wildcard /usr/local/cuda/include/crt/host_config.h)) $(CUDA_DIR)/include)
    ifneq ($(CUDA_DIR),)
      CXXFLAGS += -DV2CPP_CUDA -I$(CUDA_INC)
      LDLIBS += -L$(CUDA_DIR)/lib -l:libcudart.so.13 -Wl,-rpath,$(CUDA_DIR)/lib
    endif
  endif
endif

SRC = main.cpp board.h mcts.h net.h coreml_bridge.h

v2cpp: $(SRC) $(EXTRA_OBJ)
	$(CXX) $(CXXFLAGS) main.cpp $(EXTRA_OBJ) -o $@ -L$(TORCH)/lib $(LDLIBS) -Wl,-rpath,$(TORCH)/lib

# The self-contained Mac folder: ../citrus beside ../lib (libtorch, libc10,
# libomp copied from PyTorch).
PKG ?= ../citrus
package: $(PKG)
$(PKG): $(SRC) $(EXTRA_OBJ)
	$(CXX) $(CXXFLAGS) main.cpp $(EXTRA_OBJ) -o $@ -L../lib $(LDLIBS) -Wl,-rpath,@executable_path/lib

coreml_bridge.o: coreml_bridge.mm coreml_bridge.h
	$(CXX) -std=c++17 -O2 -fobjc-arc -c coreml_bridge.mm -o $@

clean:
	rm -f v2cpp coreml_bridge.o
