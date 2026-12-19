# Citrus alpha-beta engine. On macOS the matrix multiplies go to Accelerate;
# elsewhere (the cluster) a plain loop is used, so it builds anywhere.

CXX ?= clang++
CXXFLAGS = -std=c++17 -O3 -Wall -Wno-unused-function
UNAME := $(shell uname)

ifeq ($(UNAME), Darwin)
  CXXFLAGS += -mcpu=native -DACCELERATE_NEW_LAPACK
  LDLIBS = -framework Accelerate
else
  # x86-64-v3 (AVX2, FMA) runs on both wolf (EPYC) and the coral nodes (Xeon)
  CXXFLAGS += -march=x86-64-v3 -pthread
  LDLIBS = -pthread
  # Prefer numpy's bundled OpenBLAS (fast small-matrix kernels); otherwise a
  # system CBLAS such as ATLAS; otherwise the plain loop.
  OPENBLAS := $(firstword $(wildcard ../.venv/lib/python3*/site-packages/numpy.libs/libscipy_openblas64_*.so))
  ifneq ($(OPENBLAS),)
    CXXFLAGS += -DUSE_SCIPY_OPENBLAS
    LDLIBS += $(abspath $(OPENBLAS)) -Wl,-rpath,$(abspath $(dir $(OPENBLAS)))
  else ifneq ($(wildcard /usr/include/x86_64-linux-gnu/cblas.h),)
    CXXFLAGS += -DUSE_CBLAS
    LDLIBS += -lcblas -lblas
  endif
endif

citrus_ab: main.cpp chess.h net.h nnue.h cnnue.h nsearch.h search.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@ $(LDLIBS)

clean:
	rm -f citrus_ab
