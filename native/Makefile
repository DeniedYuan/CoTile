PYTHON ?= python3
CC     ?= gcc
CXX    ?= g++
CFLAGS   := -O2 -shared -fPIC
CXXFLAGS := -O3 -march=native -shared -fPIC -std=c++17

PY_INC := $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_path('include'))")
NP_INC := $(shell $(PYTHON) -c "import numpy; print(numpy.get_include())")
EXT_SUFFIX := $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")

IO_OUT    := build/libcotile_io.so
HOOK_OUT  := build/libfadvise_hook.so
PCO_OUT   := ../src/cotile/_cotile_pco_fast$(EXT_SUFFIX)

.PHONY: all clean

all: $(IO_OUT) $(HOOK_OUT) $(PCO_OUT)

$(IO_OUT): cotile_io_engine.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -pthread cotile_io_engine.cpp -o $(IO_OUT)

$(HOOK_OUT): fadvise_hook.c
	@mkdir -p build
	$(CC) $(CFLAGS) fadvise_hook.c -ldl -o $(HOOK_OUT)

$(PCO_OUT): cotile_pco_fast.cpp
	@mkdir -p ../src/cotile
	$(CXX) $(CXXFLAGS) -I$(PY_INC) -I$(NP_INC) cotile_pco_fast.cpp -o $(PCO_OUT)

clean:
	rm -rf build ../src/cotile/_cotile_pco_fast*.so
