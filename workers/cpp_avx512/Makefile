# Dedicated AVX-512 C++ software rasterizer worker
CXX      := g++
CXXFLAGS := -std=c++20 -O3 -march=native -mavx512f -mavx512dq -mavx512bw -mavx512vl -flto -DNDEBUG -fno-exceptions -fno-rtti -Wall -Wextra -Wpedantic
LDFLAGS  := -flto -lrt -pthread

TARGET   := build/rb_worker_cpp_avx512
SRCS     := src/main.cpp src/shm_client.cpp src/scene.cpp src/renderer.cpp
HEADERS  := src/arena.h src/math_simd.h src/scene.h src/shm_client.h src/thread_pool.h src/renderer.h ../../protocol/rb_protocol.h
OBJS     := $(patsubst src/%.cpp,build/%.o,$(SRCS))

all: $(TARGET)

$(TARGET): $(OBJS)
	@mkdir -p build
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

build/%.o: src/%.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf build

.PHONY: all clean
