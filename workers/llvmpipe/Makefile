CXX      := g++
CXXFLAGS := -std=c++20 -O3 -march=native -DNDEBUG -Wall -Wextra -I../cpp/src
LDFLAGS  := -lEGL -lGL -lrt -pthread

TARGET := build/rb_bench_llvmpipe
SRCS   := src/main.cpp ../cpp/src/scene.cpp

all: $(TARGET)

$(TARGET): $(SRCS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) -o $@ $(LDFLAGS)

clean:
	rm -rf build

.PHONY: all clean
