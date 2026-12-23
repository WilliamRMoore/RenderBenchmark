CXX      := g++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Wpedantic $(shell pkg-config --cflags sdl2)
LDFLAGS  := $(shell pkg-config --libs sdl2) -lrt -pthread

TARGET := build/rb_host
SRCS   := src/main.cpp src/shm.cpp src/ipc.cpp src/display.cpp
OBJS   := $(patsubst src/%.cpp,build/%.o,$(SRCS))

all: $(TARGET)

$(TARGET): $(OBJS)
	@mkdir -p build
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

build/%.o: src/%.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf build

.PHONY: all clean
