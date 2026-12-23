CC ?= gcc
LUAJIT_CFLAGS ?= $(shell pkg-config --cflags luajit 2>/dev/null || echo "-I/usr/include/luajit-2.1")
CFLAGS := -O3 -march=native -Wall -Wextra -fPIC -shared -pthread -D'_Alignas(x)=__attribute__((aligned(x)))' $(LUAJIT_CFLAGS)
LDFLAGS := -shared -pthread -lrt

TARGET := native/rb_native.so
SRC := native/rb_native.c

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC) ../../protocol/rb_protocol.h
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDFLAGS)

clean:
	rm -f $(TARGET)
