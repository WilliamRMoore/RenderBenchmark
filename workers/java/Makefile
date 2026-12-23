OUT_DIR := build
SRC := $(wildcard src/*.java)

.PHONY: all clean

all: $(OUT_DIR)/.compiled

$(OUT_DIR)/.compiled: $(SRC)
	@mkdir -p $(OUT_DIR)
	javac --release 25 --add-modules jdk.incubator.vector -d $(OUT_DIR) $(SRC)
	@touch $(OUT_DIR)/.compiled

clean:
	rm -rf $(OUT_DIR)
