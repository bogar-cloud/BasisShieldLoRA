CXXFLAGS ?= -O2
BUILD_DIR ?= build-make
COMPILE = $(CXX) $(CPPFLAGS) -Iinclude $(CXXFLAGS) -std=c++20 -Wall -Wextra -Wpedantic
COMMON = src/plain_lora.cpp
HEADER = include/plain_lora.hpp

.PHONY: all test demo
all: $(BUILD_DIR)/plain_lora_demo $(BUILD_DIR)/plain_lora_test

$(BUILD_DIR):
	mkdir -p "$@"

$(BUILD_DIR)/plain_lora_demo: src/demo.cpp $(COMMON) $(HEADER) | $(BUILD_DIR)
	$(COMPILE) src/demo.cpp $(COMMON) $(LDFLAGS) $(LDLIBS) -o "$@"

$(BUILD_DIR)/plain_lora_test: tests/plain_lora_test.cpp $(COMMON) $(HEADER) | $(BUILD_DIR)
	$(COMPILE) tests/plain_lora_test.cpp $(COMMON) $(LDFLAGS) $(LDLIBS) -o "$@"

test: $(BUILD_DIR)/plain_lora_test
	"$<"

demo: $(BUILD_DIR)/plain_lora_demo
	"$<"
