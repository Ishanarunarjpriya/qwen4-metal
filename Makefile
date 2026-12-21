CC      = clang
CFLAGS  = -DACCELERATE_NEW_LAPACK -O2 -g -Wall -Wextra -Wpointer-arith -Wno-unused-parameter -std=c11 -Ibuild
OBJCFLAGS = -O2 -g -Wall -fobjc-arc
LDFLAGS = -framework Metal -framework Foundation -framework CoreML -framework Accelerate

OBJ = build/main.o build/gguf.o build/quant.o build/model.o build/forward.o build/gpu.o build/metal.o build/tokenizer.o \
      build/json.o build/chat.o build/server.o build/ane.o build/dflash.o build/spec_budget.o

q4m: $(OBJ)
	$(CC) $(OBJ) $(LDFLAGS) -o $@

build/%.o: src/%.c src/*.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/%.o: src/%.m src/*.h | build
	$(CC) $(OBJCFLAGS) -Ibuild -c $< -o $@

# the shaders are compiled at run time, so their source (tables first) is embedded as a byte array
build/kernels_full.metal: src/kernels.metal src/quant_tables.h | build
	sed -e 's/static const uint8_t/constant uchar/' -e 's/static const int8_t/constant char/' \
	    -e 's/static const uint32_t/constant uint/' -e '/#include <stdint.h>/d' -e '/#pragma once/d' \
	    src/quant_tables.h > $@
	grep -v '#include "quant_tables_metal.h"' src/kernels.metal >> $@

build/kernels_src.h: build/kernels_full.metal
	cd build && xxd -i kernels_full.metal > kernels_src.h

build/metal.o: build/kernels_src.h

# the browser page is embedded in the server binary
build/web_src.h: web/index.html | build
	xxd -i web/index.html > $@

build/server.o: build/web_src.h

build:
	mkdir -p build

clean:
	rm -rf build q4m

.PHONY: clean

# tests link ggml from the llama.cpp build as the reference implementation
LLAMA   = ../llama.cpp
GGML_INC = -I$(LLAMA)/ggml/include
GGML_LIBS = $(LLAMA)/build/ggml/src/libggml-base.a -lc++

build/test_quant: tests/test_quant.c src/quant.c src/gguf.c src/*.h | build
	$(CC) $(CFLAGS) $(GGML_INC) tests/test_quant.c src/quant.c src/gguf.c $(GGML_LIBS) -o $@

# prints one metadata string (for example the chat template)
build/gguf_str: tools/gguf_str.c src/gguf.c src/*.h | build
	$(CC) $(CFLAGS) tools/gguf_str.c src/gguf.c -o $@

build/test_budget: tests/test_budget.c src/spec_budget.c src/spec_budget.h | build
	$(CC) $(CFLAGS) tests/test_budget.c src/spec_budget.c -o $@

test: build/test_quant build/test_budget
	./build/test_quant
	./build/test_budget

.PHONY: test
