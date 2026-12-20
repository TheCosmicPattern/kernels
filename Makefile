CC      ?= cc
CFLAGS  ?= -std=c99 -O3 -Wall -Wextra -Werror
PYTHON  ?= python3
INCLUDE := -Iinclude
TOOLS   := measure_argmax measure_tier_gemv measure_safetensors_locate

.PHONY: all verify standalone examples tools check-tools clean

all: bf16wind

bf16wind: src/bf16wind.c src/tensor_file.h $(wildcard include/*.h)
	$(CC) $(CFLAGS) $(INCLUDE) -o $@ src/bf16wind.c

verify: bf16wind
	./bf16wind verify

# Each computation header must compile without the rest of this repository.
standalone:
	@set -e; for h in include/*.h; do \
	  n=$$(basename $$h); t=$$(mktemp -d); \
	  cp $$h $$t/; \
	  printf '#include "%s"\nint main(void){return 0;}\n' $$n > $$t/tu.c; \
	  ( cd $$t && $(CC) $(CFLAGS) -c tu.c -o tu.o ); \
	  echo "standalone OK  $$n"; rm -rf $$t; \
	done

examples:
	@set -e; for c in examples/*_example.c; do \
	  n=$$(basename $$c .c); \
	  $(CC) $(CFLAGS) $(INCLUDE) -o $$n $$c; ./$$n; rm -f $$n; \
	done

tools: $(TOOLS)

$(TOOLS): %: tools/%.c src/tensor_file.h $(wildcard include/*.h)
	$(CC) $(CFLAGS) $(INCLUDE) -o $@ $<

# Standard-library fixtures exercise the real executables, without model files.
check-tools: bf16wind tools
	"$(PYTHON)" -B tools/check_file_tools.py

clean:
	rm -f bf16wind *_example $(TOOLS)
	rm -rf bf16wind.dSYM $(addsuffix .dSYM,$(TOOLS))
