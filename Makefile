CC      ?= cc
CFLAGS  ?= -std=c99 -O3 -Wall -Wextra -Werror
INCLUDE := -Iinclude

.PHONY: all verify standalone examples clean

all: bf16wind

bf16wind: src/bf16wind.c $(wildcard include/*.h)
	$(CC) $(CFLAGS) $(INCLUDE) -o $@ src/bf16wind.c

# Run every header's own checks.
verify: bf16wind
	./bf16wind verify

# Prove each header compiles ALONE, in an empty directory, with nothing else
# present. This is the property that lets a reader drop one file into their own
# project and have it work.
standalone:
	@set -e; for h in include/*.h; do \
	  n=$$(basename $$h); t=$$(mktemp -d); \
	  cp $$h $$t/; \
	  printf '#include "%s"\nint main(void){return 0;}\n' $$n > $$t/tu.c; \
	  ( cd $$t && $(CC) $(CFLAGS) -c tu.c -o tu.o ); \
	  echo "standalone OK  $$n"; rm -rf $$t; \
	done

# Build and run the smallest program that uses each header. Each one exits
# non-zero if the property it shows stops holding.
examples:
	@set -e; for c in examples/*_example.c; do \
	  n=$$(basename $$c .c); \
	  $(CC) $(CFLAGS) $(INCLUDE) -o $$n $$c; ./$$n; rm -f $$n; \
	done

clean:
	rm -f bf16wind *_example measure_argmax measure_tier_gemv
