CC = clang
CFLAGS = -O3 -std=c11 -Wall -Wextra -Werror
OUT ?= .

$(OUT)/blockpack.dylib: blockpack.c
	$(CC) $(CFLAGS) -dynamiclib $< -o $@
