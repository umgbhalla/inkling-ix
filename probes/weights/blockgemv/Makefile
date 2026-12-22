OUT ?= .
METALFLAGS = -std=metal4.0 -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -ffp-contract=off

all: $(OUT)/gemv.metallib $(OUT)/bench

$(OUT)/gemv.metallib: gemv.metal fixed.metal ../../metal-undoc/blockcode_gemv.metal
	xcrun metal $(METALFLAGS) -c $< -o $(OUT)/gemv.air
	xcrun metallib $(OUT)/gemv.air -o $@

$(OUT)/pack.o: ../blockpack/blockpack.c
	clang -Wall -Wextra -Werror -std=c11 -O3 -c $< -o $@

$(OUT)/bench: bench.mm fixed.h sweep.h $(OUT)/pack.o
	clang++ -Wall -Wextra -Werror -std=c++17 -O3 -ffp-contract=off -fobjc-arc -framework Foundation -framework Metal bench.mm $(OUT)/pack.o -o $@
