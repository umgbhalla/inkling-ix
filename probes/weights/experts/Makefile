OUT ?= .
METALFLAGS = -std=metal4.0 -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -ffp-contract=off

all: $(OUT)/expert.metallib $(OUT)/expert

$(OUT)/expert.metallib: gemv.metal read.metal
	xcrun metal $(METALFLAGS) -c gemv.metal -o $(OUT)/expert.air
	xcrun metal $(METALFLAGS) -c read.metal -o $(OUT)/read.air
	xcrun metallib $(OUT)/expert.air $(OUT)/read.air -o $@

$(OUT)/expert: bench.mm
	clang++ -std=c++17 -Wall -Wextra -Werror -O3 -fobjc-arc -framework Foundation -framework Metal $< -o $@
