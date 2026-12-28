// Q4 [S]. Each pair of adjacent rows belongs to one slot. Both sums follow
// the original chain order and both are rounded before the activation.
    if (tid % 16 == 0) {
        float g = 0, u = 0;
        for (uint i = 0; i < 8; i++) {
            g += part[tid + i];
            u += part[tid + 8 + i];
        }
        g = bf(g);
        u = bf(u);
        uint i = out / 2;
        y[i] = bf(4 * tanh(g / 4) * sigmoid(g) * 25 * tanh(u / 25) * gamma[i / 1152]);
    }
}
