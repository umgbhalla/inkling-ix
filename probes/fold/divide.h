// x / c, correctly rounded, from r = 1 / c: a guess, its exact remainder, one correction. The sign of a zero is kept.
inline float divide(float x, float c, float r) {
    float q = x * r;
    return copysign(fma(fma(-c, q, x), r, q), x);
}
inline float reciprocal(float b) {
    float y = fast::divide(1.0f, b);
    y = fma(fma(-b, y, 1.0f), y, y);
    return fma(fma(-b, y, 1.0f), y, y);
}
