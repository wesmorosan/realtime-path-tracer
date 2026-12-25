// Paired spatial reuse (Lin, Kettunen, Wyman 2026, sec. 3): pixels are matched up, so A borrowing from B
// and B borrowing from A share the same two shifts. The table stores the offset to each pixel's partner.
const int PAIR_SIZE[3] = int[](254, 230, 210);
const int PAIR_START[3] = int[](0, 254 * 254, 254 * 254 + 230 * 230);
ivec2 partner(ivec2 p, uint n) {
    int N = PAIR_SIZE[n];
    ivec2 o = n == 0 ? F.pairOffset0 : n == 1 ? F.pairOffset1 : F.pairOffset2;
    uint f = F.pairFlip >> (3 * n);
    ivec2 s = ivec2((f & 1u) != 0 ? -1 : 1, (f & 2u) != 0 ? -1 : 1), t = p * s;
    if ((f & 4u) != 0) t = t.yx;
    t = (t + o + N * 256) % N; // kept positive: % of a negative integer is undefined in Vulkan
    ivec2 d = ivec2(Pairs(F.pairs).d[PAIR_START[n] + t.y * N + t.x]);
    if ((f & 4u) != 0) d = d.yx;
    return p + d * s;
}
