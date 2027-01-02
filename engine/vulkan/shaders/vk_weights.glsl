// Weight-row dequant.  Include after declaring `buffer W { uint w[]; };`.

void get_scale_min_k4(uint scales_off, int j, out uint d, out uint m) {
    if (j < 4) {
        d = u8_at(w, scales_off, uint(j)) & 63u;
        m = u8_at(w, scales_off, uint(j + 4)) & 63u;
    } else {
        d = (u8_at(w, scales_off, uint(j + 4)) & 15u) | ((u8_at(w, scales_off, uint(j - 4)) >> 6) << 4);
        m = (u8_at(w, scales_off, uint(j + 4)) >> 4) | ((u8_at(w, scales_off, uint(j)) >> 6) << 4);
    }
}

float dequant_at(uint row_off, int type, int n_in, int i) {
    if (type == 0) {
        return uintBitsToFloat(w[(row_off >> 2) + uint(i)]);
    }
    if (type == 1) return f16_at(w, row_off, uint(i));
    if (type == 30) return bf16_at(w, row_off, uint(i));
    if (type == 8) {
        int nb = i / 32, j = i - nb * 32;
        uint b = row_off + uint(nb) * 34u;
        return f16_at(w, b, 0u) * float(i8_at(w, b + 2u, uint(j)));
    }
    if (type == 2) {
        int nb = i / 32, j = i - nb * 32;
        uint b = row_off + uint(nb) * 18u;
        uint qs = u8_at(w, b + 2u, uint(j & 15));
        int q = (j < 16) ? int(qs & 15u) - 8 : int(qs >> 4) - 8;
        return f16_at(w, b, 0u) * float(q);
    }
    if (type == 6) {
        int nb = i / 32, j = i - nb * 32;
        uint b = row_off + uint(nb) * 22u;
        uint qh = u8_at(w, b + 2u, 0u) | (u8_at(w, b + 2u, 1u) << 8) | (u8_at(w, b + 2u, 2u) << 16) |
                  (u8_at(w, b + 2u, 3u) << 24);
        uint qs = u8_at(w, b + 6u, uint(j & 15));
        int q;
        if (j < 16) q = int((qs & 15u) | (((qh >> uint(j)) << 4) & 16u)) - 16;
        else q = int((qs >> 4) | ((qh >> uint(j + 12)) & 16u)) - 16;
        return f16_at(w, b, 0u) * float(q);
    }
    if (type == 20) {
        int nb = i / 32, j = i - nb * 32;
        uint b = row_off + uint(nb) * 18u;
        uint qs = u8_at(w, b + 2u, uint(j & 15));
        int q = (j < 16) ? iq4nl_value(qs & 15u) : iq4nl_value(qs >> 4);
        return f16_at(w, b, 0u) * float(q);
    }
    if (type == 12) {
        int nb = i / 256, j = i - nb * 256;
        uint b = row_off + uint(nb) * 144u;
        float d = f16_at(w, b, 0u), dmin = f16_at(w, b, 1u);
        int g = j / 32;
        uint sc, m;
        get_scale_min_k4(b + 4u, g, sc, m);
        int within = j - (j / 64) * 64;
        uint qs = u8_at(w, b + 16u, uint((j / 64) * 32 + (within & 31)));
        int q = (within < 32) ? int(qs & 15u) : int(qs >> 4);
        return d * float(sc) * float(q) - dmin * float(m);
    }
    if (type == 13) {
        int nb = i / 256, j = i - nb * 256;
        uint b = row_off + uint(nb) * 176u;
        float d = f16_at(w, b, 0u), dmin = f16_at(w, b, 1u);
        int g = j / 32;
        uint sc, m;
        get_scale_min_k4(b + 4u, g, sc, m);
        int chunk = j / 64;
        int within = j - chunk * 64;
        uint ql = u8_at(w, b + 48u, uint(chunk * 32 + (within & 31)));
        uint qh = u8_at(w, b + 16u, uint(within & 31));
        uint u1 = 1u << uint(chunk * 2);
        uint u2 = 2u << uint(chunk * 2);
        int q;
        if (within < 32) q = int(ql & 15u) + (((qh & u1) != 0u) ? 16 : 0);
        else q = int(ql >> 4) + (((qh & u2) != 0u) ? 16 : 0);
        return d * float(sc) * float(q) - dmin * float(m);
    }
    if (type == 14) {
        int nb = i / 256, j = i - nb * 256;
        uint b = row_off + uint(nb) * 210u;
        float d = f16_at(w, b + 208u, 0u);
        int n128 = j / 128;
        int l = j - n128 * 128;
        uint ql_off = b + uint(n128) * 64u;
        uint qh_off = b + 128u + uint(n128) * 32u;
        uint sc_off = b + 192u + uint(n128) * 8u;
        int lane = l & 31;
        int which = l / 32;
        int is = lane / 16;
        int q;
        if (which == 0) q = int((u8_at(w, ql_off, uint(lane)) & 15u) | (((u8_at(w, qh_off, uint(lane)) >> 0) & 3u) << 4)) - 32;
        else if (which == 1) q = int((u8_at(w, ql_off, uint(lane + 32)) & 15u) | (((u8_at(w, qh_off, uint(lane)) >> 2) & 3u) << 4)) - 32;
        else if (which == 2) q = int((u8_at(w, ql_off, uint(lane)) >> 4) | (((u8_at(w, qh_off, uint(lane)) >> 4) & 3u) << 4)) - 32;
        else q = int((u8_at(w, ql_off, uint(lane + 32)) >> 4) | (((u8_at(w, qh_off, uint(lane)) >> 6) & 3u) << 4)) - 32;
        int sc = i8_at(w, sc_off, uint(is + which * 2));
        return d * float(sc) * float(q);
    }
    if (type == 11) {
        int nb = i / 256, j = i - nb * 256;
        uint b = row_off + uint(nb) * 110u;
        float d = f16_at(w, b + 108u, 0u);
        uint scales_off = b + 96u;
        uint aux0 = u8_at(w, scales_off, 0u) | (u8_at(w, scales_off, 1u) << 8) | (u8_at(w, scales_off, 2u) << 16) |
                    (u8_at(w, scales_off, 3u) << 24);
        uint aux1 = u8_at(w, scales_off, 4u) | (u8_at(w, scales_off, 5u) << 8) | (u8_at(w, scales_off, 6u) << 16) |
                    (u8_at(w, scales_off, 7u) << 24);
        uint tmp = u8_at(w, scales_off, 8u) | (u8_at(w, scales_off, 9u) << 8) | (u8_at(w, scales_off, 10u) << 16) |
                   (u8_at(w, scales_off, 11u) << 24);
        uint kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
        uint a2 = ((aux0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        uint a3 = ((aux1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        uint a0 = (aux0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
        uint a1 = (aux1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
        int is = j / 16;
        uint scw = is < 4 ? a0 : is < 8 ? a1 : is < 12 ? a2 : a3;
        int sc = int((scw >> (8 * (is & 3))) & 255u) - 32;
        int n128 = j / 128;
        int rem = j - n128 * 128;
        int shift = (rem / 32) * 2;
        int l = rem & 31;
        uint qs = u8_at(w, b + 32u, uint(n128 * 32 + l));
        int q2 = int((qs >> uint(shift)) & 3u);
        uint hm = u8_at(w, b, uint(l));
        int q = q2 - (((hm & (1u << uint(n128 * 4 + rem / 32))) != 0u) ? 0 : 4);
        return d * float(sc) * float(q);
    }
    if (type == 10) {
        int nb = i / 256, j = i - nb * 256;
        uint b = row_off + uint(nb) * 84u;
        float d = f16_at(w, b + 80u, 0u), dmin = f16_at(w, b + 82u, 1u);
        int n128 = j / 128;
        int rem = j - n128 * 128;
        int grp = rem / 32;
        int sub = (rem % 32) / 16;
        int l = rem % 16;
        int is = n128 * 8 + grp * 2 + sub;
        uint sc = u8_at(w, b, uint(is));
        float dl = d * float(sc & 15u), ml = dmin * float(sc >> 4);
        uint q = u8_at(w, b + 16u, uint(n128 * 32 + sub * 16 + l));
        int qv = int((q >> uint(grp * 2)) & 3u);
        return dl * float(qv) - ml;
    }
    if (type == 23) {
        int nb = i / 256, j = i - nb * 256;
        uint b = row_off + uint(nb) * 136u;
        float d = f16_at(w, b, 0u);
        uint scales_h = u16_at(w, b + 2u, 0u);
        int ib = j / 32;
        uint sl = u8_at(w, b + 4u, uint(ib / 2));
        int ls = int((sl >> (4 * (ib % 2))) & 15u) | int(((scales_h >> (2 * ib)) & 3u) << 4);
        float dl = d * float(ls - 32);
        int jj = j - ib * 32;
        uint qs = u8_at(w, b + 8u, uint(ib * 16 + (jj & 15)));
        int q = (jj < 16) ? iq4nl_value(qs & 15u) : iq4nl_value(qs >> 4);
        return dl * float(q);
    }
    return 0.0;
}
