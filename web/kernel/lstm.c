/* The bidirectional LSTM layers of SCNet in WebAssembly SIMD: onnxruntime-web spends half of each chunk in them and
   scales badly over threads (it synchronises at every time step). Here each thread takes whole blocks of sequences,
   so it only synchronises once per layer. Same maths as the ONNX LSTM operator (gates i, o, f, c; zero initial state).
   Built by build.sh into lstm-{relaxed,simd}[-shared].wasm, which are committed. */
#include <stddef.h>
#include <stdint.h>
#include <wasm_simd128.h>

#ifdef __wasm_relaxed_simd__
#define MADD(a, b, c) wasm_f32x4_relaxed_madd(a, b, c)
#else
#define MADD(a, b, c) wasm_f32x4_add(wasm_f32x4_mul(a, b), c)
#endif
#define EXPORT(n) __attribute__((export_name(n)))
#define INLINE static inline __attribute__((always_inline))

typedef struct {
  int32_t next;                 /* the next task (atomic) */
  int32_t tasks, T, B, I, H, lanes;
  const float *x;               /* (T, B, I) */
  float *y;                     /* (T, 2, B, H) */
  const float *w;               /* packed by lstm_pack: per direction, rows in groups of four, then the bias */
} Job;

/* W (2, 4H, I), R (2, 4H, H), b (2, 8H) -> per direction: [4H/4 groups][I+H][4 rows] then 4H bias */
EXPORT("lstm_pack") void lstm_pack(const float *W, const float *R, const float *b, float *out, int I, int H) {
  int rows = 4 * H, cols = I + H;
  for (int d = 0; d < 2; d++) {
    for (int j = 0; j < rows; j++)
      for (int k = 0; k < cols; k++)
        out[(j / 4) * cols * 4 + k * 4 + (j & 3)] = k < I ? W[(d * rows + j) * I + k] : R[(d * rows + j) * H + k - I];
    out += rows * cols;
    for (int j = 0; j < rows; j++) out[j] = b[d * 2 * rows + j] + b[d * 2 * rows + rows + j];
    out += rows;
  }
}

INLINE v128_t vexp(v128_t x) {             /* Cephes expf, relative error about 1e-7 */
  x = wasm_f32x4_min(wasm_f32x4_max(x, wasm_f32x4_splat(-87.f)), wasm_f32x4_splat(87.f));
  v128_t n = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(1.44269504089f)));
  x = MADD(n, wasm_f32x4_splat(-0.693359375f), x);
  x = MADD(n, wasm_f32x4_splat(2.12194440e-4f), x);
  v128_t p = wasm_f32x4_splat(1.9875691500e-4f);
  p = MADD(p, x, wasm_f32x4_splat(1.3981999507e-3f));
  p = MADD(p, x, wasm_f32x4_splat(8.3334519073e-3f));
  p = MADD(p, x, wasm_f32x4_splat(4.1665795894e-2f));
  p = MADD(p, x, wasm_f32x4_splat(1.6666665459e-1f));
  p = MADD(p, x, wasm_f32x4_splat(5.0000001201e-1f));
  p = MADD(p, wasm_f32x4_mul(x, x), wasm_f32x4_add(x, wasm_f32x4_splat(1.f)));
  v128_t e = wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n), wasm_i32x4_splat(127)), 23);
  return wasm_f32x4_mul(p, e);
}
INLINE v128_t vsigmoid(v128_t x) {
  v128_t one = wasm_f32x4_splat(1.f);
  return wasm_f32x4_div(one, wasm_f32x4_add(one, vexp(wasm_f32x4_neg(x))));
}
INLINE v128_t vtanh(v128_t x) {
  v128_t one = wasm_f32x4_splat(1.f), two = wasm_f32x4_splat(2.f);
  return wasm_f32x4_sub(one, wasm_f32x4_div(two, wasm_f32x4_add(vexp(wasm_f32x4_add(x, x)), one)));
}

/* one direction of the sequences [b0, b0 + NV*4). scratch: xh (I+H)*NV vectors, g 4H*NV, c H*NV */
INLINE void block(const Job *j, int dir, int b0, float *scratch, const int NV) {
  const int T = j->T, B = j->B, I = j->I, H = j->H, cols = I + H, rows = 4 * H, L = NV * 4;
  const float *w = j->w + dir * (rows * cols + rows), *bias = w + rows * cols;
  float *xh = scratch, *g = xh + cols * L, *c = g + rows * L;
  float *h = xh + I * L;
  const int real = B - b0 < L ? B - b0 : L;
  for (int i = 0; i < cols * L; i++) xh[i] = 0;
  for (int i = 0; i < H * L; i++) c[i] = 0;
  for (int s = 0; s < T; s++) {
    const int t = dir ? T - 1 - s : s;
    for (int l = 0; l < real; l++) {
      const float *src = j->x + (size_t)(t * B + b0 + l) * I;
      for (int k = 0; k < I; k++) xh[k * L + l] = src[k];
    }
    for (int r = 0; r < rows; r += 4) {                       /* g = [W R] * [x h] + bias, four rows at a time */
      v128_t a[4][2];
      for (int q = 0; q < 4; q++)
        for (int v = 0; v < NV; v++) a[q][v] = wasm_v128_load32_splat(bias + r + q);
      const float *wp = w + (size_t)r * cols, *xp = xh;
      for (int k = 0; k < cols; k++, wp += 4, xp += L) {
        v128_t x0 = wasm_v128_load(xp), x1 = NV > 1 ? wasm_v128_load(xp + 4) : x0;
#define ROW(q) { v128_t s_ = wasm_v128_load32_splat(wp + q); a[q][0] = MADD(s_, x0, a[q][0]); \
        if (NV > 1) a[q][1] = MADD(s_, x1, a[q][1]); }
        ROW(0) ROW(1) ROW(2) ROW(3)
      }
      for (int q = 0; q < 4; q++)
        for (int v = 0; v < NV; v++) wasm_v128_store(g + (r + q) * L + v * 4, a[q][v]);
    }
    for (int u = 0; u < H; u++)
      for (int v = 0; v < NV; v++) {
        const int at = u * L + v * 4;
        v128_t in = vsigmoid(wasm_v128_load(g + at)), out = vsigmoid(wasm_v128_load(g + H * L + at));
        v128_t forget = vsigmoid(wasm_v128_load(g + 2 * H * L + at)), cand = vtanh(wasm_v128_load(g + 3 * H * L + at));
        v128_t cell = MADD(forget, wasm_v128_load(c + at), wasm_f32x4_mul(in, cand));
        wasm_v128_store(c + at, cell);
        wasm_v128_store(h + at, wasm_f32x4_mul(out, vtanh(cell)));
      }
    for (int l = 0; l < real; l++) {
      float *dst = j->y + ((size_t)(t * 2 + dir) * B + b0 + l) * H;
      for (int u = 0; u < H; u++) dst[u] = h[u * L + l];
    }
  }
}
static __attribute__((noinline)) void block1(const Job *j, int d, int b0, float *s) { block(j, d, b0, s, 1); }
static __attribute__((noinline)) void block2(const Job *j, int d, int b0, float *s) { block(j, d, b0, s, 2); }

/* set up a layer: returns nothing, the threads then call lstm_work until no task is left */
EXPORT("lstm_job") void lstm_job(Job *j, const float *x, float *y, const float *w, int T, int B, int I, int H) {
  j->x = x; j->y = y; j->w = w; j->T = T; j->B = B; j->I = I; j->H = H;
  j->lanes = 8;                                        /* two vectors: the fastest of 4, 8 and 12 */
  j->tasks = 2 * ((B + j->lanes - 1) / j->lanes);
  __atomic_store_n(&j->next, 0, __ATOMIC_SEQ_CST);
}
EXPORT("lstm_work") void lstm_work(Job *j, float *scratch) {
  for (;;) {
    int t = __atomic_fetch_add(&j->next, 1, __ATOMIC_SEQ_CST);
    if (t >= j->tasks) return;
    int b0 = (t / 2) * j->lanes, left = j->B - b0, nv = left >= j->lanes ? j->lanes / 4 : (left + 3) / 4;
    if (nv == 1) block1(j, t & 1, b0, scratch);
    else block2(j, t & 1, b0, scratch);
  }
}
