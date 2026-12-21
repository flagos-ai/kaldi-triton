// Operator-level test for the batch-converted Ascend 3-layer (npu_rt) Triton
// AOT libraries: softmax, reduction, compress, copy_ops, mat_copy_ext,
// vec_rowcol, ivector (cudafeat), chain_hmm (chain).
//
// Usage: test_npu_rt_ops2 <module> <path-to-.so> [<module> <so> ...]
// Each module is dlopen'ed (RTLD_NOW|RTLD_LOCAL).  Passing several pairs in
// one process exercises the multi-.so interposition scenario.
//
// Build/run via run-npu-rt-test2.sh.
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <string>
#include <dlfcn.h>

#include "runtime/runtime/rt.h"

#define RT_CHECK(expr) do { rtError_t _e = (expr); if (_e != RT_ERROR_NONE) { \
  std::fprintf(stderr, "FAIL rt %s -> 0x%x\n", #expr, (unsigned)_e); \
  std::exit(2); } } while (0)

typedef void CUstream_t2;
#define STREAM0 ((void*)nullptr)

static int g_pass = 0, g_fail = 0;

static void report(const char* name, double maxdiff, double tol, int n) {
  bool ok = maxdiff <= tol;
  if (ok) ++g_pass; else ++g_fail;
  std::printf("  [%s] %-34s maxdiff=%.3e tol=%.1e (n=%d)\n",
              ok ? "PASS" : "FAIL", name, maxdiff, tol, n);
}

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  void alloc(size_t n) {
    bytes = n;
    RT_CHECK(rtMalloc(&ptr, n, RT_MEMORY_HBM, 0));
  }
  void to_device(const void* host, size_t n) {
    RT_CHECK(rtMemcpy(ptr, n, host, n, RT_MEMCPY_HOST_TO_DEVICE));
  }
  void to_host(void* host, size_t n) {
    RT_CHECK(rtMemcpy(host, n, ptr, n, RT_MEMCPY_DEVICE_TO_HOST));
  }
  ~DevBuf() { if (ptr) rtFree(ptr); }
};

static float frand(unsigned& seed) {
  seed = seed * 1664525u + 1013904223u;
  return (float)(int)(seed >> 8) / (float)(1 << 23) * 2.0f - 1.0f;
}

template <typename T>
static void* sym(void* h, const char* name) {
  void* p = dlsym(h, name);
  if (!p) { std::fprintf(stderr, "dlsym failed: %s\n", name); std::exit(2); }
  return p;
}

// round-to-nearest-even of double (default FP rounding mode)
static double rne(double x) { return std::nearbyint(x); }

// ---------------------------------------------------------------------------
// softmax
// ---------------------------------------------------------------------------

typedef void (*Fn_sm)(float*, const float*, int, int, int, int, void*);
typedef void (*Fn_sm3)(float*, const float*, const float*, int, int, int, int, int, void*);
typedef void (*Fn_sm3b)(float*, const float*, const float*, int, int, int, int, int, void*);
typedef void (*Fn_norm)(float*, const float*, int, int, int, int, float, int, void*);

static void test_softmax(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  auto softmax = (Fn_sm)sym<void*>(h, "triton_softmax_f32");
  auto log_softmax = (Fn_sm)sym<void*>(h, "triton_log_softmax_f32");
  auto diff_softmax = (Fn_sm3)sym<void*>(h, "triton_diff_softmax_f32");
  auto diff_log_softmax = (Fn_sm3b)sym<void*>(h, "triton_diff_log_softmax_f32");
  auto normalize = (Fn_norm)sym<void*>(h, "triton_normalize_per_row_f32");

  struct Shape { int rows, cols, stride; };
  const Shape shapes[] = {{1, 1, 1}, {4, 7, 7}, {33, 71, 72}, {128, 256, 256}};
  unsigned seed = 11;

  for (const Shape& s : shapes) {
    int span = s.rows * s.stride;
    // softmax / log_softmax
    for (int which = 0; which < 2; ++which) {
      std::vector<float> x(span, 0.0f), ref(s.rows * s.cols), out(span, 0.0f);
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        x[i * s.stride + j] = frand(seed) * 4.0f;
      for (int i = 0; i < s.rows; ++i) {
        double mx = -1e30;
        for (int j = 0; j < s.cols; ++j) mx = std::max(mx, (double)x[i * s.stride + j]);
        double se = 0;
        for (int j = 0; j < s.cols; ++j) se += std::exp((double)x[i * s.stride + j] - mx);
        for (int j = 0; j < s.cols; ++j) {
          double e = std::exp((double)x[i * s.stride + j] - mx);
          ref[i * s.cols + j] = which ? (float)((double)x[i * s.stride + j] - mx - std::log(se))
                                      : (float)(e / se);
        }
      }
      DevBuf bx, by; bx.alloc(span * 4); by.alloc(span * 4);
      bx.to_device(x.data(), span * 4); by.to_device(out.data(), span * 4);
      if (which) log_softmax((float*)by.ptr, (const float*)bx.ptr, s.rows, s.cols, s.stride, s.stride, STREAM0);
      else softmax((float*)by.ptr, (const float*)bx.ptr, s.rows, s.cols, s.stride, s.stride, STREAM0);
      by.to_host(out.data(), span * 4);
      double md = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        md = std::max(md, std::fabs((double)out[i * s.stride + j] - ref[i * s.cols + j]));
      char nm[64]; std::snprintf(nm, 64, "%s %dx%d s=%d", which ? "log_softmax" : "softmax",
                                 s.rows, s.cols, s.stride);
      report(nm, md, 1e-5, s.rows * s.cols);
    }
    // diff_softmax: out = v * (d - dot)
    {
      std::vector<float> v(span, 0.0f), d(span, 0.0f), out(span, 0.0f), ref(s.rows * s.cols);
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j) {
        v[i * s.stride + j] = (float)std::fabs(frand(seed));
        d[i * s.stride + j] = frand(seed);
      }
      for (int i = 0; i < s.rows; ++i) {
        double dot = 0;
        for (int j = 0; j < s.cols; ++j) dot += (double)v[i * s.stride + j] * d[i * s.stride + j];
        for (int j = 0; j < s.cols; ++j)
          ref[i * s.cols + j] = (float)((double)v[i * s.stride + j] * ((double)d[i * s.stride + j] - dot));
      }
      DevBuf bv, bd, bo; bv.alloc(span * 4); bd.alloc(span * 4); bo.alloc(span * 4);
      bv.to_device(v.data(), span * 4); bd.to_device(d.data(), span * 4); bo.to_device(out.data(), span * 4);
      diff_softmax((float*)bo.ptr, (const float*)bv.ptr, (const float*)bd.ptr,
                   s.rows, s.cols, s.stride, s.stride, s.stride, STREAM0);
      bo.to_host(out.data(), span * 4);
      double md = 0, rm = 1e-30;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j) {
        md = std::max(md, std::fabs((double)out[i * s.stride + j] - ref[i * s.cols + j]));
        rm = std::max(rm, std::fabs((double)ref[i * s.cols + j]));
      }
      char nm[64]; std::snprintf(nm, 64, "diff_softmax %dx%d", s.rows, s.cols);
      report(nm, md / rm, 2e-4, s.rows * s.cols);
    }
    // diff_log_softmax: in_deriv = d - exp(ov) * sum_d
    {
      std::vector<float> ov(span, 0.0f), d(span, 0.0f), out(span, 0.0f), ref(s.rows * s.cols);
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j) {
        ov[i * s.stride + j] = frand(seed) * 3.0f - 4.0f;   // log-softmax range
        d[i * s.stride + j] = frand(seed);
      }
      for (int i = 0; i < s.rows; ++i) {
        double sd = 0;
        for (int j = 0; j < s.cols; ++j) sd += d[i * s.stride + j];
        for (int j = 0; j < s.cols; ++j)
          ref[i * s.cols + j] = (float)((double)d[i * s.stride + j] -
                                        std::exp((double)ov[i * s.stride + j]) * sd);
      }
      DevBuf bo, bd, bi; bo.alloc(span * 4); bd.alloc(span * 4); bi.alloc(span * 4);
      bo.to_device(ov.data(), span * 4); bd.to_device(d.data(), span * 4); bi.to_device(out.data(), span * 4);
      diff_log_softmax((float*)bi.ptr, (const float*)bo.ptr, (const float*)bd.ptr,
                       s.rows, s.cols, s.stride, s.stride, s.stride, STREAM0);
      bi.to_host(out.data(), span * 4);
      double md = 0, rm = 1e-30;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j) {
        md = std::max(md, std::fabs((double)out[i * s.stride + j] - ref[i * s.cols + j]));
        rm = std::max(rm, std::fabs((double)ref[i * s.cols + j]));
      }
      char nm[64]; std::snprintf(nm, 64, "diff_log_softmax %dx%d", s.rows, s.cols);
      report(nm, md / rm, 2e-4, s.rows * s.cols);
    }
    // normalize_per_row
    for (int als = 0; als <= 1; ++als) {
      if (s.cols + als > s.stride) continue;   // need out width cols+als
      float target_rms = 1.5f;
      std::vector<float> x(span, 0.0f), out(span, -9.0f), ref(s.rows * (s.cols + als));
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        x[i * s.stride + j] = frand(seed);
      const double floor_ = 1.35525271560688e-20;  // 2^-66
      for (int i = 0; i < s.rows; ++i) {
        double sq = 0;
        for (int j = 0; j < s.cols; ++j) sq += (double)x[i * s.stride + j] * x[i * s.stride + j];
        double norm = sq / ((double)s.cols * target_rms * target_rms);
        norm = std::max(norm, floor_);
        double stddev_div = std::sqrt(norm);
        double scale = 1.0 / stddev_div;
        for (int j = 0; j < s.cols; ++j)
          ref[i * (s.cols + als) + j] = (float)((double)x[i * s.stride + j] * scale);
        if (als) ref[i * (s.cols + als) + s.cols] = (float)std::log(stddev_div * target_rms);
      }
      DevBuf bx, by; bx.alloc(span * 4); by.alloc(span * 4);
      bx.to_device(x.data(), span * 4); by.to_device(out.data(), span * 4);
      normalize((float*)by.ptr, (const float*)bx.ptr, s.rows, s.cols, s.stride, s.stride,
                target_rms, als, STREAM0);
      by.to_host(out.data(), span * 4);
      double md = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols + als; ++j)
        md = std::max(md, std::fabs((double)out[i * s.stride + j] - ref[i * (s.cols + als) + j]));
      char nm[64]; std::snprintf(nm, 64, "normalize als=%d %dx%d", als, s.rows, s.cols);
      report(nm, md, 1e-5, s.rows * s.cols);
    }
  }

  // bench: softmax 128x256
  {
    const int rows = 128, cols = 256, span = rows * cols, ITER = 2000;
    std::vector<float> x(span, 0.5f), out(span, 0.0f);
    DevBuf bx, by; bx.alloc(span * 4); by.alloc(span * 4);
    bx.to_device(x.data(), span * 4);
    for (int i = 0; i < 100; ++i)
      softmax((float*)by.ptr, (const float*)bx.ptr, rows, cols, cols, cols, STREAM0);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < ITER; ++i)
      softmax((float*)by.ptr, (const float*)bx.ptr, rows, cols, cols, cols, STREAM0);
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITER;
    std::printf("  [bench] softmax 128x256 sync-per-call: %.2f us/call (%d iters)\n", us, ITER);
  }
}

// ---------------------------------------------------------------------------
// reduction  (5 kernels + 3 host impls)
// ---------------------------------------------------------------------------

typedef void (*Fn_red_mat)(float*, const float*, int, int, int, void*);
typedef void (*Fn_red_host)(float*, const float*, float, float, int, int, int, void*);
typedef void (*Fn_vec_minmax)(float*, const float*, int, void*);
typedef void (*Fn_vec_sum)(float*, const float*, int, void*);

static void test_reduction(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  auto sum_mat = (Fn_red_mat)sym<void*>(h, "triton_sum_mat_cols_f32");
  auto max_mat = (Fn_red_mat)sym<void*>(h, "triton_max_mat_cols_f32");
  auto min_mat = (Fn_red_mat)sym<void*>(h, "triton_min_mat_cols_f32");
  auto add_row_sum = (Fn_red_host)sym<void*>(h, "triton_add_row_sum_mat_f32");
  auto add_col_sum = (Fn_red_host)sym<void*>(h, "triton_add_col_sum_mat_f32");
  auto vec_sum = (Fn_vec_sum)sym<void*>(h, "triton_vec_sum_f32");
  auto vec_min = (Fn_vec_minmax)sym<void*>(h, "triton_vec_min_f32");
  auto vec_max = (Fn_vec_minmax)sym<void*>(h, "triton_vec_max_f32");

  struct Shape { int rows, cols, stride; };
  const Shape shapes[] = {{1, 1, 1}, {64, 64, 64}, {33, 71, 72}, {128, 256, 256}};
  unsigned seed = 21;

  for (const Shape& s : shapes) {
    int span = s.rows * s.stride;
    std::vector<float> m(span, 0.0f);
    for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
      m[i * s.stride + j] = frand(seed) * 3.0f;

    // sum / max / min per row (result has ROWS entries)
    for (int op = 0; op < 3; ++op) {
      std::vector<float> res(s.rows, 0.0f), ref(s.rows);
      for (int i = 0; i < s.rows; ++i) {
        double v = op == 0 ? 0.0 : (op == 1 ? -1e30 : 1e30);
        for (int j = 0; j < s.cols; ++j) {
          double x = m[i * s.stride + j];
          if (op == 0) v += x; else if (op == 1) v = std::max(v, x); else v = std::min(v, x);
        }
        ref[i] = (float)v;
      }
      DevBuf bm, br; bm.alloc(span * 4); br.alloc(s.rows * 4);
      bm.to_device(m.data(), span * 4); br.to_device(res.data(), s.rows * 4);
      if (op == 0) sum_mat((float*)br.ptr, (const float*)bm.ptr, s.rows, s.cols, s.stride, STREAM0);
      else if (op == 1) max_mat((float*)br.ptr, (const float*)bm.ptr, s.rows, s.cols, s.stride, STREAM0);
      else min_mat((float*)br.ptr, (const float*)bm.ptr, s.rows, s.cols, s.stride, STREAM0);
      br.to_host(res.data(), s.rows * 4);
      double md = 0;
      for (int i = 0; i < s.rows; ++i) md = std::max(md, std::fabs((double)res[i] - ref[i]));
      char nm[64]; std::snprintf(nm, 64, "%s_mat_cols %dx%d",
                                 op == 0 ? "sum" : op == 1 ? "max" : "min", s.rows, s.cols);
      report(nm, md, 1e-4 * std::max(1.0, (double)s.cols), s.rows);
    }

    // host impls: result[k] = alpha * sum + beta * old
    for (int op = 0; op < 2; ++op) {
      int rn = op == 0 ? s.cols : s.rows;   // add_row_sum -> per col; add_col_sum -> per row
      std::vector<float> res(rn), out(rn), ref(rn);
      for (int i = 0; i < rn; ++i) { res[i] = frand(seed); ref[i] = res[i]; }
      for (int k = 0; k < rn; ++k) {
        double sum = 0;
        if (op == 0) { for (int r = 0; r < s.rows; ++r) sum += m[r * s.stride + k]; }
        else         { for (int c = 0; c < s.cols; ++c) sum += m[k * s.stride + c]; }
        ref[k] = (float)(0.7 * sum + 2.0 * ref[k]);
      }
      DevBuf bm, br; bm.alloc(span * 4); br.alloc(rn * 4);
      bm.to_device(m.data(), span * 4); br.to_device(res.data(), rn * 4);
      if (op == 0) add_row_sum((float*)br.ptr, (const float*)bm.ptr, 0.7f, 2.0f, s.rows, s.cols, s.stride, STREAM0);
      else add_col_sum((float*)br.ptr, (const float*)bm.ptr, 0.7f, 2.0f, s.rows, s.cols, s.stride, STREAM0);
      br.to_host(out.data(), rn * 4);
      double md = 0;
      for (int i = 0; i < rn; ++i) md = std::max(md, std::fabs((double)out[i] - ref[i]));
      char nm[64]; std::snprintf(nm, 64, "add_%s_sum_mat %dx%d",
                                 op == 0 ? "row" : "col", s.rows, s.cols);
      report(nm, md, 1e-4 * std::max(1.0, (double)s.cols), rn);
    }
  }

  // vec_sum (host impl, ACCUMULATES into result[0])
  const int dims[] = {1, 33, 1024};
  for (int n : dims) {
    std::vector<float> v(n), out(1);
    for (int i = 0; i < n; ++i) v[i] = frand(seed);
    float init = 3.25f;
    DevBuf bv, br; bv.alloc(n * 4); br.alloc(4);
    bv.to_device(v.data(), n * 4); br.to_device(&init, 4);
    vec_sum((float*)br.ptr, (const float*)bv.ptr, n, STREAM0);
    br.to_host(out.data(), 4);
    double ref = init;
    for (int i = 0; i < n; ++i) ref += v[i];
    char nm[64]; std::snprintf(nm, 64, "vec_sum accumulate n=%d", n);
    report(nm, std::fabs((double)out[0] - ref), 1e-4 * n, 1);
  }
  // vec_min / vec_max (atomic kernels; result pre-filled +/-inf)
  for (int n : dims) {
    std::vector<float> v(n), out(1);
    for (int i = 0; i < n; ++i) v[i] = frand(seed);
    float rmin = (float)1e30, rmax = (float)-1e30;
    for (int i = 0; i < n; ++i) { rmin = std::min(rmin, v[i]); rmax = std::max(rmax, v[i]); }
    DevBuf bv, br; bv.alloc(n * 4); br.alloc(4);
    bv.to_device(v.data(), n * 4);
    br.to_device(&rmin, 4);
    vec_min((float*)br.ptr, (const float*)bv.ptr, n, STREAM0);
    br.to_host(out.data(), 4);
    double md = std::fabs((double)out[0] - rmin);
    char nm[64]; std::snprintf(nm, 64, "vec_min n=%d", n);
    report(nm, md, 0.0, 1);
    br.to_device(&rmax, 4);
    vec_max((float*)br.ptr, (const float*)bv.ptr, n, STREAM0);
    br.to_host(out.data(), 4);
    md = std::fabs((double)out[0] - rmax);
    std::snprintf(nm, 64, "vec_max n=%d", n);
    report(nm, md, 0.0, 1);
  }
}

// ---------------------------------------------------------------------------
// compress / uncompress
// ---------------------------------------------------------------------------

typedef void (*Fn_csign)(const float*, int, int, int, uint8_t*, int, void*);
typedef void (*Fn_cint8)(const float*, int, int, int, int8_t*, int, float, void*);
typedef void (*Fn_cu8)(const float*, int, int, int, uint8_t*, int, float, void*);
typedef void (*Fn_cint16)(const float*, int, int, int, int16_t*, int, float, void*);
typedef void (*Fn_uc8)(float*, int, int, int, const int8_t*, int, float, void*);
typedef void (*Fn_uu8)(float*, int, int, int, const uint8_t*, int, float, void*);
typedef void (*Fn_uc16)(float*, int, int, int, const int16_t*, int, float, void*);
typedef void (*Fn_uu16)(float*, int, int, int, const uint16_t*, int, float, void*);

// reference: round-to-nearest-even of src*inv_scale, then range policy
static double compress_round(float src, float inv_scale) {
  return rne((double)src * (double)inv_scale);
}
static int16_t wrap16(int32_t v) {
  if (v > 32767) return (int16_t)(int32_t)(v - 65536);
  if (v < -32768) return (int16_t)(int32_t)(v + 65536);
  return (int16_t)v;
}

static void test_compress(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  Fn_csign csign = (Fn_csign)sym<void*>(h, "triton_compress_uint8_sign");
  Fn_cint8 cb_i8 = (Fn_cint8)sym<void*>(h, "triton_compress_bounds_check_int8");
  Fn_cint8 cn_i8 = (Fn_cint8)sym<void*>(h, "triton_compress_no_bounds_check_int8");
  Fn_cu8 cb_u8 = (Fn_cu8)sym<void*>(h, "triton_compress_bounds_check_uint8");
  Fn_cu8 cn_u8 = (Fn_cu8)sym<void*>(h, "triton_compress_no_bounds_check_uint8");
  Fn_cint16 cb_i16 = (Fn_cint16)sym<void*>(h, "triton_compress_bounds_check_int16");
  Fn_cint16 cn_i16 = (Fn_cint16)sym<void*>(h, "triton_compress_no_bounds_check_int16");
  Fn_cint16 cb_u16 = (Fn_cint16)sym<void*>(h, "triton_compress_bounds_check_uint16");
  Fn_cint16 cn_u16 = (Fn_cint16)sym<void*>(h, "triton_compress_no_bounds_check_uint16");
  Fn_uc8 uc8 = (Fn_uc8)sym<void*>(h, "triton_uncompress_int8");
  Fn_uu8 uu8 = (Fn_uu8)sym<void*>(h, "triton_uncompress_uint8");
  Fn_uc16 uc16 = (Fn_uc16)sym<void*>(h, "triton_uncompress_int16");
  Fn_uu16 uu16 = (Fn_uu16)sym<void*>(h, "triton_uncompress_uint16");

  struct Shape { int rows, cols, stride; };
  const Shape shapes[] = {{1, 1, 1}, {33, 71, 72}, {64, 128, 128}};
  unsigned seed = 31;
  const float inv_scale = 0.25f;   // scale = 4

  for (const Shape& s : shapes) {
    int span = s.rows * s.stride, n = s.rows * s.cols;
    std::vector<float> x(span, 0.0f);
    for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
      x[i * s.stride + j] = frand(seed) * 300.0f;   // force out-of-range for bounds test
    DevBuf bx; bx.alloc(span * 4); bx.to_device(x.data(), span * 4);

    // uint8_sign
    {
      std::vector<uint8_t> out(span, 0), ref(n);
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        ref[i * s.cols + j] = x[i * s.stride + j] > 0.0f ? 1 : 0;
      DevBuf bd; bd.alloc(span); bd.to_device(out.data(), span);
      csign((const float*)bx.ptr, s.rows, s.cols, s.stride, (uint8_t*)bd.ptr, s.stride, STREAM0);
      bd.to_host(out.data(), span);
      int bad = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        if (out[i * s.stride + j] != ref[i * s.cols + j]) ++bad;
      char nm[64]; std::snprintf(nm, 64, "compress_uint8_sign %dx%d", s.rows, s.cols);
      report(nm, bad, 0, n);
    }

    // bounds_check int8 / uint8 / int16 / uint16
    {
      std::vector<int8_t> out(span, 0);
      DevBuf bd; bd.alloc(span); bd.to_device(out.data(), span);
      cb_i8((const float*)bx.ptr, s.rows, s.cols, s.stride, (int8_t*)bd.ptr, s.stride, inv_scale, STREAM0);
      bd.to_host(out.data(), span);
      int bad = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j) {
        double v = compress_round(x[i * s.stride + j], inv_scale);
        v = std::min(127.0, std::max(-128.0, v));
        if (out[i * s.stride + j] != (int8_t)(long long)v) ++bad;
      }
      char nm[64]; std::snprintf(nm, 64, "compress_bounds i8 %dx%d", s.rows, s.cols);
      report(nm, bad, 0, n);
    }
    {
      std::vector<uint8_t> out(span, 0);
      DevBuf bd; bd.alloc(span); bd.to_device(out.data(), span);
      cb_u8((const float*)bx.ptr, s.rows, s.cols, s.stride, (uint8_t*)bd.ptr, s.stride, inv_scale, STREAM0);
      bd.to_host(out.data(), span);
      int bad = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j) {
        double v = compress_round(x[i * s.stride + j], inv_scale);
        v = std::min(255.0, std::max(0.0, v));
        if (out[i * s.stride + j] != (uint8_t)(long long)v) ++bad;
      }
      char nm[64]; std::snprintf(nm, 64, "compress_bounds u8 %dx%d", s.rows, s.cols);
      report(nm, bad, 0, n);
    }
    {
      std::vector<int16_t> out(span, 0);
      DevBuf bd; bd.alloc(span * 2); bd.to_device(out.data(), span * 2);
      cb_i16((const float*)bx.ptr, s.rows, s.cols, s.stride, (int16_t*)bd.ptr, s.stride, inv_scale, STREAM0);
      bd.to_host(out.data(), span * 2);
      int bad = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j) {
        double v = compress_round(x[i * s.stride + j], inv_scale);
        v = std::min(32767.0, std::max(-32768.0, v));
        if (out[i * s.stride + j] != (int16_t)(long long)v) ++bad;
      }
      char nm[64]; std::snprintf(nm, 64, "compress_bounds i16 %dx%d", s.rows, s.cols);
      report(nm, bad, 0, n);
    }
    {
      std::vector<int16_t> out(span, 0);   // uint16 stored as int16 bit pattern
      DevBuf bd; bd.alloc(span * 2); bd.to_device(out.data(), span * 2);
      cb_u16((const float*)bx.ptr, s.rows, s.cols, s.stride, (int16_t*)bd.ptr, s.stride, inv_scale, STREAM0);
      bd.to_host(out.data(), span * 2);
      int bad = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j) {
        double v = compress_round(x[i * s.stride + j], inv_scale);
        v = std::min(65535.0, std::max(0.0, v));
        int32_t iv = (int32_t)v;
        int16_t exp16 = iv > 32767 ? (int16_t)(int32_t)(iv - 65536) : (int16_t)iv;
        if (out[i * s.stride + j] != exp16) ++bad;
      }
      char nm[64]; std::snprintf(nm, 64, "compress_bounds u16 %dx%d", s.rows, s.cols);
      report(nm, bad, 0, n);
    }
  }

  // no_bounds_check + uncompress (in-range values; roundtrip identity)
  {
    const int rows = 33, cols = 71, stride = 72, span = rows * stride;
    std::vector<float> x(span, 0.0f);
    unsigned seed2 = 77;
    // non-negative values: unsigned no-bounds conversion (wrap semantics are
    // backend-defined) is not exercised; in-range values must match exactly
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
      x[i * stride + j] = std::fabs(frand(seed2)) * 100.0f;   // v*0.25 in [0, 25]
    DevBuf bx; bx.alloc(span * 4); bx.to_device(x.data(), span * 4);

    // no-bounds i8
    {
      std::vector<int8_t> out(span, 0);
      DevBuf bd; bd.alloc(span); bd.to_device(out.data(), span);
      cn_i8((const float*)bx.ptr, rows, cols, stride, (int8_t*)bd.ptr, stride, inv_scale, STREAM0);
      bd.to_host(out.data(), span);
      int bad = 0;
      for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
        if (out[i * stride + j] != (int8_t)(long long)compress_round(x[i * stride + j], inv_scale)) ++bad;
      report("compress_no_bounds i8", bad, 0, rows * cols);
      // uncompress roundtrip: dest = src * 4
      std::vector<float> uf(span, 0.0f);
      DevBuf bu; bu.alloc(span * 4); bu.to_device(uf.data(), span * 4);
      uc8((float*)bu.ptr, rows, cols, stride, (const int8_t*)bd.ptr, stride, 4.0f, STREAM0);
      bu.to_host(uf.data(), span * 4);
      double md = 0;
      for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
        md = std::max(md, std::fabs((double)uf[i * stride + j] - (double)out[i * stride + j] * 4.0));
      report("uncompress i8 roundtrip", md, 1e-5, rows * cols);
    }
    // no-bounds u8 + uncompress
    {
      std::vector<uint8_t> out(span, 0);
      DevBuf bd; bd.alloc(span); bd.to_device(out.data(), span);
      cn_u8((const float*)bx.ptr, rows, cols, stride, (uint8_t*)bd.ptr, stride, inv_scale, STREAM0);
      bd.to_host(out.data(), span);
      int bad = 0;
      for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) {
        double v = compress_round(x[i * stride + j], inv_scale);
        v = std::max(0.0, v);
        if (out[i * stride + j] != (uint8_t)(long long)v) ++bad;
      }
      report("compress_no_bounds u8", bad, 0, rows * cols);
      std::vector<float> uf(span, 0.0f);
      DevBuf bu; bu.alloc(span * 4); bu.to_device(uf.data(), span * 4);
      uu8((float*)bu.ptr, rows, cols, stride, (const uint8_t*)bd.ptr, stride, 4.0f, STREAM0);
      bu.to_host(uf.data(), span * 4);
      double md = 0;
      for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
        md = std::max(md, std::fabs((double)uf[i * stride + j] - (double)out[i * stride + j] * 4.0));
      report("uncompress u8 roundtrip", md, 1e-5, rows * cols);
    }
    // no-bounds i16 + u16 + uncompress
    {
      std::vector<int16_t> out16(span, 0);
      DevBuf bd; bd.alloc(span * 2); bd.to_device(out16.data(), span * 2);
      cn_i16((const float*)bx.ptr, rows, cols, stride, (int16_t*)bd.ptr, stride, inv_scale, STREAM0);
      bd.to_host(out16.data(), span * 2);
      int bad = 0;
      for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
        if (out16[i * stride + j] != (int16_t)(long long)compress_round(x[i * stride + j], inv_scale)) ++bad;
      report("compress_no_bounds i16", bad, 0, rows * cols);
      std::vector<float> uf(span, 0.0f);
      DevBuf bu; bu.alloc(span * 4); bu.to_device(uf.data(), span * 4);
      uc16((float*)bu.ptr, rows, cols, stride, (const int16_t*)bd.ptr, stride, 4.0f, STREAM0);
      bu.to_host(uf.data(), span * 4);
      double md = 0;
      for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
        md = std::max(md, std::fabs((double)uf[i * stride + j] - (double)out16[i * stride + j] * 4.0));
      report("uncompress i16 roundtrip", md, 1e-5, rows * cols);

      // u16 via bit pattern: compress then reinterpret as uint16 for uncompress
      std::vector<int16_t> outu(span, 0);
      DevBuf bdu; bdu.alloc(span * 2); bdu.to_device(outu.data(), span * 2);
      cn_u16((const float*)bx.ptr, rows, cols, stride, (int16_t*)bdu.ptr, stride, inv_scale, STREAM0);
      bdu.to_host(outu.data(), span * 2);
      bad = 0;
      for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) {
        double v = std::max(0.0, compress_round(x[i * stride + j], inv_scale));
        int32_t iv = (int32_t)v;
        int16_t exp16 = iv > 32767 ? (int16_t)(int32_t)(iv - 65536) : (int16_t)iv;
        if (outu[i * stride + j] != exp16) ++bad;
      }
      report("compress_no_bounds u16", bad, 0, rows * cols);
      std::vector<float> uf2(span, 0.0f);
      DevBuf bu2; bu2.alloc(span * 4); bu2.to_device(uf2.data(), span * 4);
      // uncompress expects uint16* — same memory, bit-identical
      uu16((float*)bu2.ptr, rows, cols, stride, (const uint16_t*)bdu.ptr, stride, 4.0f, STREAM0);
      bu2.to_host(uf2.data(), span * 4);
      md = 0;
      for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) {
        uint16_t u = (uint16_t)outu[i * stride + j];
        md = std::max(md, std::fabs((double)uf2[i * stride + j] - (double)u * 4.0));
      }
      report("uncompress u16 roundtrip", md, 1e-5, rows * cols);
    }
  }
}

// ---------------------------------------------------------------------------
// copy_ops  (19 ABI functions)
// ---------------------------------------------------------------------------

typedef void (*Fn_tri)(float*, int, int, void*);
typedef void (*Fn_sp)(const float*, float*, int, int, int, void*);
typedef void (*Fn_bcast)(float*, const float*, int, int, int, void*);
typedef void (*Fn_zero)(float*, int, int, int, void*);
typedef void (*Fn_take)(const float*, float*, int, int, void*);
typedef void (*Fn_tp)(float*, const float*, int, int, int, void*);
typedef void (*Fn_ccol_fd)(float*, const float*, int, int, int, void*);
typedef void (*Fn_ccol_df)(float*, const float*, int, int, int, void*);
typedef void (*Fn_ccol_f64)(double*, const float*, int, int, int, void*);
typedef void (*Fn_gather)(float*, const float*, const int32_t*, int, int, int, int, void*);
typedef void (*Fn_gather_a)(float*, const float*, const int32_t*, float, int, int, int, int, void*);

static void test_copy_ops(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  Fn_tri copy_low_upp = (Fn_tri)sym<void*>(h, "triton_copy_low_upp_f32");
  Fn_tri copy_upp_low = (Fn_tri)sym<void*>(h, "triton_copy_upp_low_f32");
  Fn_sp copy_from_sp = (Fn_sp)sym<void*>(h, "triton_copy_from_sp_f32");
  Fn_bcast copy_rows_from_vec = (Fn_bcast)sym<void*>(h, "triton_copy_rows_from_vec_f32");
  Fn_zero set_zero_above = (Fn_zero)sym<void*>(h, "triton_set_zero_above_diag_f32");
  Fn_take take_lower = (Fn_take)sym<void*>(h, "triton_take_lower_f32");
  Fn_take take_upper = (Fn_take)sym<void*>(h, "triton_take_upper_f32");
  Fn_take take_mean = (Fn_take)sym<void*>(h, "triton_take_mean_f32");
  Fn_tp copy_from_tp = (Fn_tp)sym<void*>(h, "triton_copy_from_tp_f32");
  Fn_tp copy_from_tp_trans = (Fn_tp)sym<void*>(h, "triton_copy_from_tp_trans_f32");
  Fn_ccol_fd ccol_fd = (Fn_ccol_fd)sym<void*>(h, "triton_copy_col_from_mat_fd_f32");
  Fn_ccol_df ccol_df = (Fn_ccol_df)sym<void*>(h, "triton_copy_col_from_mat_df_f32");
  Fn_ccol_f64 ccol_f64 = (Fn_ccol_f64)sym<void*>(h, "triton_copy_col_from_mat_df_f64");
  Fn_gather copy_cols = (Fn_gather)sym<void*>(h, "triton_copy_cols_f32");
  Fn_gather add_cols = (Fn_gather)sym<void*>(h, "triton_add_cols_f32");
  Fn_gather copy_rows = (Fn_gather)sym<void*>(h, "triton_copy_rows_f32");
  Fn_gather_a add_rows = (Fn_gather_a)sym<void*>(h, "triton_add_rows_f32");

  unsigned seed = 41;

  // copy_low_upp / copy_upp_low, in-place square, incl. rows%16 != 0
  for (int n : {5, 16, 17}) {
    int stride = n + 1, span = n * stride;
    for (int dir = 0; dir < 2; ++dir) {
      std::vector<float> a(span, 0.0f), out(span, 0.0f);
      for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) a[i * stride + j] = frand(seed);
      // reference: dir 0: A[i,j] (j>i) = A[j,i];  dir 1: A[j,i] (j>i) = A[i,j]
      std::vector<float> ref = a;
      for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j)
        ref[i * stride + j] = dir ? a[i * stride + j] : a[j * stride + i],
        ref[j * stride + i] = dir ? a[i * stride + j] : a[j * stride + i];
      DevBuf ba; ba.alloc(span * 4); ba.to_device(a.data(), span * 4);
      if (dir) copy_upp_low((float*)ba.ptr, n, stride, STREAM0);
      else copy_low_upp((float*)ba.ptr, n, stride, STREAM0);
      ba.to_host(out.data(), span * 4);
      double md = 0;
      for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j)
        md = std::max(md, std::fabs((double)out[i * stride + j] - ref[i * stride + j]));
      char nm[64]; std::snprintf(nm, 64, "copy_%s %dx%d s=%d", dir ? "upp_low" : "low_upp", n, n, stride);
      report(nm, md, 0.0, n * n);
    }
  }

  // copy_from_sp: packed symmetric -> full
  {
    const int n = 5, stride = 6, span = n * stride;
    int packed = n * (n + 1) / 2;
    std::vector<float> x(packed), y(span, -3.0f), out(span, 0.0f), ref(span, -3.0f);
    for (int i = 0; i < packed; ++i) x[i] = frand(seed);
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j)
      ref[i * stride + j] = (j <= i) ? x[i * (i + 1) / 2 + j] : x[j * (j + 1) / 2 + i];
    DevBuf bxs, by; bxs.alloc(packed * 4); by.alloc(span * 4);
    bxs.to_device(x.data(), packed * 4); by.to_device(y.data(), span * 4);
    copy_from_sp((const float*)bxs.ptr, (float*)by.ptr, n, n, stride, STREAM0);
    by.to_host(out.data(), span * 4);
    double md = 0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j)
      md = std::max(md, std::fabs((double)out[i * stride + j] - ref[i * stride + j]));
    report("copy_from_sp 5x5 s=6", md, 0.0, n * n);
  }

  // copy_rows_from_vec: mat[i,j] = v[j]
  {
    const int rows = 7, cols = 5, stride = 6, span = rows * stride;
    std::vector<float> v(cols), mat(span, -2.0f), out(span, 0.0f), ref(span, -2.0f);
    for (int j = 0; j < cols; ++j) v[j] = frand(seed);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) ref[i * stride + j] = v[j];
    DevBuf bv, bm; bv.alloc(cols * 4); bm.alloc(span * 4);
    bv.to_device(v.data(), cols * 4); bm.to_device(mat.data(), span * 4);
    copy_rows_from_vec((float*)bm.ptr, (const float*)bv.ptr, rows, cols, stride, STREAM0);
    bm.to_host(out.data(), span * 4);
    double md = 0;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
      md = std::max(md, std::fabs((double)out[i * stride + j] - ref[i * stride + j]));
    report("copy_rows_from_vec 7x5", md, 0.0, rows * cols);
  }

  // set_zero_above_diag: mat[j,i]=0 for i>j
  {
    const int rows = 4, cols = 6, stride = 7, span = rows * stride;
    std::vector<float> mat(span, 0.0f), out(span, 0.0f), ref(span, 0.0f);
    for (int i = 0; i < span; ++i) mat[i] = frand(seed);
    ref = mat;
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c)
      if (c > r) ref[r * stride + c] = 0.0f;
    DevBuf bm; bm.alloc(span * 4); bm.to_device(mat.data(), span * 4);
    set_zero_above((float*)bm.ptr, rows, cols, stride, STREAM0);
    bm.to_host(out.data(), span * 4);
    double md = 0;
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c)
      md = std::max(md, std::fabs((double)out[r * stride + c] - ref[r * stride + c]));
    report("set_zero_above_diag 4x6", md, 0.0, rows * cols);
  }

  // take_lower / take_upper / take_mean
  for (int n : {5, 17}) {
    int stride = n, span = n * stride, packed = n * (n + 1) / 2;
    std::vector<float> x(span), y(packed, 0.0f), out(packed, 0.0f), ref(packed, 0.0f);
    for (int i = 0; i < span; ++i) x[i] = frand(seed);
    DevBuf bxs, bys; bxs.alloc(span * 4); bys.alloc(packed * 4);
    bxs.to_device(x.data(), span * 4);
    for (int op = 0; op < 3; ++op) {
      std::fill(ref.begin(), ref.end(), 0.0f);
      if (op == 0) {
        // take_lower: y[i*(i+1)/2 + j] = x[i,j] for j <= i
        for (int i = 0; i < n; ++i)
          for (int j = 0; j <= i; ++j)
            ref[i * (i + 1) / 2 + j] = x[i * stride + j];
      } else {
        // take_upper / take_mean: y[j*(j+1)/2 + i] = f(x[i,j]) for i <= j
        for (int i = 0; i < n; ++i)
          for (int j = i; j < n; ++j)
            ref[j * (j + 1) / 2 + i] = (op == 1)
                ? x[i * stride + j]
                : 0.5f * (x[i * stride + j] + x[j * stride + i]);
      }
      bys.to_device(y.data(), packed * 4);
      if (op == 0) take_lower((const float*)bxs.ptr, (float*)bys.ptr, n, stride, STREAM0);
      else if (op == 1) take_upper((const float*)bxs.ptr, (float*)bys.ptr, n, stride, STREAM0);
      else take_mean((const float*)bxs.ptr, (float*)bys.ptr, n, stride, STREAM0);
      bys.to_host(out.data(), packed * 4);
      double md = 0;
      for (int i = 0; i < packed; ++i) md = std::max(md, std::fabs((double)out[i] - ref[i]));
      char nm[64]; std::snprintf(nm, 64, "take_%s n=%d",
                                 op == 0 ? "lower" : op == 1 ? "upper" : "mean", n);
      report(nm, md, 1e-6, packed);
    }
  }

  // copy_from_tp / copy_from_tp_trans
  {
    const int rows = 4, cols = 6, stride = 7, span = rows * stride;
    int packed = 6 * 7 / 2;  // max packed index for j<=5: 5*6/2+5 = 20 -> 21 entries
    std::vector<float> b(packed), a(span, 0.0f), out(span, 0.0f), ref(span, 0.0f);
    for (int i = 0; i < packed; ++i) b[i] = frand(seed);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) {
      if (j <= i && (i * (i + 1) / 2 + j) < packed)
        ref[i * stride + j] = b[i * (i + 1) / 2 + j];
      if (i <= j && (j * (j + 1) / 2 + i) < packed)
        ; // tp_trans ref below
    }
    DevBuf bb, ba; bb.alloc(packed * 4); ba.alloc(span * 4);
    bb.to_device(b.data(), packed * 4);
    ba.to_device(a.data(), span * 4);
    copy_from_tp((float*)ba.ptr, (const float*)bb.ptr, rows, cols, stride, STREAM0);
    ba.to_host(out.data(), span * 4);
    double md = 0;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) {
      float want = 0.0f;
      if (j <= i) want = b[i * (i + 1) / 2 + j];
      md = std::max(md, std::fabs((double)out[i * stride + j] - want));
    }
    report("copy_from_tp 4x6", md, 0.0, rows * cols);

    std::vector<float> out2(span, 0.0f);
    ba.to_device(a.data(), span * 4);
    copy_from_tp_trans((float*)ba.ptr, (const float*)bb.ptr, rows, cols, stride, STREAM0);
    ba.to_host(out2.data(), span * 4);
    md = 0;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) {
      float want = 0.0f;
      if (i <= j) want = b[j * (j + 1) / 2 + i];
      md = std::max(md, std::fabs((double)out2[i * stride + j] - want));
    }
    report("copy_from_tp_trans 4x6", md, 0.0, rows * cols);
  }

  // copy_col_from_mat fd / df / df_f64 (host impl for f64)
  {
    const int rows = 70, col = 3, stride = 8, span = rows * stride;
    std::vector<float> mat(span, 0.0f);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < 8; ++j) mat[i * stride + j] = frand(seed);
    DevBuf bm; bm.alloc(span * 4); bm.to_device(mat.data(), span * 4);
    {
      std::vector<float> v(rows, 0.0f), out(rows, 0.0f);
      DevBuf bv; bv.alloc(rows * 4); bv.to_device(v.data(), rows * 4);
      ccol_fd((float*)bv.ptr, (const float*)bm.ptr, col, stride, rows, STREAM0);
      bv.to_host(out.data(), rows * 4);
      double md = 0;
      for (int i = 0; i < rows; ++i) md = std::max(md, std::fabs((double)out[i] - mat[i * stride + col]));
      report("copy_col_from_mat_fd 70", md, 0.0, rows);
    }
    {
      std::vector<float> v(rows, 0.0f), out(rows, 0.0f);
      DevBuf bv; bv.alloc(rows * 4); bv.to_device(v.data(), rows * 4);
      ccol_df((float*)bv.ptr, (const float*)bm.ptr, col, stride, rows, STREAM0);
      bv.to_host(out.data(), rows * 4);
      double md = 0;
      for (int i = 0; i < rows; ++i) md = std::max(md, std::fabs((double)out[i] - mat[i * stride + col]));
      report("copy_col_from_mat_df_f32 70", md, 0.0, rows);
    }
    {
      std::vector<double> v(rows, 0.0), out(rows, 0.0);
      DevBuf bv; bv.alloc(rows * 8); bv.to_device(v.data(), rows * 8);
      ccol_f64((double*)bv.ptr, (const float*)bm.ptr, col, stride, rows, STREAM0);
      bv.to_host(out.data(), rows * 8);
      double md = 0;
      for (int i = 0; i < rows; ++i) md = std::max(md, out[i] - (double)mat[i * stride + col]);
      report("copy_col_from_mat_df_f64 70", md, 0.0, rows);
    }
  }

  // gather ops with -1 sentinels
  // NOTE: for the per-column gathers (copy_cols/add_cols) src must have as
  // many rows as dst (kaldi contract); for the per-row gathers reorder
  // indexes src rows.
  {
    const int drows = 5, dcols = 4, dstride = 5, srows = 5, scols = 4, sstride = 5;
    std::vector<int32_t> order = {2, -1, 0, 3};   // per-col for cols, per-row for rows
    std::vector<float> dst(drows * dstride), src(srows * sstride), out(drows * dstride);
    for (auto& f : dst) f = frand(seed);
    for (auto& f : src) f = frand(seed);
    DevBuf bd, bs; bd.alloc(dst.size() * 4); bs.alloc(src.size() * 4);
    bd.to_device(dst.data(), dst.size() * 4); bs.to_device(src.data(), src.size() * 4);
    DevBuf bord; bord.alloc(order.size() * 4); bord.to_device(order.data(), order.size() * 4);

    // copy_cols: dst[r,i] = src[r, order[i]] or 0
    {
      std::vector<float> ref = dst;
      for (int r = 0; r < drows; ++r) for (int i = 0; i < dcols; ++i)
        ref[r * dstride + i] = order[i] < 0 ? 0.0f : src[r * sstride + order[i]];
      bd.to_device(dst.data(), dst.size() * 4);
      copy_cols((float*)bd.ptr, (const float*)bs.ptr, (const int32_t*)bord.ptr,
                drows, dcols, dstride, sstride, STREAM0);
      bd.to_host(out.data(), dst.size() * 4);
      double md = 0;
      for (int r = 0; r < drows; ++r) for (int i = 0; i < dcols; ++i)
        md = std::max(md, std::fabs((double)out[r * dstride + i] - ref[r * dstride + i]));
      report("copy_cols 5x4(-1)", md, 0.0, drows * dcols);
    }
    // add_cols: dst[r,i] += src[r, order[i]] (skip -1)
    {
      std::vector<float> ref = dst;
      for (int r = 0; r < drows; ++r) for (int i = 0; i < dcols; ++i)
        if (order[i] >= 0) ref[r * dstride + i] += src[r * sstride + order[i]];
      bd.to_device(dst.data(), dst.size() * 4);
      add_cols((float*)bd.ptr, (const float*)bs.ptr, (const int32_t*)bord.ptr,
               drows, dcols, dstride, sstride, STREAM0);
      bd.to_host(out.data(), dst.size() * 4);
      double md = 0;
      for (int r = 0; r < drows; ++r) for (int i = 0; i < dcols; ++i)
        md = std::max(md, std::fabs((double)out[r * dstride + i] - ref[r * dstride + i]));
      report("add_cols 5x4(-1)", md, 1e-6, drows * dcols);
    }
    // copy_rows: dst[i,:] = src[order[i],:] or 0 (drows must be <= order.size())
    {
      const int drows_r = 4;
      std::vector<float> ref = dst;
      for (int i = 0; i < drows_r; ++i) for (int c = 0; c < dcols; ++c)
        ref[i * dstride + c] = order[i] < 0 ? 0.0f : src[order[i] * sstride + c];
      bd.to_device(dst.data(), dst.size() * 4);
      copy_rows((float*)bd.ptr, (const float*)bs.ptr, (const int32_t*)bord.ptr,
                drows_r, dcols, dstride, sstride, STREAM0);
      bd.to_host(out.data(), dst.size() * 4);
      double md = 0;
      for (int i = 0; i < drows_r; ++i) for (int c = 0; c < dcols; ++c)
        md = std::max(md, std::fabs((double)out[i * dstride + c] - ref[i * dstride + c]));
      report("copy_rows 4x4(-1)", md, 0.0, drows_r * dcols);
    }
    // add_rows: dst[i,:] += alpha*src[order[i],:] (skip -1)
    {
      const int drows_r = 4;
      std::vector<float> ref = dst;
      for (int i = 0; i < drows_r; ++i) for (int c = 0; c < dcols; ++c)
        if (order[i] >= 0) ref[i * dstride + c] += 0.5f * src[order[i] * sstride + c];
      bd.to_device(dst.data(), dst.size() * 4);
      add_rows((float*)bd.ptr, (const float*)bs.ptr, (const int32_t*)bord.ptr, 0.5f,
               drows_r, dcols, dstride, sstride, STREAM0);
      bd.to_host(out.data(), dst.size() * 4);
      double md = 0;
      for (int i = 0; i < drows_r; ++i) for (int c = 0; c < dcols; ++c)
        md = std::max(md, std::fabs((double)out[i * dstride + c] - ref[i * dstride + c]));
      report("add_rows 4x4(-1)", md, 1e-6, drows_r * dcols);
    }
    (void)srows; (void)scols;
  }
}

// ---------------------------------------------------------------------------
// mat_copy_ext  (10 ABI functions)
// ---------------------------------------------------------------------------

typedef void (*Fn_mce_copy)(float*, const float*, int, int, int, int, void*);
typedef void (*Fn_mce_addtr)(float*, const float*, int, int, int, int, float, void*);
typedef void (*Fn_mce_blocks)(float*, const float*, int, int, int, int, int, int, float, void*);
typedef void (*Fn_mce_rep)(float*, const float*, int, int, int, int, int, int, float, void*);
typedef void (*Fn_mce_clamp)(float*, const float*, int, int, int, int, int, int, int, void*);
typedef void (*Fn_mce_gemm)(float*, const float*, const float*, int, int, int, int, int, int, int, int, float, float, void*);
typedef void (*Fn_mce_gemm2)(float*, const float*, const float*, int, int, int, int, int, int, int, int, float, float, void*);

static void test_mat_copy_ext(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  Fn_mce_copy copy_from_mat = (Fn_mce_copy)sym<void*>(h, "triton_copy_from_mat_f32");
  Fn_mce_copy copy_from_mat_trans = (Fn_mce_copy)sym<void*>(h, "triton_copy_from_mat_trans_f32");
  Fn_mce_addtr add_mat_trans = (Fn_mce_addtr)sym<void*>(h, "triton_add_mat_trans_f32");
  Fn_mce_blocks add_mat_blocks = (Fn_mce_blocks)sym<void*>(h, "triton_add_mat_blocks_f32");
  Fn_mce_blocks add_mat_blocks_trans = (Fn_mce_blocks)sym<void*>(h, "triton_add_mat_blocks_trans_f32");
  Fn_mce_rep add_mat_repeated = (Fn_mce_rep)sym<void*>(h, "triton_add_mat_repeated_f32");
  Fn_mce_clamp clamp_copy = (Fn_mce_clamp)sym<void*>(h, "triton_mat_copy_range_clamped_f32");
  Fn_mce_gemm add_mat_blockmat = (Fn_mce_gemm)sym<void*>(h, "triton_add_mat_blockmat_f32");
  Fn_mce_gemm add_mat_blockmat_trans = (Fn_mce_gemm)sym<void*>(h, "triton_add_mat_blockmat_trans_f32");
  Fn_mce_gemm2 block_add_mat_mat = (Fn_mce_gemm2)sym<void*>(h, "triton_block_add_mat_mat_f32");

  unsigned seed = 51;

  // copy_from_mat strided
  {
    const int rows = 33, cols = 71, ds = 72, ss = 73;
    std::vector<float> dst(rows * ds, -1.0f), src(rows * ss, 0.0f), out(rows * ds, 0.0f);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) src[i * ss + j] = frand(seed);
    DevBuf bd, bs; bd.alloc(rows * ds * 4); bs.alloc(rows * ss * 4);
    bs.to_device(src.data(), rows * ss * 4); bd.to_device(dst.data(), rows * ds * 4);
    copy_from_mat((float*)bd.ptr, (const float*)bs.ptr, rows, cols, ds, ss, STREAM0);
    bd.to_host(out.data(), rows * ds * 4);
    double md = 0;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
      md = std::max(md, std::fabs((double)out[i * ds + j] - src[i * ss + j]));
    report("copy_from_mat 33x71", md, 0.0, rows * cols);
  }

  // copy_from_mat_trans: dst[j,i] = src[i,j]; dst is (cols, rows)
  {
    const int rows = 33, cols = 71, ds = 33, ss = 71;
    std::vector<float> dst(cols * ds, -1.0f), src(rows * ss, 0.0f), out(cols * ds, 0.0f);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) src[i * ss + j] = frand(seed);
    DevBuf bd, bs; bd.alloc(cols * ds * 4); bs.alloc(rows * ss * 4);
    bs.to_device(src.data(), rows * ss * 4); bd.to_device(dst.data(), cols * ds * 4);
    copy_from_mat_trans((float*)bd.ptr, (const float*)bs.ptr, rows, cols, ds, ss, STREAM0);
    bd.to_host(out.data(), cols * ds * 4);
    double md = 0;
    for (int j = 0; j < cols; ++j) for (int i = 0; i < rows; ++i)
      md = std::max(md, std::fabs((double)out[j * ds + i] - src[i * ss + j]));
    report("copy_from_mat_trans 33x71", md, 0.0, rows * cols);
  }

  // add_mat_trans: dst[i,j] += alpha*src[j,i]; src is (cols, rows)
  {
    const int rows = 17, cols = 19, ds = 20, ss = 18;
    std::vector<float> dst(rows * ds), src(cols * ss), out(rows * ds), ref(rows * ds);
    for (auto& f : dst) f = frand(seed);
    for (auto& f : src) f = frand(seed);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
      ref[i * ds + j] = dst[i * ds + j] + 0.5f * src[j * ss + i];
    DevBuf bd, bs; bd.alloc(rows * ds * 4); bs.alloc(cols * ss * 4);
    bd.to_device(dst.data(), rows * ds * 4); bs.to_device(src.data(), cols * ss * 4);
    add_mat_trans((float*)bd.ptr, (const float*)bs.ptr, rows, cols, ds, ss, 0.5f, STREAM0);
    bd.to_host(out.data(), rows * ds * 4);
    double md = 0;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
      md = std::max(md, std::fabs((double)out[i * ds + j] - ref[i * ds + j]));
    report("add_mat_trans 17x19", md, 1e-6, rows * cols);
  }

  // add_mat_blocks: dst[r,c] += alpha * sum_{p,q} src2d[r+p*rows, c+q*cols]
  {
    const int rows = 4, cols = 5, rb = 2, cb = 3, ds = 6, ss = 16;
    // src2d: (rows*rb) x (cols*cb) = 8x15, stride ss=16
    std::vector<float> dst(rows * ds), src(rows * rb * ss), out(rows * ds), ref(rows * ds);
    for (auto& f : dst) f = frand(seed);
    for (auto& f : src) f = frand(seed);
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) {
      double acc = 0;
      for (int p = 0; p < rb; ++p) for (int q = 0; q < cb; ++q)
        acc += src[(r + p * rows) * ss + (c + q * cols)];
      ref[r * ds + c] = dst[r * ds + c] + (float)(0.25 * acc);
    }
    DevBuf bd, bs; bd.alloc(rows * ds * 4); bs.alloc(src.size() * 4);
    bd.to_device(dst.data(), rows * ds * 4); bs.to_device(src.data(), src.size() * 4);
    add_mat_blocks((float*)bd.ptr, (const float*)bs.ptr, rows, cols, ds, ss, rb, cb, 0.25f, STREAM0);
    bd.to_host(out.data(), rows * ds * 4);
    double md = 0;
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c)
      md = std::max(md, std::fabs((double)out[r * ds + c] - ref[r * ds + c]));
    report("add_mat_blocks 4x5 rb2cb3", md, 1e-6, rows * cols);
  }

  // add_mat_blocks_trans: dst[r,c] += alpha * sum_{p,q} src2d[c+p*cols, r+q*rows]
  //   src2d: (cols*rb) x (rows*cb)
  {
    const int rows = 4, cols = 5, rb = 2, cb = 3, ds = 6, ss = 13;
    std::vector<float> dst(rows * ds), src(cols * rb * ss), out(rows * ds), ref(rows * ds);
    for (auto& f : dst) f = frand(seed);
    for (auto& f : src) f = frand(seed);
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) {
      double acc = 0;
      for (int p = 0; p < rb; ++p) for (int q = 0; q < cb; ++q)
        acc += src[(c + p * cols) * ss + (r + q * rows)];
      ref[r * ds + c] = dst[r * ds + c] + (float)(0.5 * acc);
    }
    DevBuf bd, bs; bd.alloc(rows * ds * 4); bs.alloc(src.size() * 4);
    bd.to_device(dst.data(), rows * ds * 4); bs.to_device(src.data(), src.size() * 4);
    add_mat_blocks_trans((float*)bd.ptr, (const float*)bs.ptr, rows, cols, ds, ss, rb, cb, 0.5f, STREAM0);
    bd.to_host(out.data(), rows * ds * 4);
    double md = 0;
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c)
      md = std::max(md, std::fabs((double)out[r * ds + c] - ref[r * ds + c]));
    report("add_mat_blocks_trans 4x5", md, 1e-6, rows * cols);
  }

  // add_mat_repeated: dst[r,c] += alpha*src[r % src_rows, c % src_cols]
  {
    const int drows = 7, dcols = 11, ds = 12, srows = 3, scols = 4, ss = 4;
    std::vector<float> dst(drows * ds), src(srows * ss), out(drows * ds), ref(drows * ds);
    for (auto& f : dst) f = frand(seed);
    for (auto& f : src) f = frand(seed);
    for (int r = 0; r < drows; ++r) for (int c = 0; c < dcols; ++c)
      ref[r * ds + c] = dst[r * ds + c] + 0.75f * src[(r % srows) * ss + (c % scols)];
    DevBuf bd, bs; bd.alloc(drows * ds * 4); bs.alloc(src.size() * 4);
    bd.to_device(dst.data(), drows * ds * 4); bs.to_device(src.data(), src.size() * 4);
    add_mat_repeated((float*)bd.ptr, (const float*)bs.ptr, drows, dcols, ds,
                     srows, scols, ss, 0.75f, STREAM0);
    bd.to_host(out.data(), drows * ds * 4);
    double md = 0;
    for (int r = 0; r < drows; ++r) for (int c = 0; c < dcols; ++c)
      md = std::max(md, std::fabs((double)out[r * ds + c] - ref[r * ds + c]));
    report("add_mat_repeated 7x11", md, 1e-6, drows * dcols);
  }

  // mat_copy_range_clamped: dst[r,c] = src[clamp(r+row_start, lo, hi), c]
  {
    const int row_start = 16, row_end = 48, ncols = 8, ds = 8, ss = 8, lo = 0, hi = 40;
    const int nrows_out = row_end - row_start;
    std::vector<float> dst(nrows_out * ds, -1.0f), src(65 * ss), out(nrows_out * ds, 0.0f);
    for (auto& f : src) f = frand(seed);
    DevBuf bd, bs; bd.alloc(nrows_out * ds * 4); bs.alloc(65 * ss * 4);
    bs.to_device(src.data(), 65 * ss * 4); bd.to_device(dst.data(), nrows_out * ds * 4);
    clamp_copy((float*)bd.ptr, (const float*)bs.ptr, row_start, row_end, ncols, ds, ss, lo, hi, STREAM0);
    bd.to_host(out.data(), nrows_out * ds * 4);
    double md = 0;
    for (int r = 0; r < nrows_out; ++r) {
      int sr = r + row_start;
      sr = std::min(hi, std::max(lo, sr));
      for (int c = 0; c < ncols; ++c)
        md = std::max(md, std::fabs((double)out[r * ds + c] - src[sr * ss + c]));
    }
    report("mat_copy_range_clamped", md, 0.0, nrows_out * ncols);
  }

  // add_mat_blockmat: C[m,n] = alpha * sum_k A[m,k]*B[k,n] + beta*C[m,n]
  //   A strides: A[m,k] at A_ptr + m*A_row_stride + k*A_col_stride
  {
    const int Cr = 20, Cc = 12, Cs = 12, ArS = 17, AcS = 1, Br = 16, Bc = 12, Bs = 12;
    std::vector<float> C(Cr * Cs), A(Cr * ArS), B(Br * Bs), out(Cr * Cs), ref(Cr * Cs);
    for (auto& f : C) f = frand(seed);
    for (auto& f : A) f = frand(seed);
    for (auto& f : B) f = frand(seed);
    for (int m = 0; m < Cr; ++m) for (int n = 0; n < Cc; ++n) {
      double acc = 0;
      for (int k = 0; k < Br; ++k) acc += (double)A[m * ArS + k] * B[k * Bs + n];
      ref[m * Cs + n] = (float)(0.5 * acc + 2.0 * C[m * Cs + n]);
    }
    DevBuf bc, ba, bb; bc.alloc(C.size() * 4); ba.alloc(A.size() * 4); bb.alloc(B.size() * 4);
    bc.to_device(C.data(), C.size() * 4); ba.to_device(A.data(), A.size() * 4);
    bb.to_device(B.data(), B.size() * 4);
    add_mat_blockmat((float*)bc.ptr, (const float*)ba.ptr, (const float*)bb.ptr,
                     Cr, Cc, Cs, ArS, AcS, Br, Bc, Bs, 0.5f, 2.0f, STREAM0);
    bc.to_host(out.data(), C.size() * 4);
    double md = 0, rm = 1e-30;
    for (int i = 0; i < (int)C.size(); ++i) {
      md = std::max(md, std::fabs((double)out[i] - ref[i]));
      rm = std::max(rm, std::fabs((double)ref[i]));
    }
    report("add_mat_blockmat 20x12", md / rm, 2e-5, Cr * Cc);
  }

  // add_mat_blockmat_trans: C[m,n] = alpha * sum_k A[m,k]*B[n,k] + beta*C
  //   A: (Cr x Bc) via A_row/col strides (A_row_stride >= Bc!); B [N, K] row-major
  {
    const int Cr = 20, Cc = 12, Cs = 12, ArS = 18, AcS = 1, Br = 12, Bc = 16, Bs = 16;
    std::vector<float> C(Cr * Cs), A(Cr * ArS), B(Bc * Bs), out(Cr * Cs), ref(Cr * Cs);
    for (auto& f : C) f = frand(seed);
    for (auto& f : A) f = frand(seed);
    for (auto& f : B) f = frand(seed);
    for (int m = 0; m < Cr; ++m) for (int n = 0; n < Cc; ++n) {
      double acc = 0;
      for (int k = 0; k < Bc; ++k) acc += (double)A[m * ArS + k] * B[n * Bs + k];
      ref[m * Cs + n] = (float)(0.5 * acc + 2.0 * C[m * Cs + n]);
    }
    DevBuf bc, ba, bb; bc.alloc(C.size() * 4); ba.alloc(A.size() * 4); bb.alloc(B.size() * 4);
    bc.to_device(C.data(), C.size() * 4); ba.to_device(A.data(), A.size() * 4);
    bb.to_device(B.data(), B.size() * 4);
    add_mat_blockmat_trans((float*)bc.ptr, (const float*)ba.ptr, (const float*)bb.ptr,
                           Cr, Cc, Cs, ArS, AcS, Br, Bc, Bs, 0.5f, 2.0f, STREAM0);
    bc.to_host(out.data(), C.size() * 4);
    double md = 0, rm = 1e-30;
    for (int i = 0; i < (int)C.size(); ++i) {
      md = std::max(md, std::fabs((double)out[i] - ref[i]));
      rm = std::max(rm, std::fabs((double)ref[i]));
    }
    report("add_mat_blockmat_trans 20x12", md / rm, 2e-5, Cr * Cc);
  }

  // block_add_mat_mat: B[i,j] = alpha * sum_k C[i,k]*D[k,j] + beta*B[i,j]
  //   C: C[i,k] at C_ptr + i*C_row_stride + k*C_col_stride (strided)
  //   D: D[k,j] at D_ptr + k*D_row_stride + j*D_col_stride (strided)
  {
    const int Br = 20, Bc = 12, Bs = 12, CrS = 19, CcS = 1, DrS = 1, DcS = 15, K = 17;
    std::vector<float> Bm(Br * Bs), C(Br * CrS), D(K * DcS), out(Br * Bs), ref(Br * Bs);
    for (auto& f : Bm) f = frand(seed);
    for (auto& f : C) f = frand(seed);
    for (auto& f : D) f = frand(seed);
    for (int i = 0; i < Br; ++i) for (int j = 0; j < Bc; ++j) {
      double acc = 0;
      for (int k = 0; k < K; ++k) acc += (double)C[i * CrS + k] * D[k * DrS + j * DcS];
      ref[i * Bs + j] = (float)(0.5 * acc + 2.0 * Bm[i * Bs + j]);
    }
    DevBuf bb, bc, bd; bb.alloc(Bm.size() * 4); bc.alloc(C.size() * 4); bd.alloc(D.size() * 4);
    bb.to_device(Bm.data(), Bm.size() * 4); bc.to_device(C.data(), C.size() * 4);
    bd.to_device(D.data(), D.size() * 4);
    block_add_mat_mat((float*)bb.ptr, (const float*)bc.ptr, (const float*)bd.ptr,
                      Br, Bc, Bs, CrS, CcS, DrS, DcS, K, 0.5f, 2.0f, STREAM0);
    bb.to_host(out.data(), Bm.size() * 4);
    double md = 0, rm = 1e-30;
    for (int i = 0; i < (int)Bm.size(); ++i) {
      md = std::max(md, std::fabs((double)out[i] - ref[i]));
      rm = std::max(rm, std::fabs((double)ref[i]));
    }
    report("block_add_mat_mat 20x12 K17", md / rm, 2e-5, Br * Bc);
  }
}

// ---------------------------------------------------------------------------
// vec_rowcol  (10 ABI functions)
// ---------------------------------------------------------------------------

typedef void (*Fn_vrc_matvec)(float*, const float*, int, int, int, void*);
typedef void (*Fn_vrc_ab)(float*, const float*, float, float, int, int, int, void*);
typedef void (*Fn_vrc_diag)(float*, const float*, const float*, int, int, int, int, float, float, void*);
typedef void (*Fn_vrc_group)(float*, const float*, int, int, int, int, int, void*);
typedef void (*Fn_vrc_vecelem)(float*, const float*, int, void*);
typedef void (*Fn_vrc_vv)(float*, const float*, const float*, int, float, float, void*);
typedef void (*Fn_vrc_repl)(float*, int, float, float, void*);

static void test_vec_rowcol(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  Fn_vrc_matvec mul_cols_vec = (Fn_vrc_matvec)sym<void*>(h, "triton_mul_cols_vec_f32");
  Fn_vrc_matvec mul_rows_vec = (Fn_vrc_matvec)sym<void*>(h, "triton_mul_rows_vec_f32");
  Fn_vrc_matvec div_rows_vec = (Fn_vrc_matvec)sym<void*>(h, "triton_div_rows_vec_f32");
  Fn_vrc_ab add_vec_to_cols = (Fn_vrc_ab)sym<void*>(h, "triton_add_vec_to_cols_f32");
  Fn_vrc_ab add_vec_to_rows = (Fn_vrc_ab)sym<void*>(h, "triton_add_vec_to_rows_f32");
  Fn_vrc_diag add_mat_diag_vec = (Fn_vrc_diag)sym<void*>(h, "triton_add_mat_diag_vec_f32");
  Fn_vrc_group mul_rows_group = (Fn_vrc_group)sym<void*>(h, "triton_mul_rows_group_mat_f32");
  Fn_vrc_vecelem vec_mul_elements = (Fn_vrc_vecelem)sym<void*>(h, "triton_vec_mul_elements_f32");
  Fn_vrc_vv add_vec_vec = (Fn_vrc_vv)sym<void*>(h, "triton_add_vec_vec_f32");
  Fn_vrc_repl replace_value = (Fn_vrc_repl)sym<void*>(h, "triton_replace_value_f32");

  struct Shape { int rows, cols, stride; };
  const Shape shapes[] = {{1, 1, 1}, {33, 71, 72}};
  unsigned seed = 61;

  for (const Shape& s : shapes) {
    int span = s.rows * s.stride, n = s.rows * s.cols;
    std::vector<float> mat(span, 0.0f), out(span, 0.0f);
    std::vector<float> rowscale(s.rows), colscale(s.cols);
    for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j) mat[i * s.stride + j] = frand(seed);
    for (int i = 0; i < s.rows; ++i) rowscale[i] = 0.5f + frand(seed);
    for (int j = 0; j < s.cols; ++j) colscale[j] = 0.5f + frand(seed);

    // mul_cols_vec: mat[r,c] *= scale[c]
    {
      std::vector<float> ref = mat;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        ref[i * s.stride + j] *= colscale[j];
      DevBuf bm, bv; bm.alloc(span * 4); bv.alloc(s.cols * 4);
      bm.to_device(mat.data(), span * 4); bv.to_device(colscale.data(), s.cols * 4);
      mul_cols_vec((float*)bm.ptr, (const float*)bv.ptr, s.rows, s.cols, s.stride, STREAM0);
      bm.to_host(out.data(), span * 4);
      double md = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        md = std::max(md, std::fabs((double)out[i * s.stride + j] - ref[i * s.stride + j]));
      report("mul_cols_vec", md, 1e-5, n);
    }
    // mul_rows_vec: mat[r,c] *= scale[r]
    {
      std::vector<float> ref = mat;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        ref[i * s.stride + j] *= rowscale[i];
      DevBuf bm, bv; bm.alloc(span * 4); bv.alloc(s.rows * 4);
      bm.to_device(mat.data(), span * 4); bv.to_device(rowscale.data(), s.rows * 4);
      mul_rows_vec((float*)bm.ptr, (const float*)bv.ptr, s.rows, s.cols, s.stride, STREAM0);
      bm.to_host(out.data(), span * 4);
      double md = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        md = std::max(md, std::fabs((double)out[i * s.stride + j] - ref[i * s.stride + j]));
      report("mul_rows_vec", md, 1e-5, n);
    }
    // div_rows_vec: mat[r,c] /= v[r]
    {
      std::vector<float> ref = mat;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        ref[i * s.stride + j] /= rowscale[i];
      DevBuf bm, bv; bm.alloc(span * 4); bv.alloc(s.rows * 4);
      bm.to_device(mat.data(), span * 4); bv.to_device(rowscale.data(), s.rows * 4);
      div_rows_vec((float*)bm.ptr, (const float*)bv.ptr, s.rows, s.cols, s.stride, STREAM0);
      bm.to_host(out.data(), span * 4);
      double md = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        md = std::max(md, std::fabs((double)out[i * s.stride + j] - ref[i * s.stride + j]));
      report("div_rows_vec", md, 1e-5, n);
    }
    // add_vec_to_cols: mat[r,c] = alpha*col_vec[r] + beta*mat[r,c]
    {
      std::vector<float> ref = mat;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        ref[i * s.stride + j] = 0.6f * rowscale[i] + 1.5f * ref[i * s.stride + j];
      DevBuf bm, bv; bm.alloc(span * 4); bv.alloc(s.rows * 4);
      bm.to_device(mat.data(), span * 4); bv.to_device(rowscale.data(), s.rows * 4);
      add_vec_to_cols((float*)bm.ptr, (const float*)bv.ptr, 0.6f, 1.5f, s.rows, s.cols, s.stride, STREAM0);
      bm.to_host(out.data(), span * 4);
      double md = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        md = std::max(md, std::fabs((double)out[i * s.stride + j] - ref[i * s.stride + j]));
      report("add_vec_to_cols", md, 1e-5, n);
    }
    // add_vec_to_rows: mat[r,c] = alpha*row_vec[c] + beta*mat[r,c]
    {
      std::vector<float> ref = mat;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        ref[i * s.stride + j] = 0.7f * colscale[j] + 1.25f * ref[i * s.stride + j];
      DevBuf bm, bv; bm.alloc(span * 4); bv.alloc(s.cols * 4);
      bm.to_device(mat.data(), span * 4); bv.to_device(colscale.data(), s.cols * 4);
      add_vec_to_rows((float*)bm.ptr, (const float*)bv.ptr, 0.7f, 1.25f, s.rows, s.cols, s.stride, STREAM0);
      bm.to_host(out.data(), span * 4);
      double md = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        md = std::max(md, std::fabs((double)out[i * s.stride + j] - ref[i * s.stride + j]));
      report("add_vec_to_rows", md, 1e-5, n);
    }
    // add_mat_diag_vec: mat[r,c] = alpha*mat2[r,c]*v[c] + beta*mat[r,c]
    {
      int span2 = s.rows * (s.stride + 1);
      std::vector<float> mat2(span2, 0.0f);
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j) mat2[i * (s.stride + 1) + j] = frand(seed);
      std::vector<float> ref = mat;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        ref[i * s.stride + j] = 0.8f * mat2[i * (s.stride + 1) + j] * colscale[j] + 1.1f * ref[i * s.stride + j];
      DevBuf bm, bm2, bv; bm.alloc(span * 4); bm2.alloc(span2 * 4); bv.alloc(s.cols * 4);
      bm.to_device(mat.data(), span * 4); bm2.to_device(mat2.data(), span2 * 4);
      bv.to_device(colscale.data(), s.cols * 4);
      add_mat_diag_vec((float*)bm.ptr, (const float*)bm2.ptr, (const float*)bv.ptr,
                       s.rows, s.cols, s.stride, s.stride + 1, 0.8f, 1.1f, STREAM0);
      bm.to_host(out.data(), span * 4);
      double md = 0;
      for (int i = 0; i < s.rows; ++i) for (int j = 0; j < s.cols; ++j)
        md = std::max(md, std::fabs((double)out[i * s.stride + j] - ref[i * s.stride + j]));
      report("add_mat_diag_vec", md, 1e-5, n);
    }
  }

  // mul_rows_group_mat: y[r,c] *= x[r, c/group_size]
  {
    const int rows = 6, cols = 20, ys = 21, xs = 8, group = 4;
    std::vector<float> y(rows * ys, 0.0f), x(rows * xs, 0.0f), out(rows * ys, 0.0f), ref(rows * ys, 0.0f);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) y[i * ys + j] = frand(seed);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < xs; ++j) x[i * xs + j] = 0.5f + frand(seed);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
      ref[i * ys + j] = y[i * ys + j] * x[i * xs + j / group];
    DevBuf by, bx; by.alloc(rows * ys * 4); bx.alloc(rows * xs * 4);
    by.to_device(y.data(), rows * ys * 4); bx.to_device(x.data(), rows * xs * 4);
    mul_rows_group((float*)by.ptr, (const float*)bx.ptr, rows, cols, ys, xs, group, STREAM0);
    by.to_host(out.data(), rows * ys * 4);
    double md = 0;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
      md = std::max(md, std::fabs((double)out[i * ys + j] - ref[i * ys + j]));
    report("mul_rows_group_mat 6x20 g4", md, 1e-5, rows * cols);
  }

  // vec_mul_elements / add_vec_vec / replace_value
  const int ns[] = {1, 33, 1024};
  for (int n : ns) {
    std::vector<float> v(n), a(n), y(n), out(n), ref(n);
    for (int i = 0; i < n; ++i) { v[i] = frand(seed); a[i] = frand(seed); y[i] = frand(seed); }
    DevBuf bv, ba, byy; bv.alloc(n * 4); ba.alloc(n * 4); byy.alloc(n * 4);
    bv.to_device(v.data(), n * 4); ba.to_device(a.data(), n * 4); byy.to_device(y.data(), n * 4);
    for (int i = 0; i < n; ++i) ref[i] = v[i] * a[i];
    vec_mul_elements((float*)bv.ptr, (const float*)ba.ptr, n, STREAM0);
    bv.to_host(out.data(), n * 4);
    double md = 0;
    for (int i = 0; i < n; ++i) md = std::max(md, std::fabs((double)out[i] - ref[i]));
    char nm[64]; std::snprintf(nm, 64, "vec_mul_elements n=%d", n);
    report(nm, md, 1e-6, n);

    for (int i = 0; i < n; ++i) ref[i] = 0.5f * a[i] * y[i] + 2.0f * v[i];
    bv.to_device(v.data(), n * 4);
    add_vec_vec((float*)bv.ptr, (const float*)ba.ptr, (const float*)byy.ptr, n, 0.5f, 2.0f, STREAM0);
    bv.to_host(out.data(), n * 4);
    md = 0;
    for (int i = 0; i < n; ++i) md = std::max(md, std::fabs((double)out[i] - ref[i]));
    std::snprintf(nm, 64, "add_vec_vec n=%d", n);
    report(nm, md, 1e-6, n);
  }
  // replace_value: v[i] == orig -> changed
  {
    const int n = 300;
    std::vector<float> v(n), out(n), ref(n);
    for (int i = 0; i < n; ++i) { v[i] = frand(seed); if (i % 7 == 0) v[i] = 0.25f; }
    for (int i = 0; i < n; ++i) ref[i] = (v[i] == 0.25f) ? 9.5f : v[i];
    DevBuf bv; bv.alloc(n * 4); bv.to_device(v.data(), n * 4);
    replace_value((float*)bv.ptr, n, 0.25f, 9.5f, STREAM0);
    bv.to_host(out.data(), n * 4);
    double md = 0;
    for (int i = 0; i < n; ++i) md = std::max(md, std::fabs((double)out[i] - ref[i]));
    report("replace_value n=300", md, 0.0, n);
  }
}

// ---------------------------------------------------------------------------
// ivector (cudafeat)
// ---------------------------------------------------------------------------

typedef void (*Fn_iv_sq)(const float*, float*, int, int, int, int, void*);
typedef void (*Fn_iv_splice)(const float*, float*, int, int, int, int, int, int, void*);
typedef void (*Fn_iv_gemv)(const float*, const float*, float*, int, int, int, int, int, void*);
typedef void (*Fn_iv_dbsum)(float*, float*, int, int, int, int, float, void*);
typedef void (*Fn_iv_update)(int, float, float, float*, int, float*, float*, void*);
typedef void (*Fn_iv_mm)(const float*, const float*, float*, int, int, int, int, int, int, float, float, void*);
typedef void (*Fn_iv_mv)(const float*, const float*, float*, int, int, int, float, float, void*);

static void test_ivector(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  Fn_iv_sq square_matrix = (Fn_iv_sq)sym<void*>(h, "triton_square_matrix_f32");
  Fn_iv_splice splice = (Fn_iv_splice)sym<void*>(h, "triton_splice_features_f32");
  Fn_iv_gemv gemv = (Fn_iv_gemv)sym<void*>(h, "triton_batched_gemv_reduce_f32");
  Fn_iv_dbsum dbsum = (Fn_iv_dbsum)sym<void*>(h, "triton_get_matrix_sum_double_buffer_f32");
  Fn_iv_update update = (Fn_iv_update)sym<void*>(h, "triton_update_linear_and_quadratic_terms_f32");
  Fn_iv_mm mm_nt_t = (Fn_iv_mm)sym<void*>(h, "triton_matmul_nt_t_f32");
  Fn_iv_mm mm_t_nt = (Fn_iv_mm)sym<void*>(h, "triton_matmul_t_nt_f32");
  Fn_iv_mv matvec_t = (Fn_iv_mv)sym<void*>(h, "triton_matvec_t_f32");

  unsigned seed = 71;

  // square_matrix
  {
    const int rows = 33, cols = 40, ldf = 41, lds = 40;
    std::vector<float> f(rows * ldf, 0.0f), o(rows * lds, 0.0f);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) f[i * ldf + j] = frand(seed);
    DevBuf bf, bo; bf.alloc(rows * ldf * 4); bo.alloc(rows * lds * 4);
    bf.to_device(f.data(), rows * ldf * 4); bo.to_device(o.data(), rows * lds * 4);
    square_matrix((const float*)bf.ptr, (float*)bo.ptr, rows, cols, ldf, lds, STREAM0);
    bo.to_host(o.data(), rows * lds * 4);
    double md = 0;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
      md = std::max(md, std::fabs((double)o[i * lds + j] - (double)f[i * ldf + j] * f[i * ldf + j]));
    report("square_matrix 33x40", md, 1e-5, rows * cols);
  }

  // splice_features: sfeats[f, i*feat_dim + c] = feats[clamp(f+i+left), c]
  {
    const int frames = 20, dim = 6, left = -2, size = 5, ldf = 7, lds = dim * size;
    std::vector<float> f(frames * ldf, 0.0f), o(frames * lds, 0.0f), ref(frames * lds, 0.0f);
    for (int i = 0; i < frames; ++i) for (int j = 0; j < dim; ++j) f[i * ldf + j] = frand(seed);
    for (int fi = 0; fi < frames; ++fi)
      for (int i = 0; i < size; ++i) {
        int r = fi + i + left;
        r = std::min(frames - 1, std::max(0, r));
        for (int c = 0; c < dim; ++c) ref[fi * lds + i * dim + c] = f[r * ldf + c];
      }
    DevBuf bf, bo; bf.alloc(frames * ldf * 4); bo.alloc(frames * lds * 4);
    bf.to_device(f.data(), frames * ldf * 4); bo.to_device(o.data(), frames * lds * 4);
    splice((const float*)bf.ptr, (float*)bo.ptr, frames, dim, left, size, ldf, lds, STREAM0);
    bo.to_host(o.data(), frames * lds * 4);
    double md = 0;
    for (int i = 0; i < frames * lds; ++i) md = std::max(md, std::fabs((double)o[i] - ref[i]));
    report("splice_features 20x6 L2", md, 0.0, frames * lds);
  }

  // batched_gemv_reduce: C[c] += sum_b sum_r X[b][r] * A[b][r, c]
  {
    const int rows = 8, cols = 37, lda = 40, batch = 3, ldx = 8;
    std::vector<float> A(batch * rows * lda, 0.0f), X(batch * ldx), C(cols, 0.0f), out(cols, 0.0f), ref(cols, 0.0f);
    for (int b = 0; b < batch; ++b)
      for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) A[b * rows * lda + r * lda + c] = frand(seed);
    for (auto& f : X) f = frand(seed);
    for (auto& f : C) f = frand(seed) * 0.1f;
    ref = C;
    for (int b = 0; b < batch; ++b)
      for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c)
        ref[c] += X[b * ldx + r] * A[b * rows * lda + r * lda + c];
    DevBuf ba, bx, bc; ba.alloc(A.size() * 4); bx.alloc(X.size() * 4); bc.alloc(cols * 4);
    ba.to_device(A.data(), A.size() * 4); bx.to_device(X.data(), X.size() * 4);
    bc.to_device(C.data(), cols * 4);
    gemv((const float*)ba.ptr, (const float*)bx.ptr, (float*)bc.ptr,
         rows, cols, lda, ldx, batch, STREAM0);
    bc.to_host(out.data(), cols * 4);
    double md = 0;
    for (int c = 0; c < cols; ++c) md = std::max(md, std::fabs((double)out[c] - ref[c]));
    report("batched_gemv_reduce b3", md / (double)batch, 1e-5, cols);
  }

  // get_matrix_sum_double_buffer: retval[b] += scale*sum(A); retval[1-b] = 0
  {
    const int rows = 17, cols = 40, lda = 41, b = 0;
    std::vector<float> A(rows * lda, 0.0f), rv(2), out(2), ref(2);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) A[i * lda + j] = frand(seed);
    rv[0] = 1.5f; rv[1] = -3.0f;
    double s = 0;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) s += A[i * lda + j];
    ref[0] = rv[0] + (float)(0.25 * s);
    ref[1] = 0.0f;
    DevBuf ba, br; ba.alloc(A.size() * 4); br.alloc(8);
    ba.to_device(A.data(), A.size() * 4); br.to_device(rv.data(), 8);
    dbsum((float*)ba.ptr, (float*)br.ptr, b, rows, cols, lda, 0.25f, STREAM0);
    br.to_host(out.data(), 8);
    double md = std::max(std::fabs((double)out[0] - ref[0]), std::fabs((double)out[1] - ref[1]));
    report("get_matrix_sum_double_buffer", md, 1e-3, rows * cols);
  }

  // update_linear_and_quadratic_terms
  {
    const int n = 5;
    float cur_w = 100.0f, old_frames = 50.0f, prior_off = 0.75f;
    int max_count = 0;
    std::vector<float> quad0(n * (n + 1) / 2), lin0(n);
    {
      unsigned seed2 = 1234;
      for (auto& f : quad0) f = frand(seed2);
      for (auto& f : lin0) f = frand(seed2);
    }
    DevBuf bq, bl, bw; bq.alloc(quad0.size() * 4); bl.alloc(n * 4); bw.alloc(4);
    bw.to_device(&cur_w, 4);
    std::vector<float> out_q(quad0.size()), out_l(n);
    // max_count == 0 -> prior_scale_change = 1.0
    {
      bq.to_device(quad0.data(), quad0.size() * 4); bl.to_device(lin0.data(), n * 4);
      update(n, old_frames, prior_off, (float*)bw.ptr, max_count, (float*)bq.ptr, (float*)bl.ptr, STREAM0);
      bq.to_host(out_q.data(), quad0.size() * 4); bl.to_host(out_l.data(), n * 4);
      double md = 0;
      for (int i = 0; i < n; ++i) {
        int di = (i + 1) * (i + 2) / 2 - 1;
        md = std::max(md, std::fabs((double)out_q[di] - (quad0[di] + 1.0f)));
      }
      md = std::max(md, std::fabs((double)out_l[0] - (lin0[0] + prior_off)));
      report("update_linear_quad mc=0", md, 1e-6, n);
    }
    // max_count > 0 branch
    {
      int mc = 200;
      float old_f = 250.0f;  // > mc so old_prior_scale = 250/200
      double new_frames = old_f + cur_w;      // 350
      double old_ps = std::max((double)old_f, (double)mc) / mc;  // 1.25
      double new_ps = std::max(new_frames, (double)mc) / mc;     // 1.75
      double psc = 1.0 + (new_ps - old_ps);
      bq.to_device(quad0.data(), quad0.size() * 4); bl.to_device(lin0.data(), n * 4);
      update(n, old_f, prior_off, (float*)bw.ptr, mc, (float*)bq.ptr, (float*)bl.ptr, STREAM0);
      bq.to_host(out_q.data(), quad0.size() * 4); bl.to_host(out_l.data(), n * 4);
      double md = 0;
      for (int i = 0; i < n; ++i) {
        int di = (i + 1) * (i + 2) / 2 - 1;
        md = std::max(md, std::fabs((double)out_q[di] - (quad0[di] + (float)psc)));
      }
      md = std::max(md, std::fabs((double)out_l[0] - (lin0[0] + (float)(prior_off * psc))));
      report("update_linear_quad mc=200", md, 1e-5, n);
    }
  }

  // matmul_nt_t: C = alpha * A@B^T + beta*C ; A[M,K] lda, B[N,K] ldb
  {
    const int M = 20, N = 18, K = 17, lda = 18, ldb = 19, ldc = 18;
    std::vector<float> A(M * lda, 0.0f), B(N * ldb, 0.0f), C(M * ldc, 0.0f), out(M * ldc, 0.0f), ref(M * ldc, 0.0f);
    for (int i = 0; i < M; ++i) for (int k = 0; k < K; ++k) A[i * lda + k] = frand(seed);
    for (int j = 0; j < N; ++j) for (int k = 0; k < K; ++k) B[j * ldb + k] = frand(seed);
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) C[i * ldc + j] = frand(seed) * 0.1f;
    for (int i = 0; i < M; ++i) for (int j = 0; j < N; ++j) {
      double acc = 0;
      for (int k = 0; k < K; ++k) acc += (double)A[i * lda + k] * B[j * ldb + k];
      ref[i * ldc + j] = (float)(0.5 * acc + 2.0 * C[i * ldc + j]);
    }
    DevBuf ba, bb, bc; ba.alloc(A.size() * 4); bb.alloc(B.size() * 4); bc.alloc(C.size() * 4);
    ba.to_device(A.data(), A.size() * 4); bb.to_device(B.data(), B.size() * 4);
    bc.to_device(C.data(), C.size() * 4);
    mm_nt_t((const float*)ba.ptr, (const float*)bb.ptr, (float*)bc.ptr,
            M, N, K, lda, ldb, ldc, 0.5f, 2.0f, STREAM0);
    bc.to_host(out.data(), C.size() * 4);
    double md = 0, rm = 1e-30;
    for (int i = 0; i < (int)C.size(); ++i) {
      md = std::max(md, std::fabs((double)out[i] - ref[i]));
      rm = std::max(rm, std::fabs((double)ref[i]));
    }
    report("matmul_nt_t 20x18x17", md / rm, 2e-5, M * N);
  }

  // matmul_t_nt: C = alpha * A^T@B + beta*C ; A physical [K,M] lda, B [K,N] ldb
  {
    const int M = 20, N = 18, K = 17, lda = 20, ldb = 19, ldc = 18;
    std::vector<float> A(K * lda, 0.0f), B(K * ldb, 0.0f), C(M * ldc, 0.0f), out(M * ldc, 0.0f), ref(M * ldc, 0.0f);
    for (int k = 0; k < K; ++k) for (int m = 0; m < M; ++m) A[k * lda + m] = frand(seed);
    for (int k = 0; k < K; ++k) for (int j = 0; j < N; ++j) B[k * ldb + j] = frand(seed);
    for (int i = 0; i < M * N; ++i) C[i] = frand(seed) * 0.1f;
    for (int m = 0; m < M; ++m) for (int j = 0; j < N; ++j) {
      double acc = 0;
      for (int k = 0; k < K; ++k) acc += (double)A[k * lda + m] * B[k * ldb + j];
      ref[m * ldc + j] = (float)(0.5 * acc + 2.0 * C[m * ldc + j]);
    }
    DevBuf ba, bb, bc; ba.alloc(A.size() * 4); bb.alloc(B.size() * 4); bc.alloc(C.size() * 4);
    ba.to_device(A.data(), A.size() * 4); bb.to_device(B.data(), B.size() * 4);
    bc.to_device(C.data(), C.size() * 4);
    mm_t_nt((const float*)ba.ptr, (const float*)bb.ptr, (float*)bc.ptr,
            M, N, K, lda, ldb, ldc, 0.5f, 2.0f, STREAM0);
    bc.to_host(out.data(), C.size() * 4);
    double md = 0, rm = 1e-30;
    for (int i = 0; i < (int)C.size(); ++i) {
      md = std::max(md, std::fabs((double)out[i] - ref[i]));
      rm = std::max(rm, std::fabs((double)ref[i]));
    }
    report("matmul_t_nt 20x18x17", md / rm, 2e-5, M * N);
  }

  // matvec_t: y = alpha * A^T x + beta*y ; A[rows, lda], x[rows], y[cols]
  {
    const int rows = 17, cols = 40, lda = 41;
    std::vector<float> A(rows * lda, 0.0f), x(rows), y(cols), out(cols), ref(cols);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) A[i * lda + j] = frand(seed);
    for (auto& f : x) f = frand(seed);
    for (auto& f : y) f = frand(seed) * 0.1f;
    for (int c = 0; c < cols; ++c) {
      double acc = 0;
      for (int r = 0; r < rows; ++r) acc += (double)A[r * lda + c] * x[r];
      ref[c] = (float)(0.5 * acc + 2.0 * y[c]);
    }
    DevBuf ba, bx, by; ba.alloc(A.size() * 4); bx.alloc(rows * 4); by.alloc(cols * 4);
    ba.to_device(A.data(), A.size() * 4); bx.to_device(x.data(), rows * 4);
    by.to_device(y.data(), cols * 4);
    matvec_t((const float*)ba.ptr, (const float*)bx.ptr, (float*)by.ptr,
             rows, cols, lda, 0.5f, 2.0f, STREAM0);
    by.to_host(out.data(), cols * 4);
    double md = 0, rm = 1e-30;
    for (int c = 0; c < cols; ++c) {
      md = std::max(md, std::fabs((double)out[c] - ref[c]));
      rm = std::max(rm, std::fabs((double)ref[c]));
    }
    report("matvec_t 17x40", md / rm, 2e-5, cols);
  }
}

// ---------------------------------------------------------------------------
// chain_hmm  (penalize kernel + forward/backward host impls)
// ---------------------------------------------------------------------------

typedef void (*Fn_penalize)(const float*, int, int, int, float, float, float*, int, void*);
typedef void (*Fn_fwd)(const int*, const int*, const int*, const int*, const float*,
                       int, int, const float*, int, const float*, float*, void*);
typedef void (*Fn_bwd)(const int*, const int*, const int*, const int*, const float*,
                       int, int, const float*, int, const float*, const float*,
                       float*, float*, int, void*);

static void test_chain_hmm(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  Fn_penalize penalize = (Fn_penalize)sym<void*>(h, "triton_penalize_out_of_range_f32");
  Fn_fwd forward = (Fn_fwd)sym<void*>(h, "triton_chain_hmm_forward_f32");
  Fn_bwd backward = (Fn_bwd)sym<void*>(h, "triton_chain_hmm_backward_f32");

  unsigned seed = 81;

  // penalize: out += -scale*(val-limit) if val>limit; -scale*(val+limit) if val<-limit
  {
    const int rows = 33, cols = 71, is = 72, os = 71;
    std::vector<float> in(rows * is, 0.0f), out(rows * os, 0.0f), ref(rows * os, 0.0f);
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) in[i * is + j] = frand(seed) * 2.0f;
    for (int i = 0; i < rows * os; ++i) out[i] = frand(seed) * 0.5f;
    ref = out;
    const float limit = 0.8f, scale = 1.5f;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j) {
      double v = in[i * is + j];
      if (v > limit) ref[i * os + j] += -scale * (v - limit);
      else if (v < -limit) ref[i * os + j] += -scale * (v + limit);
    }
    DevBuf bi, bo; bi.alloc(rows * is * 4); bo.alloc(rows * os * 4);
    bi.to_device(in.data(), rows * is * 4); bo.to_device(out.data(), rows * os * 4);
    penalize((const float*)bi.ptr, rows, cols, is, limit, scale, (float*)bo.ptr, os, STREAM0);
    bo.to_host(out.data(), rows * os * 4);
    double md = 0;
    for (int i = 0; i < rows; ++i) for (int j = 0; j < cols; ++j)
      md = std::max(md, std::fabs((double)out[i * os + j] - ref[i * os + j]));
    report("penalize_out_of_range 33x71", md, 1e-5, rows * cols);
  }

  // ---- small 3-state HMM, 2 sequences ----
  // transitions t0..t3: (src->dst, pdf, prob)
  //   t0: 0->0 pdf0 0.5 ; t1: 0->1 pdf1 0.5 ; t2: 1->2 pdf2 1.0 ; t3: 2->2 pdf3 1.0
  const int hms = 3, ns = 2, ntrans = 4, npdf = 4, pstride = ns;
  std::vector<int> bt_first = {0, 1, 2}, bt_second = {1, 2, 4};
  std::vector<int> fwd_src = {0, 0, 1, 2};      // trans_hmm_state for forward = src
  std::vector<int> ft_first = {0, 2, 3}, ft_second = {2, 3, 4};
  std::vector<int> bwd_dst = {0, 1, 2, 2};      // trans_hmm_state for backward = dst
  std::vector<int> pdf = {0, 1, 2, 3};
  std::vector<float> tprob = {0.5f, 0.5f, 1.0f, 1.0f};
  std::vector<float> probs(npdf * pstride);
  for (auto& f : probs) f = 0.5f + 0.4f * (frand(seed) + 1.0f) * 0.5f;

  // forward: this_alpha[h,s] = sum_t prev_alpha[src[t],s]*tprob[t]*probs[pdf[t]*pstride+s]
  //                        / prev_alpha[hms,s]
  {
    std::vector<float> prev_alpha((hms + 1) * ns), this_alpha(hms * ns, 0.0f), out(hms * ns, 0.0f);
    for (int i = 0; i < hms; ++i) for (int s = 0; s < ns; ++s) prev_alpha[i * ns + s] = 0.5f + (frand(seed) + 1.0f) * 0.25f;
    for (int s = 0; s < ns; ++s) prev_alpha[hms * ns + s] = 1.0f;   // inv_arbitrary_scale
    std::vector<float> ref(hms * ns, 0.0f);
    for (int h = 0; h < hms; ++h) {
      int st = std::max(0, std::min(bt_first[h], ntrans));
      int en = std::max(st, std::min(bt_second[h], ntrans));
      for (int s = 0; s < ns; ++s) {
        double total = 0;
        for (int t = st; t < en; ++t)
          total += (double)prev_alpha[fwd_src[t] * ns + s] * tprob[t] * probs[pdf[t] * pstride + s];
        ref[h * ns + s] = (float)(total / prev_alpha[hms * ns + s]);
      }
    }
    DevBuf bbf, bbs, bts, bpdf, btp, bpr, bpa, bta;
    bbf.alloc(hms * 4); bbs.alloc(hms * 4); bts.alloc(ntrans * 4); bpdf.alloc(ntrans * 4);
    btp.alloc(ntrans * 4); bpr.alloc(probs.size() * 4); bpa.alloc(prev_alpha.size() * 4);
    bta.alloc(hms * ns * 4);
    bbf.to_device(bt_first.data(), hms * 4); bbs.to_device(bt_second.data(), hms * 4);
    bts.to_device(fwd_src.data(), ntrans * 4); bpdf.to_device(pdf.data(), ntrans * 4);
    btp.to_device(tprob.data(), ntrans * 4); bpr.to_device(probs.data(), probs.size() * 4);
    bpa.to_device(prev_alpha.data(), prev_alpha.size() * 4);
    forward((const int*)bbf.ptr, (const int*)bbs.ptr, (const int*)bts.ptr, (const int*)bpdf.ptr,
            (const float*)btp.ptr, ns, hms, (const float*)bpr.ptr, pstride,
            (const float*)bpa.ptr, (float*)bta.ptr, STREAM0);
    bta.to_host(out.data(), hms * ns * 4);
    double md = 0;
    for (int i = 0; i < hms * ns; ++i) md = std::max(md, std::fabs((double)out[i] - ref[i]));
    report("chain_hmm_forward 3st/2seq", md, 1e-6, hms * ns);
  }

  // backward: this_beta[h,s] = sum_t tprob*next_beta[dst,s]*probs[pdf,s] / scale
  //           log_prob_deriv[pdf,s] += factor * this_alpha[h,s]/scale
  {
    std::vector<float> this_alpha((hms + 1) * ns), next_beta(hms * ns), this_beta(hms * ns, 0.0f);
    std::vector<float> deriv(npdf * ns, 0.0f), outb(hms * ns, 0.0f), outd(npdf * ns, 0.0f);
    for (int i = 0; i < hms; ++i) for (int s = 0; s < ns; ++s) {
      this_alpha[i * ns + s] = 0.5f + (frand(seed) + 1.0f) * 0.25f;
      next_beta[i * ns + s] = 0.3f + (frand(seed) + 1.0f) * 0.2f;
    }
    for (int s = 0; s < ns; ++s) this_alpha[hms * ns + s] = 1.0f;
    std::vector<float> refb(hms * ns, 0.0f), refd(npdf * ns, 0.0f);
    for (int h = 0; h < hms; ++h) {
      int st = std::max(0, std::min(ft_first[h], ntrans));
      int en = std::max(st, std::min(ft_second[h], ntrans));
      for (int s = 0; s < ns; ++s) {
        double total = 0;
        double occupation = (double)this_alpha[h * ns + s] / this_alpha[hms * ns + s];
        for (int t = st; t < en; ++t) {
          double factor = (double)tprob[t] * next_beta[bwd_dst[t] * ns + s] * probs[pdf[t] * pstride + s];
          total += factor;
          refd[pdf[t] * ns + s] += (float)(factor * occupation);
        }
        refb[h * ns + s] = (float)(total / this_alpha[hms * ns + s]);
      }
    }
    DevBuf bff, bfs, bts, bpdf, btp, bpr, bta, bnb, btb, bld;
    bff.alloc(hms * 4); bfs.alloc(hms * 4); bts.alloc(ntrans * 4); bpdf.alloc(ntrans * 4);
    btp.alloc(ntrans * 4); bpr.alloc(probs.size() * 4); bta.alloc(this_alpha.size() * 4);
    bnb.alloc(hms * ns * 4); btb.alloc(hms * ns * 4); bld.alloc(npdf * ns * 4);
    bff.to_device(ft_first.data(), hms * 4); bfs.to_device(ft_second.data(), hms * 4);
    bts.to_device(bwd_dst.data(), ntrans * 4); bpdf.to_device(pdf.data(), ntrans * 4);
    btp.to_device(tprob.data(), ntrans * 4); bpr.to_device(probs.data(), probs.size() * 4);
    bta.to_device(this_alpha.data(), this_alpha.size() * 4);
    bnb.to_device(next_beta.data(), hms * ns * 4);
    bld.to_device(deriv.data(), npdf * ns * 4);   // host impl reads old deriv
    backward((const int*)bff.ptr, (const int*)bfs.ptr, (const int*)bts.ptr, (const int*)bpdf.ptr,
             (const float*)btp.ptr, ns, hms, (const float*)bpr.ptr, pstride,
             (const float*)bta.ptr, (const float*)bnb.ptr, (float*)btb.ptr,
             (float*)bld.ptr, ns, STREAM0);
    btb.to_host(outb.data(), hms * ns * 4);
    bld.to_host(outd.data(), npdf * ns * 4);
    double md = 0;
    for (int i = 0; i < hms * ns; ++i) md = std::max(md, std::fabs((double)outb[i] - refb[i]));
    for (int i = 0; i < npdf * ns; ++i) md = std::max(md, std::fabs((double)outd[i] - refd[i]));
    report("chain_hmm_backward 3st/2seq", md, 1e-6, hms * ns + npdf * ns);
  }
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// sparse_ops
// ---------------------------------------------------------------------------

typedef void (*Fn_cfs)(float*, int, int, int, const int*, const int*, const float*, void*);
typedef void (*Fn_cfs_t)(float*, int, int, int, const int*, const int*, const float*, void*);
typedef void (*Fn_asmat)(float*, int, int, int, float, const int*, const int*, const float*, void*);
typedef void (*Fn_asmat_t)(float*, int, int, int, float, const int*, const int*, const float*, void*);
typedef void (*Fn_tms)(const float*, int, int, int, const int*, const int*, const float*, float*, void*);
typedef void (*Fn_tms_t)(const float*, int, int, int, const int*, const int*, const float*, float*, void*);
typedef void (*Fn_selrows)(const int*, int*, float*, const int*, int, const int*, const int*, const float*, void*);

static void test_sparse_ops(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  auto copy_from_smat = (Fn_cfs)sym<void*>(h, "triton_copy_from_smat_f32");
  auto copy_from_smat_trans = (Fn_cfs_t)sym<void*>(h, "triton_copy_from_smat_trans_f32");
  auto add_smat = (Fn_asmat)sym<void*>(h, "triton_add_smat_f32");
  auto add_smat_trans = (Fn_asmat_t)sym<void*>(h, "triton_add_smat_trans_f32");
  auto trace_mat_smat = (Fn_tms)sym<void*>(h, "triton_trace_mat_smat_f32");
  auto trace_mat_smat_trans = (Fn_tms_t)sym<void*>(h, "triton_trace_mat_smat_trans_f32");
  auto select_rows = (Fn_selrows)sym<void*>(h, "triton_select_rows_f32");

  struct Csr { int rows, cols, stride, nz; std::vector<int> rp, ci; std::vector<float> val; };
  unsigned seed = 77;
  const Csr csrs[] = {
    [&]{ Csr c{4, 6, 6, 7}; c.rp={0,2,2,4,7}; c.ci={0,3, 1,5, 0,2,4};
        c.val.resize(7); for (auto& v : c.val) v = frand(seed); return c; }(),
    [&]{ Csr c{9, 12, 13, 17}; c.rp={0,3,4,4,7,9,10,12,15,17};
        c.ci.resize(17); for (auto& v : c.ci) v = (int)(frand(seed) * 40.0f + 60.0f) % 12;
        c.val.resize(17); for (auto& v : c.val) v = frand(seed) * 2.0f; return c; }(),
  };

  for (const Csr& c : csrs) {
    // copy_from_smat: mat[i*stride + ci[nz]] = val[nz]
    {
      int span = c.rows * c.stride;
      std::vector<float> m(span, 0.25f), out(span, -1e30f);
      DevBuf bm, brp, bci, bval;
      bm.alloc(span * 4); brp.alloc((c.rows + 1) * 4); bci.alloc(c.nz * 4); bval.alloc(c.nz * 4);
      bm.to_device(m.data(), span * 4); brp.to_device(c.rp.data(), (c.rows + 1) * 4);
      bci.to_device(c.ci.data(), c.nz * 4); bval.to_device(c.val.data(), c.nz * 4);
      copy_from_smat((float*)bm.ptr, c.rows, c.cols, c.stride, (const int*)brp.ptr,
                     (const int*)bci.ptr, (const float*)bval.ptr, STREAM0);
      bm.to_host(out.data(), span * 4);
      std::vector<float> ref = m;
      for (int i = 0; i < c.rows; ++i)
        for (int nz = c.rp[i]; nz < c.rp[i + 1]; ++nz)
          ref[i * c.stride + c.ci[nz]] = c.val[nz];
      double md = 0;
      for (int k = 0; k < span; ++k) md = std::max(md, std::fabs((double)out[k] - ref[k]));
      char nm[64]; std::snprintf(nm, 64, "copy_from_smat %dx%d nz=%d", c.rows, c.cols, c.nz);
      report(nm, md, 0, span);
    }
    // copy_from_smat_trans: mat[j*stride + i] = val[nz]
    // (smat entry (i,j); mat is (mat_rows x smat_rows) = (c.cols x c.rows))
    {
      int smat_rows = c.rows, mat_rows = c.cols, stride = smat_rows;
      int span = mat_rows * stride;
      std::vector<float> m(span, 0.5f), out(span, -1e30f);
      DevBuf bm, brp, bci, bval;
      bm.alloc(span * 4); brp.alloc((c.rows + 1) * 4); bci.alloc(c.nz * 4); bval.alloc(c.nz * 4);
      bm.to_device(m.data(), span * 4); brp.to_device(c.rp.data(), (c.rows + 1) * 4);
      bci.to_device(c.ci.data(), c.nz * 4); bval.to_device(c.val.data(), c.nz * 4);
      copy_from_smat_trans((float*)bm.ptr, smat_rows, mat_rows, stride,
                           (const int*)brp.ptr, (const int*)bci.ptr, (const float*)bval.ptr, STREAM0);
      bm.to_host(out.data(), span * 4);
      std::vector<float> ref = m;
      for (int i = 0; i < c.rows; ++i)
        for (int nz = c.rp[i]; nz < c.rp[i + 1]; ++nz)
          ref[c.ci[nz] * stride + i] = c.val[nz];
      double md = 0;
      for (int k = 0; k < span; ++k) md = std::max(md, std::fabs((double)out[k] - ref[k]));
      char nm[64]; std::snprintf(nm, 64, "copy_from_smat_trans %dx%d", mat_rows, smat_rows);
      report(nm, md, 0, span);
    }
    // add_smat / add_smat_trans
    for (int trans = 0; trans < 2; ++trans) {
      float alpha = 0.75f;
      int smat_rows = c.rows, mat_rows = trans ? c.cols : c.rows;
      int stride = trans ? c.rows : c.stride;
      int span = mat_rows * stride;
      std::vector<float> m(span), out(span, -1e30f);
      for (auto& v : m) v = frand(seed);
      DevBuf bm, brp, bci, bval;
      bm.alloc(span * 4); brp.alloc((c.rows + 1) * 4); bci.alloc(c.nz * 4); bval.alloc(c.nz * 4);
      bm.to_device(m.data(), span * 4); brp.to_device(c.rp.data(), (c.rows + 1) * 4);
      bci.to_device(c.ci.data(), c.nz * 4); bval.to_device(c.val.data(), c.nz * 4);
      if (trans)
        add_smat_trans((float*)bm.ptr, smat_rows, mat_rows, stride, alpha,
                       (const int*)brp.ptr, (const int*)bci.ptr, (const float*)bval.ptr, STREAM0);
      else
        add_smat((float*)bm.ptr, c.rows, c.cols, c.stride, alpha,
                 (const int*)brp.ptr, (const int*)bci.ptr, (const float*)bval.ptr, STREAM0);
      bm.to_host(out.data(), span * 4);
      std::vector<float> ref = m;
      for (int i = 0; i < c.rows; ++i)
        for (int nz = c.rp[i]; nz < c.rp[i + 1]; ++nz) {
          if (trans) ref[c.ci[nz] * stride + i] += alpha * c.val[nz];
          else       ref[i * stride + c.ci[nz]] += alpha * c.val[nz];
        }
      double md = 0, rm = 1e-30;
      for (int k = 0; k < span; ++k) {
        md = std::max(md, std::fabs((double)out[k] - ref[k]));
        rm = std::max(rm, std::fabs((double)ref[k]));
      }
      char nm[64]; std::snprintf(nm, 64, "%s %dx%d", trans ? "add_smat_trans" : "add_smat", mat_rows, smat_rows);
      report(nm, md / rm, 1e-6, span);
    }
    // trace_mat_smat: trace_vec[nz] = mat[ci[nz]*stride + i] * val[nz]
    // trace_mat_smat_trans: trace_vec[nz] = mat[i*stride + ci[nz]] * val[nz]
    // trace_mat_smat:         mat is (mat_rows x smat_rows) = (c.cols x c.rows)
    // trace_mat_smat_trans:   mat is (smat_rows x mat_cols) = (c.rows x c.cols)
    for (int trans = 0; trans < 2; ++trans) {
      int smat_rows = c.rows;
      int mat_rows = trans ? c.rows : c.cols;   // ABI 3rd param name differs
      int stride = trans ? c.stride : c.rows;
      int span = mat_rows * stride;
      std::vector<float> m(span), out(c.nz, -1e30f), ref(c.nz);
      for (auto& v : m) v = frand(seed);
      DevBuf bm, brp, bci, bval, btv;
      bm.alloc(span * 4); brp.alloc((c.rows + 1) * 4); bci.alloc(c.nz * 4);
      bval.alloc(c.nz * 4); btv.alloc(c.nz * 4);
      bm.to_device(m.data(), span * 4); brp.to_device(c.rp.data(), (c.rows + 1) * 4);
      bci.to_device(c.ci.data(), c.nz * 4); bval.to_device(c.val.data(), c.nz * 4);
      btv.to_device(out.data(), c.nz * 4);
      if (trans)
        trace_mat_smat_trans((const float*)bm.ptr, smat_rows, mat_rows, stride,
                             (const int*)brp.ptr, (const int*)bci.ptr,
                             (const float*)bval.ptr, (float*)btv.ptr, STREAM0);
      else
        trace_mat_smat((const float*)bm.ptr, smat_rows, mat_rows, stride,
                       (const int*)brp.ptr, (const int*)bci.ptr,
                       (const float*)bval.ptr, (float*)btv.ptr, STREAM0);
      btv.to_host(out.data(), c.nz * 4);
      for (int i = 0; i < c.rows; ++i)
        for (int nz = c.rp[i]; nz < c.rp[i + 1]; ++nz)
          ref[nz] = trans ? m[i * stride + c.ci[nz]] * c.val[nz]
                          : m[c.ci[nz] * stride + i] * c.val[nz];
      double md = 0;
      for (int k = 0; k < c.nz; ++k) md = std::max(md, std::fabs((double)out[k] - ref[k]));
      char nm[64]; std::snprintf(nm, 64, "%s nz=%d", trans ? "trace_mat_smat_trans" : "trace_mat_smat", c.nz);
      report(nm, md, 1e-5, c.nz);
    }
    // select_rows: copy selected CSR rows
    {
      int sel = c.rows / 2 + 1;
      std::vector<int> ridx(sel);
      for (int k = 0; k < sel; ++k) ridx[k] = (k * 3 + 1) % c.rows;
      std::vector<int> out_ci(c.nz, -1), ref_ci(c.nz);
      std::vector<float> out_v(c.nz, -1e30f), ref_v(c.nz);
      std::vector<int> orp(sel + 1);
      orp[0] = 0;
      for (int k = 0; k < sel; ++k) orp[k + 1] = orp[k] + (c.rp[ridx[k] + 1] - c.rp[ridx[k]]);
      DevBuf borp, boci, bov, bridx, birp, bici, biv;
      borp.alloc((sel + 1) * 4); boci.alloc(c.nz * 4); bov.alloc(c.nz * 4);
      bridx.alloc(sel * 4); birp.alloc((c.rows + 1) * 4); bici.alloc(c.nz * 4); biv.alloc(c.nz * 4);
      borp.to_device(orp.data(), (sel + 1) * 4); boci.to_device(out_ci.data(), c.nz * 4);
      bov.to_device(out_v.data(), c.nz * 4); bridx.to_device(ridx.data(), sel * 4);
      birp.to_device(c.rp.data(), (c.rows + 1) * 4); bici.to_device(c.ci.data(), c.nz * 4);
      biv.to_device(c.val.data(), c.nz * 4);
      select_rows((const int*)borp.ptr, (int*)boci.ptr, (float*)bov.ptr,
                  (const int*)bridx.ptr, sel, (const int*)birp.ptr,
                  (const int*)bici.ptr, (const float*)biv.ptr, STREAM0);
      boci.to_host(out_ci.data(), c.nz * 4); bov.to_host(out_v.data(), c.nz * 4);
      int total = orp[sel];
      for (int k = 0; k < sel; ++k) {
        int in_i = ridx[k], in_s = c.rp[in_i], in_e = c.rp[in_i + 1], out_s = orp[k];
        for (int t = 0; t < in_e - in_s; ++t) {
          ref_ci[out_s + t] = c.ci[in_s + t];
          ref_v[out_s + t] = c.val[in_s + t];
        }
      }
      double md = 0;
      for (int k = 0; k < total; ++k) {
        md = std::max(md, std::fabs((double)out_ci[k] - ref_ci[k]));
        md = std::max(md, std::fabs((double)out_v[k] - ref_v[k]));
      }
      char nm[64]; std::snprintf(nm, 64, "select_rows sel=%d nz=%d", sel, total);
      report(nm, md, 0, total * 2);
    }
  }
}
// ---------------------------------------------------------------------------
// cmvn (cudafeat)
// ---------------------------------------------------------------------------

typedef void (*Fn_cstats)(const float*, float*, int, int, int, int, void*);
typedef void (*Fn_acmvn)(const float*, const float*, const float*, const float*,
                         float*, int, int, int, int, int, int, int, int, int, int, void*);
typedef void (*Fn_acmvnb)(const float*, const float*, float*, int, int, int, int,
                          int, int, int, int, int, int, void*);

static void test_cmvn(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  auto cstats = (Fn_cstats)sym<void*>(h, "triton_compute_cmvn_stats_f32");
  auto acmvn = (Fn_acmvn)sym<void*>(h, "triton_apply_cmvn_f32");
  auto acmvnb = (Fn_acmvnb)sym<void*>(h, "triton_apply_cmvn_batched_f32");

  unsigned seed = 31;

  // ---- compute_cmvn_stats: inclusive prefix sums of x and x^2 ----
  {
    struct Shape { int frames, dim, ldd, lds; };
    const Shape sh[] = {{1, 3, 3, 6}, {64, 40, 40, 80}, {100, 23, 24, 46}};
    for (const Shape& s : sh) {
      int dspan = s.frames * s.ldd, sspan = s.frames * s.lds;
      std::vector<float> x(dspan), out(sspan, -1e30f), ref(sspan);
      for (int i = 0; i < s.frames; ++i) for (int c = 0; c < s.dim; ++c)
        x[i * s.ldd + c] = frand(seed);
      DevBuf bx, bs;
      bx.alloc(dspan * 4); bs.alloc(sspan * 4);
      bx.to_device(x.data(), dspan * 4); bs.to_device(out.data(), sspan * 4);
      cstats((const float*)bx.ptr, (float*)bs.ptr, s.frames, s.dim, s.ldd, s.lds, STREAM0);
      bs.to_host(out.data(), sspan * 4);
      for (int c = 0; c < s.dim; ++c) {
        double sum = 0, sum2 = 0;
        for (int i = 0; i < s.frames; ++i) {
          double v = x[i * s.ldd + c];
          sum += v; sum2 += v * v;
          ref[i * s.lds + c * 2] = (float)sum;
          ref[i * s.lds + c * 2 + 1] = (float)sum2;
        }
      }
      double md = 0, rm = 1e-30;
      for (int i = 0; i < s.frames; ++i) for (int k = 0; k < 2 * s.dim; ++k) {
        md = std::max(md, std::fabs((double)out[i * s.lds + k] - ref[i * s.lds + k]));
        rm = std::max(rm, std::fabs((double)ref[i * s.lds + k]));
      }
      char nm[64]; std::snprintf(nm, 64, "compute_cmvn_stats %dx%d", s.frames, s.dim);
      report(nm, md / rm, 2e-5, s.frames * 2 * s.dim);
    }
  }

  // ---- apply_cmvn (no global/speaker smoothing) ----
  {
    struct Shape { int rows, cols, window; };
    const Shape sh[] = {{1, 7, 100}, {8, 40, 3}, {50, 23, 10}};
    for (const Shape& s : sh) {
      int ispan = s.rows * s.cols, ospan = s.rows * s.cols, sspan = s.rows * 2 * s.cols;
      std::vector<float> fi(ispan), st(sspan), fo(ospan, -1e30f), ref(ospan);
      for (auto& v : fi) v = frand(seed) * 3.0f;
      for (int r = 0; r < s.rows; ++r) {
        double sum = 0, sum2 = 0;  // fresh prefix stats from fi (rows==frames)
        // build stats row-by-row as we go
        for (int c = 0; c < s.cols; ++c) {
          double su = 0, su2 = 0;
          for (int i = 0; i <= r; ++i) {
            double v = fi[i * s.cols + c];
            su += v; su2 += v * v;
            if (i == r) {}
          }
          // use per-frame prefix (recompute below in second pass)
        }
      }
      // simpler: compute stats array first
      std::vector<float> stats(sspan, 0.0f);
      for (int c = 0; c < s.cols; ++c) {
        double su = 0, su2 = 0;
        for (int i = 0; i < s.rows; ++i) {
          double v = fi[i * s.cols + c];
          su += v; su2 += v * v;
          stats[i * 2 * s.cols + 2 * c] = (float)su;
          stats[i * 2 * s.cols + 2 * c + 1] = (float)su2;
        }
      }
      st = stats;
      DevBuf bfi, bst, bgs, bss, bfo;
      bfi.alloc(ispan * 4); bst.alloc(sspan * 4); bfo.alloc(ospan * 4);
      bfi.to_device(fi.data(), ispan * 4); bst.to_device(st.data(), sspan * 4);
      bfo.to_device(fo.data(), ospan * 4);
      acmvn((const float*)bfi.ptr, (const float*)bst.ptr, nullptr, nullptr,
            (float*)bfo.ptr, s.window, s.rows, s.cols, 0, 0,
            s.cols, 2 * s.cols, 0, 0, s.cols, STREAM0);
      bfo.to_host(fo.data(), ospan * 4);
      for (int r = 0; r < s.rows; ++r) {
        double wl = (double)(r + 1 < s.window ? r + 1 : s.window);
        for (int c = 0; c < s.cols; ++c) {
          double sum = st[r * 2 * s.cols + 2 * c];
          double sum2 = st[r * 2 * s.cols + 2 * c + 1];
          if (r >= s.window) {
            int o = r - s.window;
            sum -= st[o * 2 * s.cols + 2 * c];
            sum2 -= st[o * 2 * s.cols + 2 * c + 1];
          }
          double mean = sum / wl;
          double var = sum2 / wl - mean * mean;
          if (var < 1e-20) var = 1e-20;
          double v = fi[r * s.cols + c];
          ref[r * s.cols + c] = (float)((v - mean) / sqrt(var));
        }
      }
      double md = 0;
      for (int k = 0; k < ospan; ++k) md = std::max(md, std::fabs((double)fo[k] - ref[k]));
      char nm[64]; std::snprintf(nm, 64, "apply_cmvn %dx%d w=%d", s.rows, s.cols, s.window);
      report(nm, md, 2e-4, ospan);
    }
  }

  // ---- apply_cmvn_batched (host path: per-lane mean / unbiased std) ----
  {
    struct Shape { int lanes, frames, dim; };
    const Shape sh[] = {{2, 4, 5}, {3, 17, 23}};
    for (const Shape& s : sh) {
      int ldi = s.dim, lds = 2 * s.dim, ldo = s.dim;
      int bsi = s.frames * ldi, bss = s.frames * lds, bso = s.frames * ldo;
      int in_elems = s.lanes * bsi, out_elems = s.lanes * bso;
      std::vector<float> in(in_elems), out(out_elems, -1e30f), ref(out_elems);
      for (auto& v : in) v = frand(seed) * 5.0f;
      DevBuf bin, bst, bout;
      bin.alloc(in_elems * 4); bst.alloc(s.lanes * bss * 4); bout.alloc(out_elems * 4);
      bin.to_device(in.data(), in_elems * 4); bout.to_device(out.data(), out_elems * 4);
      acmvnb((const float*)bin.ptr, (const float*)bst.ptr, (float*)bout.ptr,
             100, s.lanes, s.frames, s.dim, ldi, lds, ldo,
             bsi, bss, bso, STREAM0);
      bout.to_host(out.data(), out_elems * 4);
      for (int lane = 0; lane < s.lanes; ++lane) {
        for (int c = 0; c < s.dim; ++c) {
          double mean = 0;
          for (int f = 0; f < s.frames; ++f)
            mean += in[lane * bsi + f * ldi + c];
          mean /= s.frames;
          double var = 0;
          for (int f = 0; f < s.frames; ++f) {
            double d = in[lane * bsi + f * ldi + c] - mean;
            var += d * d;
          }
          var /= (s.frames - 1);
          double sd = sqrt(var); if (sd < 1e-8) sd = 1e-8;
          for (int f = 0; f < s.frames; ++f)
            ref[lane * bso + f * ldo + c] =
                (float)((in[lane * bsi + f * ldi + c] - mean) / sd);
        }
      }
      double md = 0;
      for (int k = 0; k < out_elems; ++k)
        md = std::max(md, std::fabs((double)out[k] - ref[k]));
      char nm[64]; std::snprintf(nm, 64, "apply_cmvn_batched %dx%dx%d", s.lanes, s.frames, s.dim);
      report(nm, md, 1e-4, out_elems);
    }
  }
}
// ---------------------------------------------------------------------------
// vec_seq_ops (14 ABI functions)
// ---------------------------------------------------------------------------

typedef void (*Fn_vs_one)(float*, int, void*);
typedef void (*Fn_vs_seq)(float*, int, float, void*);
typedef void (*Fn_vs_ceil)(float*, float, float*, int, void*);
typedef void (*Fn_vs_splice)(float*, const float*, const int*,
                             int, int, int, int, int, int, void*);
typedef void (*Fn_vs_rowranges)(float*, int, int, int, const float*,
                                int, int, int, const int*, void*);
typedef void (*Fn_vs_addtorows)(float, float*, const float*, const int*,
                                int, int, int, int, void*);
typedef void (*Fn_vs_copytorows)(float*, const float*, int, int, int, int, void*);
typedef void (*Fn_vs_mask)(float*, const int8_t*, int, int, int, int, void*);
typedef void (*Fn_vs_eqmask)(const float*, const float*, float*,
                             int, int, int, int, int, void*);
typedef void (*Fn_vs_mulrows)(float*, const float*, const int*,
                              int, int, int, int, void*);
typedef void (*Fn_vs_matmatdiv)(const float*, const float*, const float*, float*,
                                int, int, int, int, int, int, void*);

static void test_vec_seq_ops(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  auto vec_set_one = (Fn_vs_one)sym<void*>(h, "triton_vec_set_one_f32");
  auto sequence = (Fn_vs_seq)sym<void*>(h, "triton_sequence_f32");
  auto apply_ceiling = (Fn_vs_ceil)sym<void*>(h, "triton_vec_apply_ceiling_f32");
  auto apply_floor = (Fn_vs_ceil)sym<void*>(h, "triton_vec_apply_floor_f32");
  auto splice = (Fn_vs_splice)sym<void*>(h, "triton_splice_f32");
  auto randomize = (Fn_vs_splice)sym<void*>(h, "triton_randomize_f32");
  auto add_row_ranges = (Fn_vs_rowranges)sym<void*>(h, "triton_add_row_ranges_f32");
  auto sum_column_ranges = (Fn_vs_rowranges)sym<void*>(h, "triton_sum_column_ranges_f32");
  auto add_to_rows = (Fn_vs_addtorows)sym<void*>(h, "triton_add_to_rows_f32");
  auto copy_to_rows = (Fn_vs_copytorows)sym<void*>(h, "triton_copy_to_rows_f32");
  auto apply_mask = (Fn_vs_mask)sym<void*>(h, "triton_apply_mask_f32");
  auto equal_element_mask = (Fn_vs_eqmask)sym<void*>(h, "triton_equal_element_mask_f32");
  auto mul_rows = (Fn_vs_mulrows)sym<void*>(h, "triton_mul_rows_f32");
  auto set_mat_mat_div = (Fn_vs_matmatdiv)sym<void*>(h, "triton_set_mat_mat_div_mat_f32");

  unsigned seed = 91;

  // 1. vec_set_one
  for (int n : {100, 1000}) {
    DevBuf bd; bd.alloc(n * 4);
    std::vector<float> out(n, -1e30f);
    vec_set_one((float*)bd.ptr, n, STREAM0);
    bd.to_host(out.data(), n * 4);
    double md = 0; for (int i = 0; i < n; ++i) md = std::max(md, std::fabs(out[i] - 1.0));
    char nm[64]; std::snprintf(nm, 64, "vec_set_one n=%d", n);
    report(nm, md, 0, n);
  }

  // 2. sequence
  {
    int n = 700; float base = 2.5f;
    DevBuf bd; bd.alloc(n * 4);
    std::vector<float> out(n, -1e30f);
    sequence((float*)bd.ptr, n, base, STREAM0);
    bd.to_host(out.data(), n * 4);
    double md = 0; for (int i = 0; i < n; ++i) md = std::max(md, std::fabs((double)out[i] - (base + i)));
    report("sequence base=2.5", md, 0, n);
  }

  // 3. splice: y[j,i] = x[clamp(j+off[i/in_cols],0,in_rows-1), i%in_cols]
  for (int variant = 0; variant < 2; ++variant) {
    int in_rows = 8, in_cols = 4, out_rows = 5, out_cols = 20;
    std::vector<int> off = variant ? std::vector<int>{-3, 0, 7, -1, 3}
                                   : std::vector<int>{2, 0, -1, 1, 3};
    std::vector<float> x(in_rows * in_cols), out(out_rows * out_cols, -1e30f);
    for (auto& v : x) v = frand(seed);
    DevBuf by, bx, bo;
    by.alloc(out_rows * out_cols * 4); bx.alloc(x.size() * 4); bo.alloc(off.size() * 4);
    bx.to_device(x.data(), x.size() * 4); bo.to_device(off.data(), off.size() * 4);
    splice((float*)by.ptr, (const float*)bx.ptr, (const int*)bo.ptr,
           out_rows, out_cols, out_cols, in_rows, in_cols, in_cols, STREAM0);
    by.to_host(out.data(), out_rows * out_cols * 4);
    double md = 0;
    for (int j = 0; j < out_rows; ++j)
      for (int i = 0; i < out_cols; ++i) {
        int sr = j + off[i / in_cols];
        sr = std::max(0, std::min(sr, in_rows - 1));
        float ref = x[sr * in_cols + i % in_cols];
        md = std::max(md, std::fabs((double)out[j * out_cols + i] - ref));
      }
    char nm[64]; std::snprintf(nm, 64, "splice 5x20<-8x4 off%d", variant);
    report(nm, md, 0, out_rows * out_cols);
  }

  // 4. randomize: y[j,i] = x[copy_from[j], i]
  {
    int rows = 6, cols = 4;
    std::vector<int> cf = {2, 0, 5, 1, 3, 4};
    std::vector<float> x(rows * cols), out(rows * cols, -1e30f);
    for (auto& v : x) v = frand(seed);
    DevBuf by, bx, bc;
    by.alloc(rows * cols * 4); bx.alloc(x.size() * 4); bc.alloc(cf.size() * 4);
    bx.to_device(x.data(), x.size() * 4); bc.to_device(cf.data(), cf.size() * 4);
    randomize((float*)by.ptr, (const float*)bx.ptr, (const int*)bc.ptr,
              rows, cols, cols, rows, cols, cols, STREAM0);
    by.to_host(out.data(), rows * cols * 4);
    double md = 0;
    for (int j = 0; j < rows; ++j)
      for (int i = 0; i < cols; ++i)
        md = std::max(md, std::fabs((double)out[j * cols + i] - x[cf[j] * cols + i]));
    report("randomize 6x4", md, 0, rows * cols);
  }

  // 5/6. vec_apply_ceiling / vec_apply_floor
  for (int which = 0; which < 2; ++which) {
    int dim = 300; float bound = which ? -1.5f : 2.5f;
    std::vector<float> v(dim), out(dim, -1e30f), cnt(dim, -1e30f), refc(dim);
    for (auto& x : v) x = frand(seed) * 6.0f - 3.0f;
    DevBuf bv, bcnt;
    bv.alloc(dim * 4); bcnt.alloc(dim * 4);
    bv.to_device(v.data(), dim * 4);
    if (which)
      apply_floor((float*)bv.ptr, bound, (float*)bcnt.ptr, dim, STREAM0);
    else
      apply_ceiling((float*)bv.ptr, bound, (float*)bcnt.ptr, dim, STREAM0);
    bv.to_host(out.data(), dim * 4); bcnt.to_host(cnt.data(), dim * 4);
    double md = 0;
    for (int i = 0; i < dim; ++i) {
      bool hit = which ? (v[i] < bound) : (v[i] > bound);
      float rv = hit ? bound : v[i];
      refc[i] = hit ? 1.0f : 0.0f;
      md = std::max(md, std::fabs((double)out[i] - rv));
      md = std::max(md, std::fabs((double)cnt[i] - refc[i]));
    }
    char nm[64]; std::snprintf(nm, 64, "vec_apply_%s", which ? "floor" : "ceiling");
    report(nm, md, 0, dim);
  }

  // 7. add_row_ranges: data[r,c] += sum(src[rr,c], rr in [first,second))
  {
    int rows = 4, cols = 6, srows = 5;
    std::vector<int> idx = {0, 2, 1, 3, 2, 4, 0, 1};
    std::vector<float> d(rows * cols), src(srows * cols), out(rows * cols, -1e30f);
    for (auto& v : d) v = frand(seed); for (auto& v : src) v = frand(seed);
    DevBuf bdd, bs, bi;
    bdd.alloc(d.size() * 4); bs.alloc(src.size() * 4); bi.alloc(idx.size() * 4);
    bdd.to_device(d.data(), d.size() * 4); bs.to_device(src.data(), src.size() * 4);
    bi.to_device(idx.data(), idx.size() * 4);
    add_row_ranges((float*)bdd.ptr, rows, cols, cols, (const float*)bs.ptr,
                   srows, cols, cols, (const int*)bi.ptr, STREAM0);
    bdd.to_host(out.data(), d.size() * 4);
    double md = 0;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c) {
        float acc = 0;
        for (int rr = idx[2 * r]; rr < idx[2 * r + 1]; ++rr) acc += src[rr * cols + c];
        md = std::max(md, std::fabs((double)out[r * cols + c] - (d[r * cols + c] + acc)));
      }
    report("add_row_ranges 4x6<-5x6", md, 1e-6, rows * cols);
  }

  // 8. add_to_rows: dst[reorder[j],i] += alpha*src[j,i]
  {
    int rows = 5, cols = 6; float alpha = 0.75f;
    std::vector<int> reorder = {2, 0, 4, 1, 3};
    std::vector<float> dst(rows * cols), src(rows * cols), out(rows * cols, -1e30f);
    for (auto& v : dst) v = frand(seed); for (auto& v : src) v = frand(seed);
    DevBuf bdst, bsrc, brd;
    bdst.alloc(dst.size() * 4); bsrc.alloc(src.size() * 4); brd.alloc(reorder.size() * 4);
    bdst.to_device(dst.data(), dst.size() * 4); bsrc.to_device(src.data(), src.size() * 4);
    brd.to_device(reorder.data(), reorder.size() * 4);
    add_to_rows(alpha, (float*)bdst.ptr, (const float*)bsrc.ptr, (const int*)brd.ptr,
                rows, cols, cols, cols, STREAM0);
    bdst.to_host(out.data(), dst.size() * 4);
    std::vector<float> ref = dst;
    for (int j = 0; j < rows; ++j)
      for (int i = 0; i < cols; ++i) ref[reorder[j] * cols + i] += alpha * src[j * cols + i];
    double md = 0;
    for (int k = 0; k < rows * cols; ++k) md = std::max(md, std::fabs((double)out[k] - ref[k]));
    report("add_to_rows 5x6", md, 1e-6, rows * cols);
  }

  // 9. copy_to_rows (simplified contiguous)
  {
    int rows = 5, cols = 6;
    std::vector<float> src(rows * cols), out(rows * cols, -1e30f);
    for (auto& v : src) v = frand(seed);
    DevBuf bdst, bsrc;
    bdst.alloc(src.size() * 4); bsrc.alloc(src.size() * 4);
    bsrc.to_device(src.data(), src.size() * 4);
    copy_to_rows((float*)bdst.ptr, (const float*)bsrc.ptr, rows, cols, cols, cols, STREAM0);
    bdst.to_host(out.data(), src.size() * 4);
    double md = 0;
    for (int k = 0; k < rows * cols; ++k) md = std::max(md, std::fabs((double)out[k] - src[k]));
    report("copy_to_rows 5x6", md, 0, rows * cols);
  }

  // 10. sum_column_ranges: data[r,c] = sum(src[r,cc], cc in [first,second))
  {
    int rows = 4, cols = 6, scols = 6;
    std::vector<int> idx = {0, 2, 1, 3, 2, 4, 0, 1, 3, 5, 2, 4};
    std::vector<float> src(rows * scols), out(rows * cols, -1e30f);
    for (auto& v : src) v = frand(seed);
    DevBuf bdd, bs, bi;
    bdd.alloc(out.size() * 4); bs.alloc(src.size() * 4); bi.alloc(idx.size() * 4);
    bs.to_device(src.data(), src.size() * 4); bi.to_device(idx.data(), idx.size() * 4);
    sum_column_ranges((float*)bdd.ptr, rows, cols, cols, (const float*)bs.ptr,
                      rows, scols, scols, (const int*)bi.ptr, STREAM0);
    bdd.to_host(out.data(), out.size() * 4);
    double md = 0;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c) {
        float acc = 0;
        for (int cc = idx[2 * c]; cc < idx[2 * c + 1]; ++cc) acc += src[r * scols + cc];
        md = std::max(md, std::fabs((double)out[r * cols + c] - acc));
      }
    report("sum_column_ranges 4x6", md, 1e-6, rows * cols);
  }

  // 11. apply_mask: mat zeroed where int8 mask == 0
  {
    int rows = 5, cols = 6;
    std::vector<float> m(rows * cols), out(rows * cols, -1e30f);
    std::vector<int8_t> mask(rows * cols);
    for (auto& v : m) v = frand(seed);
    for (auto& v : mask) v = (frand(seed) > 0.5f) ? (int8_t)1 : (int8_t)0;
    DevBuf bm, bmk;
    bm.alloc(m.size() * 4); bmk.alloc(mask.size());
    bm.to_device(m.data(), m.size() * 4); bmk.to_device(mask.data(), mask.size());
    apply_mask((float*)bm.ptr, (const int8_t*)bmk.ptr, rows, cols, cols, cols, STREAM0);
    bm.to_host(out.data(), m.size() * 4);
    double md = 0;
    for (int k = 0; k < rows * cols; ++k)
      md = std::max(md, std::fabs((double)out[k] - (mask[k] ? m[k] : 0.0f)));
    report("apply_mask 5x6", md, 0, rows * cols);
  }

  // 12. equal_element_mask
  {
    int rows = 5, cols = 6;
    std::vector<float> m1(rows * cols), m2, out(rows * cols, -1e30f);
    for (auto& v : m1) v = frand(seed);
    m2 = m1;
    m2[0] += 3.0f; m2[7] += 1.0f; m2[29] += 0.5f;
    DevBuf b1, b2, bmk;
    b1.alloc(m1.size() * 4); b2.alloc(m2.size() * 4); bmk.alloc(out.size() * 4);
    b1.to_device(m1.data(), m1.size() * 4); b2.to_device(m2.data(), m2.size() * 4);
    equal_element_mask((const float*)b1.ptr, (const float*)b2.ptr, (float*)bmk.ptr,
                       rows, cols, cols, cols, cols, STREAM0);
    bmk.to_host(out.data(), out.size() * 4);
    double md = 0;
    for (int k = 0; k < rows * cols; ++k)
      md = std::max(md, std::fabs((double)out[k] - (m1[k] == m2[k] ? 1.0 : 0.0)));
    report("equal_element_mask 5x6", md, 0, rows * cols);
  }

  // 13. mul_rows: dst[j,i] *= src[reorder[j],i] if reorder[j] >= 0
  {
    int drows = 5, dcols = 6, srows = 6;
    std::vector<int> reorder = {2, -1, 4, 0, 3};  // includes the -1 skip sentinel
    std::vector<float> d(drows * dcols), src(srows * dcols), out(drows * dcols, -1e30f);
    for (auto& v : d) v = frand(seed); for (auto& v : src) v = frand(seed) * 2.0f;
    DevBuf bdst, bsrc, brd;
    bdst.alloc(d.size() * 4); bsrc.alloc(src.size() * 4); brd.alloc(reorder.size() * 4);
    bdst.to_device(d.data(), d.size() * 4); bsrc.to_device(src.data(), src.size() * 4);
    brd.to_device(reorder.data(), reorder.size() * 4);
    mul_rows((float*)bdst.ptr, (const float*)bsrc.ptr, (const int*)brd.ptr,
             drows, dcols, dcols, dcols, STREAM0);
    bdst.to_host(out.data(), d.size() * 4);
    double md = 0;
    for (int j = 0; j < drows; ++j)
      for (int i = 0; i < dcols; ++i) {
        float ref = (reorder[j] >= 0) ? d[j * dcols + i] * src[reorder[j] * dcols + i]
                                      : d[j * dcols + i];
        md = std::max(md, std::fabs((double)out[j * dcols + i] - ref));
      }
    report("mul_rows 5x6 (with -1)", md, 1e-6, drows * dcols);
  }

  // 14. set_mat_mat_div_mat: dst = C==0 ? A : A*B/C
  {
    int rows = 5, cols = 6;
    std::vector<float> a(rows * cols), b(rows * cols), c(rows * cols),
        out(rows * cols, -1e30f);
    for (auto& v : a) v = frand(seed) * 4.0f - 2.0f;
    for (auto& v : b) v = frand(seed);
    for (auto& v : c) v = frand(seed) * 3.0f - 1.5f;
    c[1 * cols + 2] = 0.0f; c[3 * cols + 5] = 0.0f;
    DevBuf ba, bb, bc, bdst;
    ba.alloc(a.size() * 4); bb.alloc(b.size() * 4); bc.alloc(c.size() * 4);
    bdst.alloc(out.size() * 4);
    ba.to_device(a.data(), a.size() * 4); bb.to_device(b.data(), b.size() * 4);
    bc.to_device(c.data(), c.size() * 4);
    set_mat_mat_div((const float*)ba.ptr, (const float*)bb.ptr, (const float*)bc.ptr,
                    (float*)bdst.ptr, rows, cols, cols, cols, cols, cols, STREAM0);
    bdst.to_host(out.data(), out.size() * 4);
    double md = 0, rm = 1e-30;
    for (int k = 0; k < rows * cols; ++k) {
      double ref = (c[k] == 0.0f) ? (double)a[k]
                                  : (double)a[k] * b[k] / c[k];
      md = std::max(md, std::fabs((double)out[k] - ref));
      rm = std::max(rm, std::fabs(ref));
    }
    report("set_mat_mat_div_mat 5x6", md / rm, 1e-6, rows * cols);
  }
}

// ---------------------------------------------------------------------------
// spectral (6 ABI functions: 3 kernels + 3 host impls)
// ---------------------------------------------------------------------------

typedef void (*Fn_sp_lifter)(float*, const float*, const float*, int, int,
                             float, float, int, void*);
typedef void (*Fn_sp_power)(float*, float*, int, int, int, int, void*);
typedef void (*Fn_sp_mel)(const float*, float*, const int*, const int*,
                          const float*, const int*, int, int, float, int, int,
                          void*);
typedef void (*Fn_sp_process)(float*, float*, const float*, float*, int, int,
                              float, float, float, int, int, void*);
typedef void (*Fn_sp_extract)(const float*, float*, int, int, int, int, int,
                              int, int, int, void*);
typedef void (*Fn_sp_dotlog)(float*, float*, int, int, int, void*);

static void test_spectral(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  auto lifter = (Fn_sp_lifter)sym<void*>(h, "triton_apply_lifter_and_floor_energy_f32");
  auto power = (Fn_sp_power)sym<void*>(h, "triton_power_spectrum_f32");
  auto mel = (Fn_sp_mel)sym<void*>(h, "triton_mel_banks_compute_f32");
  auto process = (Fn_sp_process)sym<void*>(h, "triton_process_window_f32");
  auto extract = (Fn_sp_extract)sym<void*>(h, "triton_extract_window_f32");
  auto dotlog = (Fn_sp_dotlog)sym<void*>(h, "triton_dot_log_f32");

  unsigned seed = 103;

  // 1. apply_lifter_and_floor_energy (use_energy=true baked in)
  {
    int frames = 7, cols = 6, ldf = 8;
    float cepstral_lifter = 0.0f, energy_floor = 0.001f;
    std::vector<float> feats(frames * ldf), liftv(cols), logev(frames),
        out(frames * ldf, -1e30f);
    for (auto& v : feats) v = frand(seed) * 2.0f - 1.0f;
    for (auto& v : liftv) v = frand(seed) * 2.0f;
    for (auto& v : logev) v = frand(seed) * 10.0f - 10.0f;  // some below log floor
    DevBuf bf, bl, ble;
    bf.alloc(feats.size() * 4); bl.alloc(liftv.size() * 4);
    ble.alloc(logev.size() * 4);
    bf.to_device(feats.data(), feats.size() * 4);
    bl.to_device(liftv.data(), liftv.size() * 4);
    ble.to_device(logev.data(), logev.size() * 4);
    lifter((float*)bf.ptr, (const float*)bl.ptr, (const float*)ble.ptr,
           frames, cols, cepstral_lifter, energy_floor, ldf, STREAM0);
    bf.to_host(out.data(), feats.size() * 4);
    const double log_floor = std::log((double)energy_floor);
    double md = 0;
    for (int r = 0; r < frames; ++r) {
      for (int c = 0; c < cols; ++c) {
        double ref = (c == 0) ? std::max((double)logev[r], log_floor)
                              : (double)feats[r * ldf + c];
        md = std::max(md, std::fabs((double)out[r * ldf + c] - ref));
      }
    }
    report("apply_lifter_and_floor", md, 1e-6, frames * cols);
  }

  // 2. power_spectrum — interleaved (ldi >= fft_size+1) and split layouts
  for (int layout = 0; layout < 2; ++layout) {
    int rows = 4, fft_size = 8;
    int n_out = fft_size / 2 + 1;
    int ldi = layout ? fft_size : fft_size + 1;  // split=8, interleaved=9
    int ldo = n_out;
    std::vector<float> ain(rows * ldi), out(rows * ldo, -1e30f);
    for (auto& v : ain) v = frand(seed) * 2.0f - 1.0f;
    DevBuf bi, bo;
    bi.alloc(ain.size() * 4); bo.alloc(out.size() * 4);
    bi.to_device(ain.data(), ain.size() * 4);
    power((float*)bi.ptr, (float*)bo.ptr, rows, fft_size, ldi, ldo, STREAM0);
    bo.to_host(out.data(), out.size() * 4);
    double md = 0;
    for (int r = 0; r < rows; ++r) {
      const float* base = ain.data() + r * ldi;
      for (int k = 0; k < n_out; ++k) {
        double re, im = 0.0;
        if (k == 0) { re = base[0]; }
        else if (k == n_out - 1) {
          re = layout ? base[n_out - 1] : base[fft_size];
        } else if (layout) {
          re = base[k]; im = base[n_out + k - 1];
        } else {
          re = base[2 * k]; im = base[2 * k + 1];
        }
        double ref = re * re + im * im;
        md = std::max(md, std::fabs((double)out[r * ldo + k] - ref));
      }
    }
    char nm[64];
    std::snprintf(nm, 64, "power_spectrum %s", layout ? "split" : "interleaved");
    report(nm, md, 1e-6, rows * n_out);
  }

  // 3. mel_banks_compute (use_log=true baked in)
  {
    int frames = 5, bins = 6, ldf = 9, ldm = 7;
    float energy_floor = 1e-10f;
    std::vector<int> offsets(bins, 0), sizes(bins, 3), vec_offsets;
    for (int b = 0; b < bins; ++b) vec_offsets.push_back(b * 3);
    std::vector<float> feats(frames * ldf), vecs(bins * 3),
        out(frames * ldm, -1e30f);
    for (auto& v : feats) v = frand(seed);
    for (auto& v : vecs) v = frand(seed);
    DevBuf bfe, bme, bof, bsi, bve, bvo;
    bfe.alloc(feats.size() * 4); bme.alloc(out.size() * 4);
    bof.alloc(bins * 4); bsi.alloc(bins * 4); bve.alloc(vecs.size() * 4);
    bvo.alloc(bins * 4);
    bfe.to_device(feats.data(), feats.size() * 4);
    bof.to_device(offsets.data(), bins * 4); bsi.to_device(sizes.data(), bins * 4);
    bve.to_device(vecs.data(), vecs.size() * 4);
    bvo.to_device(vec_offsets.data(), bins * 4);
    mel((const float*)bfe.ptr, (float*)bme.ptr, (const int*)bof.ptr,
        (const int*)bsi.ptr, (const float*)bve.ptr, (const int*)bvo.ptr,
        frames, bins, energy_floor, ldf, ldm, STREAM0);
    bme.to_host(out.data(), out.size() * 4);
    double md = 0;
    for (int r = 0; r < frames; ++r)
      for (int b = 0; b < bins; ++b) {
        double acc = 0;
        for (int k = 0; k < sizes[b]; ++k)
          acc += (double)vecs[vec_offsets[b] + k] *
                 feats[r * ldf + offsets[b] + k];
        double ref = std::log(std::max(acc, (double)energy_floor));
        md = std::max(md, std::fabs((double)out[r * ldm + b] - ref));
      }
    report("mel_banks_compute 5x6", md, 1e-6, frames * bins);
  }

  // 4. process_window (bridge host path: preemph + window product)
  {
    int frames = 7, fl = 10, ldw = 12;
    float preemph = 0.97f;
    std::vector<float> wins(frames * ldw), winf(fl), out(frames * ldw, -1e30f);
    for (int r = 0; r < frames; ++r)
      for (int i = 0; i < fl; ++i) wins[r * ldw + i] = frand(seed);
    for (auto& v : winf) v = frand(seed) * 2.0f;
    DevBuf bw, btmp, bwin, ble;
    bw.alloc(wins.size() * 4); btmp.alloc(frames * fl * 4);
    bwin.alloc(winf.size() * 4); ble.alloc(frames * 4);
    bw.to_device(wins.data(), wins.size() * 4);
    bwin.to_device(winf.data(), winf.size() * 4);
    process((float*)bw.ptr, (float*)btmp.ptr, (const float*)bwin.ptr,
            (float*)ble.ptr, frames, fl, 0.0f, 1e-10f, preemph, fl, ldw,
            STREAM0);
    bw.to_host(out.data(), wins.size() * 4);
    double md = 0;
    for (int r = 0; r < frames; ++r) {
      std::vector<float> orig(wins.begin() + r * ldw,
                              wins.begin() + r * ldw + fl);
      for (int i = 0; i < fl; ++i) {
        float v = (i == 0) ? orig[0] : orig[i] - preemph * orig[i - 1];
        md = std::max(md, std::fabs((double)out[r * ldw + i] -
                                    (double)(v * winf[i])));
      }
    }
    report("process_window 7x10", md, 1e-5, frames * fl);
  }

  // 5. extract_window (bridge host path; wlda ignored, stride=frame_length)
  {
    int wave_dim = 50, frames = 13, shift = 4, fl = 10;
    std::vector<float> wave(wave_dim), out(frames * fl, -1e30f);
    for (auto& v : wave) v = frand(seed) * 2.0f - 1.0f;
    DevBuf bw, bo;
    bw.alloc(wave.size() * 4); bo.alloc(out.size() * 4);
    bw.to_device(wave.data(), wave.size() * 4);
    extract((const float*)bw.ptr, (float*)bo.ptr, frames, shift, fl,
            fl, fl, 0, wave_dim, fl, STREAM0);
    bo.to_host(out.data(), out.size() * 4);
    double md = 0;
    for (int i = 0; i < frames; ++i) {
      int start = i * shift, end = std::min(start + fl, wave_dim);
      for (int k = 0; k < fl; ++k) {
        float ref = (start + k < end) ? wave[start + k] : 0.0f;
        md = std::max(md, std::fabs((double)out[i * fl + k] - ref));
      }
    }
    report("extract_window 13x10", md, 0, frames * fl);
  }

  // 6. dot_log
  {
    int frames = 7, fl = 300, lds = 300;
    std::vector<float> sig(frames * fl), out(frames, -1e30f);
    for (auto& v : sig) v = frand(seed) * 2.0f - 1.0f;
    DevBuf bs, ble;
    bs.alloc(sig.size() * 4); ble.alloc(frames * 4);
    bs.to_device(sig.data(), sig.size() * 4);
    dotlog((float*)bs.ptr, (float*)ble.ptr, frames, fl, lds, STREAM0);
    ble.to_host(out.data(), frames * 4);
    double md = 0;
    for (int r = 0; r < frames; ++r) {
      double acc = 0;
      for (int i = 0; i < fl; ++i) acc += (double)sig[r * lds + i] * sig[r * lds + i];
      md = std::max(md, std::fabs((double)out[r] - std::log(acc)));
    }
    report("dot_log 7x300", md, 1e-5, frames);
  }
}

// ---------------------------------------------------------------------------
// lstm (4 ABI functions: f32 kernel fwd, hybrid f32 bwd, f64 host fwd/bwd)
// ---------------------------------------------------------------------------

typedef void (*Fn_lstm_fwd32)(const float*, int, const float*, int, int, int,
                              int, int, float*, void*);
typedef void (*Fn_lstm_fwd64)(const double*, int, const double*, int, int, int,
                              int, int, double*, void*);
typedef void (*Fn_lstm_bwd32)(int, int, int, const float*, int, const float*,
                              int, const float*, int, const double*, int,
                              const float*, double, float*, int, float*, int,
                              double*, int, double*, int, float*, int, void*);
typedef void (*Fn_lstm_bwd64)(int, int, int, const double*, int, const double*,
                              int, const double*, int, const double*, int,
                              const double*, double, double*, int, double*, int,
                              double*, int, double*, int, double*, int, void*);

// Reference backward math (double internally), mirroring the torch eager
// fallback / stats kernel semantics.
template <typename T>
static void lstm_bwd_ref(int cell_dim, int have_dropout, int num_rows,
                         const std::vector<T>& input, int input_stride,
                         const std::vector<T>& params, int params_stride,
                         const std::vector<T>& output_deriv, int od_stride,
                         const std::vector<double>& dsi, int dsi_stride,
                         const std::vector<T>& src, double count,
                         std::vector<T>& input_deriv, int id_stride,
                         std::vector<T>& params_deriv, int pd_stride,
                         std::vector<double>& vs_out, int vs_stride,
                         std::vector<double>& ds_out, int ds_stride,
                         std::vector<T>& srs_out, int srs_stride) {
  const int in_cols = 5 * cell_dim + (have_dropout ? 3 : 0);
  for (int r = 0; r < num_rows; ++r)
    for (int c = 0; c < cell_dim; ++c) {
      const double ip = input[r * input_stride + c];
      const double fp = input[r * input_stride + cell_dim + c];
      const double cp = input[r * input_stride + 2 * cell_dim + c];
      const double op = input[r * input_stride + 3 * cell_dim + c];
      const double cprev = input[r * input_stride + 4 * cell_dim + c];
      double isc = 1, fsc = 1, osc = 1;
      if (have_dropout) {
        isc = input[r * input_stride + 5 * cell_dim + 0];
        fsc = input[r * input_stride + 5 * cell_dim + 1];
        osc = input[r * input_stride + 5 * cell_dim + 2];
      }
      const double w_ic = params[c];
      const double w_fc = params[params_stride + c];
      const double w_oc = params[2 * params_stride + c];
      const double i_t = 1.0 / (1.0 + std::exp(-(ip + w_ic * cprev)));
      const double f_t = 1.0 / (1.0 + std::exp(-(fp + w_fc * cprev)));
      const double tanh_cp = std::tanh(cp);
      const double c_t = f_t * fsc * cprev + i_t * isc * tanh_cp;
      const double o_t = 1.0 / (1.0 + std::exp(-(op + w_oc * c_t)));
      const double tanh_c_t = std::tanh(c_t);
      const double i_d = i_t * (1.0 - i_t), f_d = f_t * (1.0 - f_t);
      const double cp_d = 1.0 - tanh_cp * tanh_cp;
      const double o_d = o_t * (1.0 - o_t);
      const double ct_d = 1.0 - tanh_c_t * tanh_c_t;
      const bool i_act = dsi[dsi_stride * 0 + c] < (double)src[0] * count;
      const bool f_act = dsi[dsi_stride * 1 + c] < (double)src[1] * count;
      const bool cp_act = dsi[dsi_stride * 2 + c] < (double)src[2] * count;
      const bool o_act = dsi[dsi_stride * 3 + c] < (double)src[3] * count;
      const bool ct_act = dsi[dsi_stride * 4 + c] < (double)src[4] * count;
      const double i_sr = i_act ? src[5] : 0, f_sr = f_act ? src[6] : 0;
      const double cp_sr = cp_act ? src[7] : 0, o_sr = o_act ? src[8] : 0;
      const double ct_sr = ct_act ? src[9] : 0;
      const double dc_t_out = output_deriv[r * od_stride + c];
      const double dm_t = output_deriv[r * od_stride + cell_dim + c];
      const double dtanh_c_t = o_t * osc * dm_t;
      const double do_t = osc * tanh_c_t * dm_t;
      const double do_in = o_d * do_t - (2.0 * o_t - 1.0) * o_sr;
      const double dc_t = ct_d * dtanh_c_t + dc_t_out + do_in * w_oc -
                          tanh_c_t * ct_sr;
      const double dtanh_cp = i_t * isc * dc_t;
      const double df_t = dc_t * fsc * cprev;
      const double df_in = df_t * f_d - (2.0 * f_t - 1.0) * f_sr;
      const double di_t = dc_t * isc * tanh_cp;
      const double di_in = di_t * i_d - (2.0 * i_t - 1.0) * i_sr;
      const double dc_prev = w_ic * di_in + w_fc * df_in + f_t * fsc * dc_t;
      input_deriv[r * id_stride + c] = (T)di_in;
      input_deriv[r * id_stride + cell_dim + c] = (T)df_in;
      input_deriv[r * id_stride + 2 * cell_dim + c] =
          (T)(cp_d * dtanh_cp - tanh_cp * cp_sr);
      input_deriv[r * id_stride + 3 * cell_dim + c] = (T)do_in;
      input_deriv[r * id_stride + 4 * cell_dim + c] = (T)dc_prev;
      params_deriv[0 * pd_stride + c] += (T)(cprev * di_in);
      params_deriv[1 * pd_stride + c] += (T)(cprev * df_in);
      params_deriv[2 * pd_stride + c] += (T)(c_t * do_in);
      vs_out[0 * vs_stride + c] += i_t;
      vs_out[1 * vs_stride + c] += f_t;
      vs_out[2 * vs_stride + c] += tanh_cp;
      vs_out[3 * vs_stride + c] += o_t;
      vs_out[4 * vs_stride + c] += tanh_c_t;
      ds_out[0 * ds_stride + c] += i_d;
      ds_out[1 * ds_stride + c] += f_d;
      ds_out[2 * ds_stride + c] += cp_d;
      ds_out[3 * ds_stride + c] += o_d;
      ds_out[4 * ds_stride + c] += ct_d;
    }
  for (int c = 0; c < cell_dim; ++c) {
    srs_out[0 * srs_stride + c] =
        (T)(dsi[dsi_stride * 0 + c] < (double)src[0] * count ? num_rows : 0);
    srs_out[1 * srs_stride + c] =
        (T)(dsi[dsi_stride * 1 + c] < (double)src[1] * count ? num_rows : 0);
    srs_out[2 * srs_stride + c] =
        (T)(dsi[dsi_stride * 2 + c] < (double)src[2] * count ? num_rows : 0);
    srs_out[3 * srs_stride + c] =
        (T)(dsi[dsi_stride * 3 + c] < (double)src[3] * count ? num_rows : 0);
    srs_out[4 * srs_stride + c] =
        (T)(dsi[dsi_stride * 4 + c] < (double)src[4] * count ? num_rows : 0);
  }
  (void)in_cols;
}

static void test_lstm(const char* so_path) {
  void* h = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); std::exit(2); }
  auto fwd32 = (Fn_lstm_fwd32)sym<void*>(h, "triton_lstm_nonlinearity_f32");
  auto fwd64 = (Fn_lstm_fwd64)sym<void*>(h, "triton_lstm_nonlinearity_f64");
  auto bwd32 = (Fn_lstm_bwd32)sym<void*>(h, "triton_diff_lstm_nonlinearity_f32");
  auto bwd64 = (Fn_lstm_bwd64)sym<void*>(h, "triton_diff_lstm_nonlinearity_f64");

  unsigned seed = 211;

  // 1. f32 forward (kernel), with and without dropout mask
  for (int dropout = 0; dropout < 2; ++dropout) {
    int rows = 8, cd = 32;
    int in_cols = 5 * cd + (dropout ? 3 : 0);
    int in_stride = in_cols + 2, params_stride = cd + 1, out_stride = 2 * cd + 3;
    std::vector<float> in(rows * in_stride), prm(3 * params_stride),
        out(rows * out_stride, -1e30f);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < in_cols; ++c) in[r * in_stride + c] = frand(seed) * 2.0f - 1.0f;
    for (auto& v : prm) v = frand(seed) * 0.4f - 0.2f;
    DevBuf bi, bp, bo;
    bi.alloc(in.size() * 4); bp.alloc(prm.size() * 4); bo.alloc(out.size() * 4);
    bi.to_device(in.data(), in.size() * 4); bp.to_device(prm.data(), prm.size() * 4);
    fwd32((const float*)bi.ptr, in_stride, (const float*)bp.ptr, params_stride,
          out_stride, cd, dropout, rows, (float*)bo.ptr, STREAM0);
    bo.to_host(out.data(), out.size() * 4);
    double md = 0, rm = 1e-30;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cd; ++c) {
        const double ip = in[r * in_stride + c],
                     fp = in[r * in_stride + cd + c],
                     cp = in[r * in_stride + 2 * cd + c],
                     op = in[r * in_stride + 3 * cd + c],
                     cprev = in[r * in_stride + 4 * cd + c];
        double isc = 1, fsc = 1, osc = 1;
        if (dropout) {
          isc = in[r * in_stride + 5 * cd + 0];
          fsc = in[r * in_stride + 5 * cd + 1];
          osc = in[r * in_stride + 5 * cd + 2];
        }
        const double w_ic = prm[c], w_fc = prm[params_stride + c],
                      w_oc = prm[2 * params_stride + c];
        const double i_t = 1.0 / (1.0 + std::exp(-(ip + w_ic * cprev)));
        const double f_t = 1.0 / (1.0 + std::exp(-(fp + w_fc * cprev)));
        const double tanh_cp = std::tanh(cp);
        const double c_t = f_t * fsc * cprev + i_t * isc * tanh_cp;
        const double o_t = 1.0 / (1.0 + std::exp(-(op + w_oc * c_t)));
        const double m_t = o_t * osc * std::tanh(c_t);
        const double ref[2] = {c_t, m_t};
        for (int k = 0; k < 2; ++k) {
          double d = std::fabs((double)out[r * out_stride + k * cd + c] - ref[k]);
          md = std::max(md, d);
          rm = std::max(rm, std::fabs(ref[k]));
        }
      }
    char nm[64];
    std::snprintf(nm, 64, "lstm_fwd32 dropout=%d", dropout);
    report(nm, md / rm, 1e-5, rows * 2 * cd);
  }

  // 2. f32 backward (hybrid): rows=12 > BLOCK_M=8, cd=100 > BLOCK_N=64
  {
    int rows = 12, cd = 100;
    int in_cols = 5 * cd + 3;
    int in_stride = in_cols + 1, params_stride = cd + 2, od_stride = 2 * cd + 1;
    int dsi_stride = cd + 1, id_stride = in_stride, pd_stride = params_stride;
    int vs_stride = cd, ds_stride = cd, srs_stride = cd;
    std::vector<float> in(rows * in_stride), prm(3 * params_stride),
        od(rows * od_stride), src(10);
    std::vector<double> dsi(5 * dsi_stride), vs(5 * vs_stride), ds(5 * ds_stride);
    std::vector<float> idv(rows * id_stride, 7.7f), pdv(3 * pd_stride, 7.7f),
        srs(5 * srs_stride, 7.7f);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < in_cols; ++c) in[r * in_stride + c] = frand(seed) * 2.0f - 1.0f;
      for (int c = 0; c < 2 * cd; ++c) od[r * od_stride + c] = frand(seed) * 2.0f - 1.0f;
    }
    for (auto& v : prm) v = frand(seed) * 0.4f - 0.2f;
    for (int r = 0; r < 5; ++r)
      for (int c = 0; c < cd; ++c) dsi[r * dsi_stride + c] = frand(seed) * 4.0 - 2.0;
    for (int k = 0; k < 5; ++k) src[k] = 0.5f;   // threshold
    for (int k = 5; k < 10; ++k) src[k] = 0.1f;  // repair scale
    for (int r = 0; r < 5; ++r)
      for (int c = 0; c < cd; ++c) {
        vs[r * vs_stride + c] = frand(seed) * 10.0 - 5.0;
        ds[r * ds_stride + c] = frand(seed) * 10.0 - 5.0;
      }
    DevBuf bi, bp, bod, bdsi, bsrc, bid, bpd, bvs, bds, bsrs;
    bi.alloc(in.size() * 4); bp.alloc(prm.size() * 4);
    bod.alloc(od.size() * 4); bdsi.alloc(dsi.size() * 8);
    bsrc.alloc(src.size() * 4); bid.alloc(idv.size() * 4);
    bpd.alloc(pdv.size() * 4); bvs.alloc(vs.size() * 8);
    bds.alloc(ds.size() * 8); bsrs.alloc(srs.size() * 4);
    bi.to_device(in.data(), in.size() * 4); bp.to_device(prm.data(), prm.size() * 4);
    bod.to_device(od.data(), od.size() * 4); bdsi.to_device(dsi.data(), dsi.size() * 8);
    bsrc.to_device(src.data(), src.size() * 4); bid.to_device(idv.data(), idv.size() * 4);
    bpd.to_device(pdv.data(), pdv.size() * 4); bvs.to_device(vs.data(), vs.size() * 8);
    bds.to_device(ds.data(), ds.size() * 8); bsrs.to_device(srs.data(), srs.size() * 4);
    bwd32(cd, 1, rows, (const float*)bi.ptr, in_stride, (const float*)bp.ptr,
          params_stride, (const float*)bod.ptr, od_stride,
          (const double*)bdsi.ptr, dsi_stride, (const float*)bsrc.ptr, 2.0,
          (float*)bid.ptr, id_stride, (float*)bpd.ptr, pd_stride,
          (double*)bvs.ptr, vs_stride, (double*)bds.ptr, ds_stride,
          (float*)bsrs.ptr, srs_stride, STREAM0);
    // pre-call copies of the accumulators (to_host below overwrites vs/ds)
    std::vector<double> vs0 = vs, ds0 = ds;
    bid.to_host(idv.data(), idv.size() * 4);
    bpd.to_host(pdv.data(), pdv.size() * 4);
    bvs.to_host(vs.data(), vs.size() * 8);
    bds.to_host(ds.data(), ds.size() * 8);
    bsrs.to_host(srs.data(), srs.size() * 4);
    // reference: double math on the same inputs; stats accumulate into the
    // ORIGINAL vs/ds (impl adds f32-rounded kernel sums on top of them)
    std::vector<float> idv_r(rows * id_stride), pdv_r(3 * pd_stride, 0.0f),
        srs_r(5 * srs_stride, -1e30f);
    std::vector<double> vs_r(5 * vs_stride, 0.0), ds_r(5 * ds_stride, 0.0);
    std::fill(idv_r.begin(), idv_r.end(), -1e30f);
    lstm_bwd_ref<float>(cd, 1, rows, in, in_stride, prm, params_stride, od,
                       od_stride, dsi, dsi_stride, src, 2.0, idv_r, id_stride,
                       pdv_r, pd_stride, vs_r, vs_stride, ds_r, ds_stride,
                       srs_r, srs_stride);
    // impl added kernel f32 sums to the ORIGINAL (pre-call) vs/ds values
    for (size_t k = 0; k < vs_r.size(); ++k) {
      vs_r[k] = vs0[k] + vs_r[k];
      ds_r[k] = ds0[k] + ds_r[k];
    }
    double md = 0, rm = 1e-30;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < 5 * cd; ++c) {
        md = std::max(md, std::fabs((double)idv[r * id_stride + c] -
                                    idv_r[r * id_stride + c]));
        rm = std::max(rm, std::fabs((double)idv_r[r * id_stride + c]));
      }
    report("lstm_bwd32 input_deriv", md / rm, 1e-4, rows * 5 * cd);
    md = 0; rm = 1e-30;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < cd; ++c) {
        md = std::max(md, std::fabs((double)pdv[r * pd_stride + c] -
                                    pdv_r[r * pd_stride + c]));
        rm = std::max(rm, std::fabs((double)pdv_r[r * pd_stride + c]) + 1e-30);
      }
    report("lstm_bwd32 params_deriv", md, 1e-3, 3 * cd);
    md = 0; rm = 1e-30;
    for (int r = 0; r < 5; ++r)
      for (int c = 0; c < cd; ++c) {
        md = std::max(md, std::fabs(vs[r * vs_stride + c] - vs_r[r * vs_stride + c])
                          + std::fabs(ds[r * ds_stride + c] - ds_r[r * ds_stride + c]));
        rm = std::max(rm, std::fabs(vs_r[r * vs_stride + c]) +
                             std::fabs(ds_r[r * ds_stride + c]));
      }
    report("lstm_bwd32 value/deriv sums", md / rm, 1e-3, 10 * cd);
    md = 0;
    for (int r = 0; r < 5; ++r)
      for (int c = 0; c < cd; ++c)
        md = std::max(md, std::fabs((double)srs[r * srs_stride + c] -
                                    srs_r[r * srs_stride + c]));
    report("lstm_bwd32 self_repair sums", md, 1e-6, 5 * cd);
  }

  // 3. f64 forward (host)
  {
    int rows = 6, cd = 20;
    int in_cols = 5 * cd + 3;
    int in_stride = in_cols + 1, params_stride = cd + 1, out_stride = 2 * cd + 1;
    std::vector<double> in(rows * in_stride), prm(3 * params_stride),
        out(rows * out_stride, -1e30);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < in_cols; ++c) in[r * in_stride + c] = frand(seed) * 2.0 - 1.0;
    for (auto& v : prm) v = frand(seed) * 0.4 - 0.2;
    DevBuf bi, bp, bo;
    bi.alloc(in.size() * 8); bp.alloc(prm.size() * 8); bo.alloc(out.size() * 8);
    bi.to_device(in.data(), in.size() * 8); bp.to_device(prm.data(), prm.size() * 8);
    fwd64((const double*)bi.ptr, in_stride, (const double*)bp.ptr, params_stride,
          out_stride, cd, 1, rows, (double*)bo.ptr, STREAM0);
    bo.to_host(out.data(), out.size() * 8);
    double md = 0;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cd; ++c) {
        const double ip = in[r * in_stride + c], fp = in[r * in_stride + cd + c],
                     cp = in[r * in_stride + 2 * cd + c],
                     op = in[r * in_stride + 3 * cd + c],
                     cprev = in[r * in_stride + 4 * cd + c];
        const double isc = in[r * in_stride + 5 * cd + 0],
                     fsc = in[r * in_stride + 5 * cd + 1],
                     osc = in[r * in_stride + 5 * cd + 2];
        const double w_ic = prm[c], w_fc = prm[params_stride + c],
                      w_oc = prm[2 * params_stride + c];
        const double i_t = 1.0 / (1.0 + std::exp(-(ip + w_ic * cprev)));
        const double f_t = 1.0 / (1.0 + std::exp(-(fp + w_fc * cprev)));
        const double c_t = f_t * fsc * cprev + i_t * isc * std::tanh(cp);
        const double o_t = 1.0 / (1.0 + std::exp(-(op + w_oc * c_t)));
        const double m_t = o_t * osc * std::tanh(c_t);
        md = std::max(md, std::fabs(out[r * out_stride + c] - c_t));
        md = std::max(md, std::fabs(out[r * out_stride + cd + c] - m_t));
      }
    report("lstm_fwd64", md, 1e-12, rows * 2 * cd);
  }

  // 4. f64 backward (host)
  {
    int rows = 6, cd = 20;
    int in_cols = 5 * cd;
    int in_stride = in_cols + 3, params_stride = cd + 1, od_stride = 2 * cd + 2;
    int dsi_stride = cd + 4, id_stride = in_stride, pd_stride = params_stride;
    int vs_stride = cd + 1, ds_stride = cd + 1, srs_stride = cd + 2;
    std::vector<double> in(rows * in_stride), prm(3 * params_stride),
        od(rows * od_stride), src(10);
    std::vector<double> dsi(5 * dsi_stride), vs(5 * vs_stride), ds(5 * ds_stride);
    std::vector<double> idv(rows * id_stride, 7.7), pdv(3 * pd_stride, 7.7),
        srs(5 * srs_stride, 7.7);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < in_cols; ++c) in[r * in_stride + c] = frand(seed) * 2.0 - 1.0;
      for (int c = 0; c < 2 * cd; ++c) od[r * od_stride + c] = frand(seed) * 2.0 - 1.0;
    }
    for (auto& v : prm) v = frand(seed) * 0.4 - 0.2;
    for (int r = 0; r < 5; ++r)
      for (int c = 0; c < cd; ++c) dsi[r * dsi_stride + c] = frand(seed) * 4.0 - 2.0;
    for (int k = 0; k < 5; ++k) src[k] = 0.5;
    for (int k = 5; k < 10; ++k) src[k] = 0.1;
    for (int r = 0; r < 5; ++r)
      for (int c = 0; c < cd; ++c) {
        vs[r * vs_stride + c] = frand(seed) * 10.0 - 5.0;
        ds[r * ds_stride + c] = frand(seed) * 10.0 - 5.0;
      }
    DevBuf bi, bp, bod, bdsi, bsrc, bid, bpd, bvs, bds, bsrs;
    bi.alloc(in.size() * 8); bp.alloc(prm.size() * 8);
    bod.alloc(od.size() * 8); bdsi.alloc(dsi.size() * 8);
    bsrc.alloc(src.size() * 8); bid.alloc(idv.size() * 8);
    bpd.alloc(pdv.size() * 8); bvs.alloc(vs.size() * 8);
    bds.alloc(ds.size() * 8); bsrs.alloc(srs.size() * 8);
    bi.to_device(in.data(), in.size() * 8); bp.to_device(prm.data(), prm.size() * 8);
    bod.to_device(od.data(), od.size() * 8); bdsi.to_device(dsi.data(), dsi.size() * 8);
    bsrc.to_device(src.data(), src.size() * 8); bid.to_device(idv.data(), idv.size() * 8);
    bpd.to_device(pdv.data(), pdv.size() * 8); bvs.to_device(vs.data(), vs.size() * 8);
    bds.to_device(ds.data(), ds.size() * 8); bsrs.to_device(srs.data(), srs.size() * 8);
    bwd64(cd, 0, rows, (const double*)bi.ptr, in_stride, (const double*)bp.ptr,
          params_stride, (const double*)bod.ptr, od_stride,
          (const double*)bdsi.ptr, dsi_stride, (const double*)bsrc.ptr, 2.0,
          (double*)bid.ptr, id_stride, (double*)bpd.ptr, pd_stride,
          (double*)bvs.ptr, vs_stride, (double*)bds.ptr, ds_stride,
          (double*)bsrs.ptr, srs_stride, STREAM0);
    // pre-call copies of the accumulators (to_host below overwrites vs/ds)
    std::vector<double> vs0 = vs, ds0 = ds;
    bid.to_host(idv.data(), idv.size() * 8);
    bpd.to_host(pdv.data(), pdv.size() * 8);
    bvs.to_host(vs.data(), vs.size() * 8);
    bds.to_host(ds.data(), ds.size() * 8);
    bsrs.to_host(srs.data(), srs.size() * 8);
    std::vector<double> idv_r(rows * id_stride, -1e30),
        pdv_r(3 * pd_stride, 0.0), srs_r(5 * srs_stride, -1e30);
    std::vector<double> vs_r(5 * vs_stride, 0.0), ds_r(5 * ds_stride, 0.0);
    lstm_bwd_ref<double>(cd, 0, rows, in, in_stride, prm, params_stride, od,
                         od_stride, dsi, dsi_stride, src, 2.0, idv_r, id_stride,
                         pdv_r, pd_stride, vs_r, vs_stride, ds_r, ds_stride,
                         srs_r, srs_stride);
    // impl added the per-row sums to the ORIGINAL (pre-call) vs/ds values
    for (size_t k = 0; k < vs_r.size(); ++k) {
      vs_r[k] = vs0[k] + vs_r[k];
      ds_r[k] = ds0[k] + ds_r[k];
    }
    double md = 0, rm = 1e-30;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < 5 * cd; ++c) {
        md = std::max(md, std::fabs(idv[r * id_stride + c] - idv_r[r * id_stride + c]));
        rm = std::max(rm, std::fabs(idv_r[r * id_stride + c]));
      }
    report("lstm_bwd64 input_deriv", md / rm, 1e-9, rows * 5 * cd);
    md = 0; rm = 1e-30;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < cd; ++c) {
        md = std::max(md, std::fabs(pdv[r * pd_stride + c] - pdv_r[r * pd_stride + c]));
        rm = std::max(rm, std::fabs(pdv_r[r * pd_stride + c]));
      }
    report("lstm_bwd64 params_deriv", md / rm, 1e-9, 3 * cd);
    md = 0; rm = 1e-30;
    for (int r = 0; r < 5; ++r)
      for (int c = 0; c < cd; ++c) {
        md = std::max(md, std::fabs(vs[r * vs_stride + c] - vs_r[r * vs_stride + c]));
        rm = std::max(rm, std::fabs(vs_r[r * vs_stride + c]));
      }
    report("lstm_bwd64 value sums", md / rm, 1e-9, 5 * cd);
    md = 0; rm = 1e-30;
    for (int r = 0; r < 5; ++r)
      for (int c = 0; c < cd; ++c) {
        md = std::max(md, std::fabs(ds[r * ds_stride + c] - ds_r[r * ds_stride + c]));
        rm = std::max(rm, std::fabs(ds_r[r * ds_stride + c]));
      }
    report("lstm_bwd64 deriv sums", md / rm, 1e-9, 5 * cd);
    md = 0;
    for (int r = 0; r < 5; ++r)
      for (int c = 0; c < cd; ++c)
        md = std::max(md, std::fabs(srs[r * srs_stride + c] - srs_r[r * srs_stride + c]));
    report("lstm_bwd64 self_repair sums", md, 1e-12, 5 * cd);
  }
}

int main(int argc, char** argv) {
  if (argc < 3 || (argc - 1) % 2 != 0) {
    std::fprintf(stderr,
                 "usage: %s <module> <so> [<module> <so> ...]\n"
                 "  module := softmax | reduction | compress | copy_ops |\n"
                 "            mat_copy_ext | vec_rowcol | ivector | chain_hmm |\n"
                 "            sparse_ops | cmvn | vec_seq_ops | spectral | lstm\n",
                 argv[0]);
    return 2;
  }
  RT_CHECK(rtSetDevice(0));
  int rc = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string module = argv[i];
    std::printf("=== npu_rt operator test: %s (%s) ===\n", module.c_str(), argv[i + 1]);
    int before_fail = g_fail;
    if (module == "softmax") test_softmax(argv[i + 1]);
    else if (module == "reduction") test_reduction(argv[i + 1]);
    else if (module == "compress") test_compress(argv[i + 1]);
    else if (module == "copy_ops") test_copy_ops(argv[i + 1]);
    else if (module == "mat_copy_ext") test_mat_copy_ext(argv[i + 1]);
    else if (module == "vec_rowcol") test_vec_rowcol(argv[i + 1]);
    else if (module == "ivector") test_ivector(argv[i + 1]);
    else if (module == "chain_hmm") test_chain_hmm(argv[i + 1]);
    else if (module == "sparse_ops") test_sparse_ops(argv[i + 1]);
    else if (module == "cmvn") test_cmvn(argv[i + 1]);
    else if (module == "vec_seq_ops") test_vec_seq_ops(argv[i + 1]);
    else if (module == "spectral") test_spectral(argv[i + 1]);
    else if (module == "lstm") test_lstm(argv[i + 1]);
    else { std::fprintf(stderr, "unknown module %s\n", module.c_str()); return 2; }
    std::printf("  [module %s] %d passed, %d failed\n\n",
                module.c_str(), g_pass, g_fail - before_fail);
    if (g_fail > before_fail) rc = 1;
  }
  std::printf("Total: %d passed, %d failed\n", g_pass, g_fail);
  return rc;
}
