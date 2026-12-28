/*
 * CapaSplat kernels on top of the 3DGS rasterizer forward.
 *
 * Every kernel reuses the preprocess and radix sort of the forward through its own buffers and marches each 16x16 tile
 * front to back with the same float32 alpha / skip / stop arithmetic as forward.cu.
 *
 *   removal_loss : exact change of the L1 mapping loss when Gaussian i is deleted, for every candidate i in one pass.
 *                  A coverage term cov_w / (H W) * (increase of the transmittance) goes to a separate output.
 *   value_error  : the same pass also returns the loss attributed to each Gaussian, E_j = sum_p w_jp L(p), and its total
 *                  blending weight W_j = sum_p w_jp.
 *   view_stats   : hit counts and second moments used by the LightGaussian and PUP 3D-GS baselines.
 *
 * Deleting splat k at a pixel changes the rendered value by dX_k = -w_k x_k + a_k / (1 - a_k) (X - P_k), with
 * w_k = T_k a_k, X the pixel total and P_k the inclusive prefix sum of w_j x_j.
 *
 * CAPASPLAT_RAY_TAIL (SplaTAM): the forward stops a ray at T (1 - a) < 1e-4. Deleting a splat raises every later
 * transmittance, so splats behind that stop can join the render. With this macro their contribution is included.
 */
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer_impl.h"

namespace cg = cooperative_groups;

#define BS (BLOCK_X * BLOCK_Y)
#define BATCH 128
#define TAIL_MAX 64

struct Bufs {
	const float2* xy;
	const float4* co;
	const float* depth;
	const float* rgb;
	const uint2* ranges;
	const uint32_t* plist;
};

static Bufs get_bufs(const torch::Tensor& geom, const torch::Tensor& binning, const torch::Tensor& img,
                     int P, int num_rendered, int W, int H)
{
	char* g = reinterpret_cast<char*>(geom.data_ptr());
	char* b = reinterpret_cast<char*>(binning.data_ptr());
	char* i = reinterpret_cast<char*>(img.data_ptr());
	CudaRasterizer::GeometryState gs = CudaRasterizer::GeometryState::fromChunk(g, P);
	CudaRasterizer::BinningState bs = CudaRasterizer::BinningState::fromChunk(b, num_rendered);
	CudaRasterizer::ImageState is = CudaRasterizer::ImageState::fromChunk(i, W * H);
	Bufs r;
	r.xy = gs.means2D; r.co = gs.conic_opacity; r.depth = gs.depths; r.rgb = gs.rgb;
	r.ranges = is.ranges; r.plist = bs.point_list;
	return r;
}

template <typename V>
__device__ __forceinline__ V warp_sum(V v)
{
	for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
	return v;
}

struct Shared {
	int id[BATCH];
	float2 xy[BATCH];
	float4 co[BATCH];
	float z[BATCH];
	float rgb[BATCH][3];
	unsigned char flag[BATCH];     // 1 = candidate for removal
};

__device__ __forceinline__ void load_batch(Shared& s, const Bufs& b, const unsigned char* flags, uint2 range, int start, int tr)
{
	if (tr < BATCH && (int)range.x + start + tr < (int)range.y) {
		int id = b.plist[range.x + start + tr];
		s.id[tr] = id;
		s.xy[tr] = b.xy[id];
		s.co[tr] = b.co[id];
		s.z[tr] = b.depth[id];
		s.rgb[tr][0] = b.rgb[3 * id]; s.rgb[tr][1] = b.rgb[3 * id + 1]; s.rgb[tr][2] = b.rgb[3 * id + 2];
		s.flag[tr] = flags ? flags[id] : 0;
	}
}

// alpha of the forward; false = the splat is skipped at this pixel
__device__ __forceinline__ bool alpha_of(const Shared& s, int j, float2 pixf, float& alpha)
{
	float2 xy = s.xy[j];
	float2 d = { xy.x - pixf.x, xy.y - pixf.y };
	float4 c = s.co[j];
	float power = -0.5f * (c.x * d.x * d.x + c.z * d.y * d.y) - c.y * d.x * d.y;
	if (power > 0.0f) return false;
	float G = c.w * exp(power);
	alpha = min(0.99f, G);
	return !(alpha < 1.0f / 255.0f);
}

// ------------------------------------------------------------------------------------------------ value and error
template <bool ERR>
__global__ void __launch_bounds__(BS) removal_k(
	Bufs b, int W, int H, const unsigned char* __restrict__ cand, const float* __restrict__ img,
	const float* __restrict__ res, const float* __restrict__ coef, float ea, float* __restrict__ out,
	const float* __restrict__ opa, float cw, float* __restrict__ out_cov,
	float* __restrict__ out_err, float* __restrict__ out_wt)
{
	__shared__ Shared s;
	auto block = cg::this_thread_block();
	uint32_t hb = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pmin = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix = { pmin.x + block.thread_index().x, pmin.y + block.thread_index().y };
	uint32_t pid = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };
	bool inside = pix.x < W && pix.y < H;
	bool done = !inside;
	uint2 range = b.ranges[block.group_index().y * hb + block.group_index().x];
	int tr = block.thread_rank(), lane = tr & 31;
	size_t HW = (size_t)H * W;
	float X[4] = { 0 }, r[4] = { 0 }, cf[4] = { 0 };
	float pix_err = 0.0f;
	if (inside) {
		for (int c = 0; c < 4; c++) {
			X[c] = img[c * HW + pid];
			r[c] = res[c * HW + pid];
			cf[c] = coef[c * HW + pid];
			if constexpr (ERR) pix_err += cf[c] * fabsf(r[c]);
		}
	}
	// final transmittance: forward.cu writes out_opacity = 1 - T where the ray stops
	const bool cov = opa != nullptr && cw > 0.0f;
	float Tf = (cov && inside) ? fmaxf(0.0f, 1.0f - opa[pid]) : 0.0f;
	int n = range.y - range.x;
#ifdef CAPASPLAT_RAY_TAIL
	// Deleting splat j divides every later transmittance by (1 - a_j), so a tail splat k joins the render while
	// T_k (1 - a_k) >= 1e-4 (1 - a_j). a_j <= 0.99, so the tail is recorded until T < 1e-6 (at most TAIL_MAX splats).
	float tv[TAIL_MAX], twx[TAIL_MAX][4];
	int nt = 0;
	{
		float Tv = 1.0f;
		bool term = false, fin = !inside;
		for (int start = 0; start < n; start += BATCH) {
			if (__syncthreads_count(fin) == BS) break;
			load_batch(s, b, cand, range, start, tr);
			block.sync();
			int m = min(BATCH, n - start);
			for (int j = 0; j < m; j++) {
				if (fin) continue;
				float a;
				if (!alpha_of(s, j, pixf, a)) continue;
				float tT = Tv * (1 - a);
				if (!term && tT < 0.0001f) term = true;
				if (term) {
					float w = Tv * a;
					tv[nt] = tT;
					twx[nt][0] = w * s.rgb[j][0]; twx[nt][1] = w * s.rgb[j][1]; twx[nt][2] = w * s.rgb[j][2];
					twx[nt][3] = w * s.z[j];
					nt++;
					if (tT < 1e-6f || nt >= TAIL_MAX) fin = true;
				}
				Tv = tT;
			}
			block.sync();
		}
	}
#endif
	float T = 1.0f, P[4] = { 0 };
	for (int start = 0; start < n; start += BATCH) {
		if (__syncthreads_count(done) == BS) break;
		load_batch(s, b, cand, range, start, tr);
		block.sync();
		int m = min(BATCH, n - start);
		for (int j = 0; j < m; j++) {
			float dl = 0.0f, dc = 0.0f, er = 0.0f, wt = 0.0f;
			if (!done) {
				float a;
				if (alpha_of(s, j, pixf, a)) {
					float tT = T * (1 - a);
					if (tT < 0.0001f) {
						done = true;
#ifdef CAPASPLAT_RAY_TAIL
						// j ends the ray and is never composited; deleting it lets the ray go on (entry 0 is j itself)
						if (s.flag[j]) {
							float inv = 1.0f / (1.0f - a), thr = 0.0001f * (1.0f - a);
							float add[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
							float Tend = Tf;
							for (int q = 1; q < nt; q++) {
								if (tv[q] < thr) break;
								for (int c = 0; c < 4; c++) add[c] += twx[q][c];
								Tend = tv[q] * inv;
							}
							for (int c = 0; c < 4; c++) {
								float dX = inv * add[c];
								float e = (c < 3) ? ea * dX : dX;
								dl += cf[c] * (fabsf(r[c] + e) - fabsf(r[c]));
							}
							if (cov) dc = cw * fminf(1.0f, Tend - Tf);
						}
#endif
					}
					else {
						float w = T * a;
						float x[4] = { s.rgb[j][0], s.rgb[j][1], s.rgb[j][2], s.z[j] };
						for (int c = 0; c < 4; c++) P[c] += w * x[c];
						if (s.flag[j]) {
							if constexpr (ERR) { er = w * pix_err; wt = w; }
							float rr = a / (1.0f - a);
#ifdef CAPASPLAT_RAY_TAIL
							float inv = 1.0f / (1.0f - a), thr = 0.0001f * (1.0f - a);
							float add[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
							float Tend = Tf;                 // T at the new stop, before the 1 / (1 - a) rescale
							bool grew = false;
							for (int q = 0; q < nt; q++) {
								if (tv[q] < thr) break;
								for (int c = 0; c < 4; c++) add[c] += twx[q][c];
								Tend = tv[q];
								grew = true;
							}
#endif
							for (int c = 0; c < 4; c++) {
#ifdef CAPASPLAT_RAY_TAIL
								float dX = -w * x[c] + rr * (X[c] - P[c]) + inv * add[c];
#else
								float dX = -w * x[c] + rr * (X[c] - P[c]);
#endif
								float e = (c < 3) ? ea * dX : dX;
								dl += cf[c] * (fabsf(r[c] + e) - fabsf(r[c]));
							}
							// exact opacity lost by the pixel when i is deleted: a / (1 - a) T_final
#ifdef CAPASPLAT_RAY_TAIL
							if (cov) dc = cw * fminf(1.0f, grew ? (Tend * inv - Tf) : (a / fmaxf(1.0f - a, 1e-4f)) * Tf);
#else
							if (cov) dc = cw * fminf(1.0f, (a / fmaxf(1.0f - a, 1e-4f)) * Tf);
#endif
						}
						T = tT;
					}
				}
			}
			if (s.flag[j]) {               // block-uniform
				float v = warp_sum(dl);
				if (lane == 0 && v != 0.0f) atomicAdd(out + s.id[j], v);
				if (cov) {                 // grid-uniform
					float vc = warp_sum(dc);
					if (lane == 0 && vc != 0.0f) atomicAdd(out_cov + s.id[j], vc);
				}
				if constexpr (ERR) {
					float ve = warp_sum(er);
					if (lane == 0 && ve != 0.0f) atomicAdd(out_err + s.id[j], ve);
					float vw = warp_sum(wt);
					if (lane == 0 && vw != 0.0f) atomicAdd(out_wt + s.id[j], vw);
				}
			}
		}
		block.sync();
	}
}

static dim3 grid_of(int W, int H) { return dim3((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1); }

template <bool ERR>
static std::vector<torch::Tensor> run_removal(
	const torch::Tensor& geom, const torch::Tensor& binning, const torch::Tensor& imgb, int P, int num_rendered, int W, int H,
	const torch::Tensor& cand, const torch::Tensor& img, const torch::Tensor& res, const torch::Tensor& coef, double ea,
	const torch::Tensor& opa, double cov_w)
{
	Bufs b = get_bufs(geom, binning, imgb, P, num_rendered, W, H);
	auto fo = img.options().dtype(torch::kFloat32);
	bool cov = opa.numel() > 0 && cov_w > 0.0;
	torch::Tensor out = torch::zeros({P}, fo);
	torch::Tensor out_cov = torch::zeros({cov ? P : 0}, fo);
	torch::Tensor out_err = torch::zeros({ERR ? P : 0}, fo);
	torch::Tensor out_wt = torch::zeros({ERR ? P : 0}, fo);
	removal_k<ERR><<<grid_of(W, H), dim3(BLOCK_X, BLOCK_Y, 1)>>>(
		b, W, H, cand.data_ptr<unsigned char>(), img.data_ptr<float>(), res.data_ptr<float>(), coef.data_ptr<float>(),
		(float)ea, out.data_ptr<float>(), cov ? opa.data_ptr<float>() : nullptr, cov ? (float)cov_w : 0.0f,
		cov ? out_cov.data_ptr<float>() : nullptr, ERR ? out_err.data_ptr<float>() : nullptr,
		ERR ? out_wt.data_ptr<float>() : nullptr);
	return {out, out_cov, out_err, out_wt};
}

std::vector<torch::Tensor> removal_loss(
	const torch::Tensor& geom, const torch::Tensor& binning, const torch::Tensor& imgb, int P, int num_rendered, int W, int H,
	const torch::Tensor& cand, const torch::Tensor& img, const torch::Tensor& res, const torch::Tensor& coef, double ea,
	const torch::Tensor& opa, double cov_w)
{
	return run_removal<false>(geom, binning, imgb, P, num_rendered, W, H, cand, img, res, coef, ea, opa, cov_w);
}

std::vector<torch::Tensor> value_error(
	const torch::Tensor& geom, const torch::Tensor& binning, const torch::Tensor& imgb, int P, int num_rendered, int W, int H,
	const torch::Tensor& cand, const torch::Tensor& img, const torch::Tensor& res, const torch::Tensor& coef, double ea,
	const torch::Tensor& opa, double cov_w)
{
	return run_removal<true>(geom, binning, imgb, P, num_rendered, W, H, cand, img, res, coef, ea, opa, cov_w);
}

// ------------------------------------------------------------------------------------------------ baselines
// cnt (P)     : number of pixels the Gaussian contributes to (LightGaussian).
// mom (P, 15) : MOM only. Upper triangle (row-major) of M = sum_p g2 G^2 q q^T with q = d power / d (px, py, c0, c1, c2),
//               G = opacity exp(power), g2 = sum_c (dC_c / d alpha)^2 and dC / d alpha_i = T_i c_i - (X - P_i) / (1 - alpha_i).
//               The PUP 3D-GS Fisher of the view is D^T M D with D = d (px, py, conic) / d (xyz, scale) (5 x 6). As in the
//               official backward, G is not gated by the 0.99 alpha clamp.
template <bool MOM>
__global__ void __launch_bounds__(BS) view_stats_k(Bufs b, int W, int H, const float* __restrict__ img,
	float* __restrict__ cnt, double* __restrict__ mom)
{
	__shared__ Shared s;
	auto block = cg::this_thread_block();
	uint32_t hb = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix = { block.group_index().x * BLOCK_X + block.thread_index().x, block.group_index().y * BLOCK_Y + block.thread_index().y };
	uint32_t pid = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };
	bool inside = pix.x < W && pix.y < H;
	bool done = !inside;
	uint2 range = b.ranges[block.group_index().y * hb + block.group_index().x];
	int tr = block.thread_rank(), lane = tr & 31;
	size_t HW = (size_t)H * W;
	float X[3] = { 0 }, P[3] = { 0 }, T = 1.0f;
	if (MOM && inside) for (int c = 0; c < 3; c++) X[c] = img[c * HW + pid];
	int n = range.y - range.x;
	for (int start = 0; start < n; start += BATCH) {
		if (__syncthreads_count(done) == BS) break;
		load_batch(s, b, nullptr, range, start, tr);
		block.sync();
		int m = min(BATCH, n - start);
		for (int j = 0; j < m; j++) {
			bool hit = false;
			float q[5] = { 0 }, f2 = 0.0f;
			if (!done) {
				float a;
				if (alpha_of(s, j, pixf, a)) {
					float tT = T * (1 - a);
					if (tT < 0.0001f) done = true;
					else {
						hit = true;
						if constexpr (MOM) {
							float w = T * a, g2 = 0.0f;
							for (int c = 0; c < 3; c++) {
								P[c] += w * s.rgb[j][c];
								float g = T * s.rgb[j][c] - (X[c] - P[c]) / (1.0f - a);
								g2 += g * g;
							}
							float4 co = s.co[j];
							float dx = s.xy[j].x - pixf.x, dy = s.xy[j].y - pixf.y;
							float G = co.w * exp(-0.5f * (co.x * dx * dx + co.z * dy * dy) - co.y * dx * dy);
							f2 = g2 * G * G;
							q[0] = -(co.x * dx + co.y * dy); q[1] = -(co.z * dy + co.y * dx);
							q[2] = -0.5f * dx * dx; q[3] = -dx * dy; q[4] = -0.5f * dy * dy;
						}
						T = tT;
					}
				}
			}
			int nh = __popc(__ballot_sync(0xffffffff, hit));
			if (nh == 0) continue;
			if (lane == 0) atomicAdd(cnt + s.id[j], (float)nh);
			if constexpr (MOM) {
				int o = 0;
				for (int r = 0; r < 5; r++) for (int c = r; c < 5; c++, o++) {
					double v = warp_sum((double)f2 * q[r] * q[c]);
					if (lane == 0) atomicAdd(mom + (size_t)15 * s.id[j] + o, v);
				}
			}
		}
		block.sync();
	}
}

std::vector<torch::Tensor> view_stats(const torch::Tensor& geom, const torch::Tensor& binning, const torch::Tensor& imgb,
                                         int P, int num_rendered, int W, int H, const torch::Tensor& img)
{
	Bufs b = get_bufs(geom, binning, imgb, P, num_rendered, W, H);
	auto fo = geom.options().dtype(torch::kFloat32);
	bool mom = img.numel() > 0;
	torch::Tensor cnt = torch::zeros({P}, fo);
	torch::Tensor M = mom ? torch::zeros({P, 15}, fo.dtype(torch::kFloat64)) : torch::empty({0}, fo.dtype(torch::kFloat64));
	if (P > 0 && num_rendered > 0) {
		auto kern = mom ? view_stats_k<true> : view_stats_k<false>;
		kern<<<grid_of(W, H), dim3(BLOCK_X, BLOCK_Y, 1)>>>(b, W, H, mom ? img.data_ptr<float>() : nullptr,
		                                                    cnt.data_ptr<float>(), mom ? M.data_ptr<double>() : nullptr);
	}
	return {cnt, M};
}
