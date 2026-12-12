/* src/kmain.c - Freestanding C90 x86-64 kernel entry for El Torito
 * no-emulation live CD-ROM & bare-metal boot with AVX/AVX-2 support
 * (no AVX-512 required), integer fixed-point Shannon entropy, Mamdani
 * fuzzy inference over non-deterministic input facts, and deterministic rules
 * and deterministic output results, fixed-point SNN spiking + STDP + Hebbian
 * learning over [8][256] synaptic edge weights based on synaptic nodes and
 * synaptic edges, per-neuron raster & [8][256] row-sum diagnostics,
 * regime-tuned plasticity, deterministic FSM, and anti-thrashing guard.
 */

#define COM1_THR       ((unsigned short)0x03F8U)
#define COM1_LSR       ((unsigned short)0x03FDU)
#define COM1_SCR       ((unsigned short)0x03FFU)

#define ZEVO_STATUS_ADDR      0x00000501UL
#define ZEVO_VGA_TEXT_ADDR    0x000B8000UL

#define ZEVO_MAX_TICKS        16U
#define ZEVO_MIN_DWELL_TICKS   3U
#define ZEVO_ENTROPY_BINS      8U
#define ZEVO_VEC_LANES         8U
#define ZEVO_SNN_NEURONS       8U
#define ZEVO_SNN_NODES         8U
#define ZEVO_SNN_EDGES       256U   /* 2^8 = 256 synaptic edge lanes */

/* Q16.16 fixed-point constants (strict C90 long / unsigned long) */
#define ZEVO_Q16_ONE           65536L
#define ZEVO_Q16_LEAK          61603L   /* ~0.94 in Q16.16 */
#define ZEVO_Q16_THRESH        65536L   /* 1.00 in Q16.16 */
#define ZEVO_Q16_W_MIN       (-65536L)  /* -1.00 in Q16.16 */
#define ZEVO_Q16_W_MAX         65536L   /* +1.00 in Q16.16 */
#define ZEVO_Q16_STDP_LR        4096L   /* ~0.0625 in Q16.16 */
#define ZEVO_Q16_LAT_INHIB     16384L   /* 0.25 in Q16.16 */

/* Linker-provided Stage 04 .bss bounds */
extern unsigned char __stage04_bss_start[];
extern unsigned char __stage04_bss_end[];

typedef enum {
	ZEVO_FSM_INIT = 0,
	ZEVO_FSM_OBSERVE = 1,
	ZEVO_FSM_STABILIZE = 2,
	ZEVO_FSM_ADAPT = 3,
	ZEVO_FSM_LOCKED = 4
} zevo_fsm_state_t;

typedef struct {
	unsigned int has_osxsave;
	unsigned int has_avx;
	unsigned int has_avx2;
	unsigned int has_avx512f;
	unsigned int ymm_enabled;
} zevo_simd_caps_t;

typedef struct {
	unsigned int raw_jitter;
	unsigned int raw_bus_delta;
	unsigned int permille_activity; /* 0..1000 */
	unsigned int permille_jitter; /* 0..1000 */
} zevo_nondet_fact_t;

typedef struct {
	unsigned int low; /* 0..1000 */
	unsigned int med; /* 0..1000 */
	unsigned int high; /* 0..1000 */
} zevo_fuzzy_set_t;

typedef struct {
	long v_q16; /* membrane potential (Q16.16) */
	long last_spike_q16; /* last spike tick in Q16.16, negative if never */
	unsigned int fired; /* 1 if spiked this tick, else 0 */
	unsigned int spike_total;
} zevo_snn_neuron_t;

typedef struct {
	unsigned int src_node; /* 0..ZEVO_SNN_NODES - 1 */
	unsigned int dst_node; /* 0..ZEVO_SNN_NODES - 1 */
	long gain_q16; /* edge routing gain (Q16.16) */
	long last_pre_q16; /* last presynaptic arrival tick (Q16.16) */
	long last_post_q16; /* last postsynaptic spike tick (Q16.16) */
} zevo_synaptic_edge_t;

typedef struct {
	zevo_fsm_state_t state;
	unsigned int tick;
	unsigned int dwell_ticks;
	unsigned int rank_level; /* 1..8 */
	unsigned int last_entropy_pm; /* 0..1000 */
	unsigned int last_mamdani_pm; /* 0..1000 */
	unsigned int transition_count;
	unsigned int anti_tramp_blocks;
	unsigned int hist_bins[ZEVO_ENTROPY_BINS];
	unsigned int hist_total;
	unsigned int vec_acc;
	unsigned int snn_spike_events;
	unsigned int snn_last_raster; /* 8-bit spike mask for latest tick */
	long snn_weight_sum_q16;
	long snn_w_min_q16;
	long snn_w_max_q16;
	long row_sum_q16[ZEVO_SNN_NEURONS];
	zevo_snn_neuron_t neurons[ZEVO_SNN_NEURONS];
	zevo_synaptic_edge_t syn_edges[ZEVO_SNN_EDGES];
	long syn_weights[ZEVO_SNN_NEURONS][ZEVO_SNN_EDGES]; /* [8][256] Q16.16 */
} zevo_governor_t;

typedef struct {
	unsigned long hi; /* upper 32 bits */
	unsigned long lo; /* lower 32 bits */
} zevo_u64_t;

/* .bss-resident state verified after startup zeroing */
static zevo_governor_t g_gov;
static zevo_simd_caps_t g_simd_caps;
static unsigned char g_bss_probe[16];

__attribute__((aligned(32))) static int g_vec_a[ZEVO_VEC_LANES];
__attribute__((aligned(32))) static int g_vec_b[ZEVO_VEC_LANES];
__attribute__((aligned(32))) static int g_vec_out[ZEVO_VEC_LANES];

static void kmain_body(void);

/* ------------------------------------------------------------------------- */
/* 1. Pure ANSI C89/90 64-Bit Fixed-Point Arithmetic                         */
/* ------------------------------------------------------------------------- */

static unsigned long u32_mask(unsigned long v) {
	return v & 0xFFFFFFFFUL;
}

static zevo_u64_t u64_make(unsigned long hi, unsigned long lo) {
	zevo_u64_t r;
	r.hi = u32_mask(hi);
	r.lo = u32_mask(lo);
	return r;
}

static zevo_u64_t u64_from_u32(unsigned int v) {
	return u64_make(0UL, (unsigned long) v);
}

static zevo_u64_t u64_from_long(long v) {
	if (v < 0L) {
		return u64_make(0xFFFFFFFFUL, u32_mask((unsigned long) v));
	}
	return u64_make(0UL, u32_mask((unsigned long) v));
}

static int u64_is_zero(zevo_u64_t a) {
	return (u32_mask(a.hi) == 0UL && u32_mask(a.lo) == 0UL) ? 1 : 0;
}

static int u64_ge(zevo_u64_t a, zevo_u64_t b) {
	unsigned long ahi = u32_mask(a.hi);
	unsigned long bhi = u32_mask(b.hi);
	if (ahi != bhi) {
		return (ahi > bhi) ? 1 : 0;
	}
	return (u32_mask(a.lo) >= u32_mask(b.lo)) ? 1 : 0;
}

static zevo_u64_t u64_add(zevo_u64_t a, zevo_u64_t b) {
	unsigned long alo = u32_mask(a.lo);
	unsigned long blo = u32_mask(b.lo);
	unsigned long sum_lo = u32_mask(alo + blo);
	unsigned long carry = (sum_lo < alo) ? 1UL : 0UL;
	unsigned long sum_hi = u32_mask(u32_mask(a.hi) + u32_mask(b.hi) + carry);
	return u64_make(sum_hi, sum_lo);
}

static zevo_u64_t u64_sub(zevo_u64_t a, zevo_u64_t b) {
	unsigned long alo = u32_mask(a.lo);
	unsigned long blo = u32_mask(b.lo);
	unsigned long diff_lo = u32_mask(alo - blo);
	unsigned long borrow = (alo < blo) ? 1UL : 0UL;
	unsigned long diff_hi = u32_mask(u32_mask(a.hi) - u32_mask(b.hi) - borrow);
	return u64_make(diff_hi, diff_lo);
}

static zevo_u64_t u64_shl(zevo_u64_t a, unsigned int shift) {
	unsigned long hi = u32_mask(a.hi);
	unsigned long lo = u32_mask(a.lo);
	if (shift == 0U) {
		return u64_make(hi, lo);
	}
	if (shift >= 64U) {
		return u64_make(0UL, 0UL);
	}
	if (shift >= 32U) {
		return u64_make(u32_mask(lo << (shift - 32U)), 0UL);
	}
	return u64_make(u32_mask((hi << shift) | (lo >> (32U - shift))),
			u32_mask(lo << shift));
}

static zevo_u64_t u64_shr(zevo_u64_t a, unsigned int shift) {
	unsigned long hi = u32_mask(a.hi);
	unsigned long lo = u32_mask(a.lo);
	if (shift == 0U) {
		return u64_make(hi, lo);
	}
	if (shift >= 64U) {
		return u64_make(0UL, 0UL);
	}
	if (shift >= 32U) {
		return u64_make(0UL, u32_mask(hi >> (shift - 32U)));
	}
	return u64_make(u32_mask(hi >> shift),
			u32_mask((lo >> shift) | (hi << (32U - shift))));
}

static zevo_u64_t u64_mul_32x32(unsigned long a, unsigned long b) {
	unsigned long a0 = a & 0xFFFFUL;
	unsigned long a1 = (a >> 16) & 0xFFFFUL;
	unsigned long b0 = b & 0xFFFFUL;
	unsigned long b1 = (b >> 16) & 0xFFFFUL;

	unsigned long p00 = a0 * b0;
	unsigned long p01 = a0 * b1;
	unsigned long p10 = a1 * b0;
	unsigned long p11 = a1 * b1;

	unsigned long mid1 = (p00 >> 16) + (p01 & 0xFFFFUL) + (p10 & 0xFFFFUL);
	unsigned long lo = ((mid1 & 0xFFFFUL) << 16) | (p00 & 0xFFFFUL);
	unsigned long hi = p11 + (p01 >> 16) + (p10 >> 16) + (mid1 >> 16);

	return u64_make(hi, lo);
}

static zevo_u64_t u64_mul(zevo_u64_t a, zevo_u64_t b) {
	zevo_u64_t lo_lo = u64_mul_32x32(u32_mask(a.lo), u32_mask(b.lo));
	unsigned long cross = u32_mask(
			u32_mask(u32_mask(a.hi) * u32_mask(b.lo))
					+ u32_mask(u32_mask(a.lo) * u32_mask(b.hi)));
	return u64_make(u32_mask(lo_lo.hi + cross), lo_lo.lo);
}

static zevo_u64_t u64_div(zevo_u64_t dividend, zevo_u64_t divisor) {
	zevo_u64_t q = u64_make(0UL, 0UL);
	zevo_u64_t rem = u64_make(0UL, 0UL);
	int bit;

	if (u64_is_zero(divisor) != 0) {
		return u64_make(0UL, 0UL);
	}

	for (bit = 63; bit >= 0; bit -= 1) {
		unsigned long next_bit =
				(bit >= 32) ?
						((u32_mask(dividend.hi) >> (unsigned int) (bit - 32))
								& 1UL) :
						((u32_mask(dividend.lo) >> (unsigned int) bit) & 1UL);
		rem = u64_add(u64_shl(rem, 1U), u64_make(0UL, next_bit));
		if (u64_ge(rem, divisor) != 0) {
			rem = u64_sub(rem, divisor);
			if (bit >= 32) {
				q.hi = u32_mask(q.hi | (1UL << (unsigned int) (bit - 32)));
			} else {
				q.lo = u32_mask(q.lo | (1UL << (unsigned int) bit));
			}
		}
	}

	return q;
}

static long s64_mul_shr16(long a, long b) {
	int neg = 0;
	unsigned long ua;
	unsigned long ub;
	zevo_u64_t prod;
	zevo_u64_t shifted;
	long res;

	if (a < 0L) {
		neg = !neg;
		ua = (unsigned long) (-(a + 1L)) + 1UL;
	} else {
		ua = (unsigned long) a;
	}

	if (b < 0L) {
		neg = !neg;
		ub = (unsigned long) (-(b + 1L)) + 1UL;
	} else {
		ub = (unsigned long) b;
	}

	prod = u64_mul_32x32(ua, ub);
	shifted = u64_shr(prod, 16U);
	res = (long) shifted.lo;
	return neg ? -res : res;
}

static long q16_mul(long a, long b) {
	return s64_mul_shr16(a, b);
}

static long q16_clamp_weight(long w) {
	if (w > ZEVO_Q16_W_MAX) {
		return ZEVO_Q16_W_MAX;
	}
	if (w < ZEVO_Q16_W_MIN) {
		return ZEVO_Q16_W_MIN;
	}
	return w;
}

static unsigned int clamp_pm(unsigned int v) {
	return (v > 1000U) ? 1000U : v;
}

static unsigned int min_u(unsigned int a, unsigned int b) {
	return (a < b) ? a : b;
}

static unsigned int max_u(unsigned int a, unsigned int b) {
	return (a > b) ? a : b;
}

/* ------------------------------------------------------------------------- */
/* 2. Hardware I/O, CPUID, SIMD Control & Serial Diagnostics               */
/* ------------------------------------------------------------------------- */

static void write_mmio_u8(unsigned long addr, unsigned char val) {
	volatile unsigned char *ptr;
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif
	ptr = (volatile unsigned char*) addr;
	*ptr = val;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
}

static void write_vga_cell(unsigned int cell_idx, unsigned short val) {
	volatile unsigned short *vga;
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif
	vga = (volatile unsigned short*) ZEVO_VGA_TEXT_ADDR;
	vga[cell_idx] = val;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
}

static void io_outb(unsigned short port, unsigned char val) {
	__asm__ __volatile__ (
			"outb %0, %1"
			:
			: "a" (val), "Nd" (port)
			: "memory"
	);
}

static unsigned char io_inb(unsigned short port) {
	unsigned char ret;
	__asm__ __volatile__ (
			"inb %1, %0"
			: "=a" (ret)
			: "Nd" (port)
			: "memory"
	);
	return ret;
}

static unsigned long read_tsc(void) {
	unsigned int lo = 0U;
	unsigned int hi = 0U;
	__asm__ __volatile__ (
			"rdtsc"
			: "=a" (lo), "=d" (hi)
			:
			: "memory"
	);
	return (((unsigned long) hi) << 32) | (unsigned long) lo;
}

static void cpuid_leaf(unsigned int leaf, unsigned int subleaf,
		unsigned int *eax, unsigned int *ebx, unsigned int *ecx,
		unsigned int *edx) {
	unsigned int a = 0U;
	unsigned int b = 0U;
	unsigned int c = 0U;
	unsigned int d = 0U;
	__asm__ __volatile__ (
			"cpuid"
			: "=a" (a), "=b" (b), "=c" (c), "=d" (d)
			: "a" (leaf), "c" (subleaf)
			: "memory"
	);
	*eax = a;
	*ebx = b;
	*ecx = c;
	*edx = d;
}

static unsigned int read_xcr0_lo(void) {
	unsigned int lo = 0U;
	unsigned int hi = 0U;
	__asm__ __volatile__ (
			"xgetbv"
			: "=a" (lo), "=d" (hi)
			: "c" (0U)
			: "memory"
	);
	(void) hi;
	return lo;
}

static void probe_simd_caps(zevo_simd_caps_t *caps) {
	unsigned int eax = 0U;
	unsigned int ebx = 0U;
	unsigned int ecx = 0U;
	unsigned int edx = 0U;
	unsigned int max_leaf = 0U;
	unsigned int xcr0;

	if (caps == (zevo_simd_caps_t*) 0) {
		return;
	}

	caps->has_osxsave = 0U;
	caps->has_avx = 0U;
	caps->has_avx2 = 0U;
	caps->has_avx512f = 0U;
	caps->ymm_enabled = 0U;

	cpuid_leaf(0U, 0U, &max_leaf, &ebx, &ecx, &edx);
	if (max_leaf >= 1U) {
		cpuid_leaf(1U, 0U, &eax, &ebx, &ecx, &edx);
		caps->has_osxsave = ((ecx & (1U << 27)) != 0U) ? 1U : 0U;
		caps->has_avx = ((ecx & (1U << 28)) != 0U) ? 1U : 0U;
	}

	if (caps->has_osxsave != 0U) {
		xcr0 = read_xcr0_lo();
		if ((xcr0 & 0x6U) == 0x6U) {
			caps->ymm_enabled = 1U;
		}
	}

	if (max_leaf >= 7U && caps->has_avx != 0U && caps->ymm_enabled != 0U) {
		cpuid_leaf(7U, 0U, &eax, &ebx, &ecx, &edx);
		caps->has_avx2 = ((ebx & (1U << 5)) != 0U) ? 1U : 0U;
		caps->has_avx512f = ((ebx & (1U << 16)) != 0U) ? 1U : 0U;
	}
	(void) eax;
	(void) edx;
}

static void serial_putc(char c) {
	while ((io_inb(COM1_LSR) & (unsigned char) 0x20U) == 0U) {
		/* wait for Transmitter Holding Register empty */
	}
	io_outb(COM1_THR, (unsigned char) c);
}

static void serial_puts(const char *s) {
	unsigned int i = 0U;
	if (s == (const char*) 0) {
		return;
	}
	while (s[i] != '\0') {
		serial_putc(s[i]);
		i += 1U;
	}
}

static void serial_put_u32_hex(unsigned int val) {
	static const char hex[] = "0123456789ABCDEF";
	int shift = 28;
	serial_puts("0x");
	while (shift >= 0) {
		serial_putc(hex[(val >> shift) & 0xFU]);
		shift -= 4;
	}
}

static void serial_put_u8_hex(unsigned int val) {
	static const char hex[] = "0123456789ABCDEF";
	serial_puts("0x");
	serial_putc(hex[(val >> 4) & 0xFU]);
	serial_putc(hex[val & 0xFU]);
}

static void serial_put_permille(unsigned int pm) {
	unsigned int whole;
	unsigned int frac;
	pm = clamp_pm(pm);
	whole = pm / 1000U;
	frac = (pm % 1000U) / 10U;
	serial_putc((char) ('0' + (whole % 10U)));
	serial_putc('.');
	serial_putc((char) ('0' + ((frac / 10U) % 10U)));
	serial_putc((char) ('0' + (frac % 10U)));
}

static void vec8_mul2_int32(const int *a, const int *b, int *out,
		unsigned int use_avx2) {
	unsigned int i;

	if (a == (const int*) 0 || b == (const int*) 0 || out == (int*) 0) {
		return;
	}

	if (use_avx2 != 0U) {
		__asm__ __volatile__ (
				".code64\n\t"
				"    vmovdqa (%0), %%ymm0\n\t"
				"    vmovdqa (%1), %%ymm1\n\t"
				"    vpmulld %%ymm1, %%ymm0, %%ymm0\n\t"
				"    vpaddd  %%ymm0, %%ymm0, %%ymm0\n\t"
				"    vmovdqa %%ymm0, (%2)\n\t"
				"    vzeroupper\n\t"
				:
				: "r" (a), "r" (b), "r" (out)
				: "memory", "cc", "xmm0", "xmm1"
		);
		return;
	}

	for (i = 0U; i < ZEVO_VEC_LANES; i += 1U) {
		out[i] = (a[i] * b[i]) * 2;
	}
}

/* ------------------------------------------------------------------------- */
/* 3. Fixed-Point Shannon Entropy & Mamdani Fuzzy Inference                */
/* ------------------------------------------------------------------------- */

static unsigned int log2_q16_u32(unsigned int x) {
	unsigned int msb = 0U;
	unsigned int frac_q16 = 0U;
	unsigned int tmp;
	int bit;
	zevo_u64_t two_q16 = u64_make(0UL, 0x20000UL);

	if (x <= 1U) {
		return 0U;
	}
	tmp = x;
	while (tmp > 1U) {
		tmp >>= 1;
		msb += 1U;
	}

	if (msb <= 16U) {
		tmp = x << (16U - msb);
	} else {
		tmp = x >> (msb - 16U);
	}

	for (bit = 15; bit >= 0; bit -= 1) {
		zevo_u64_t sq = u64_shr(u64_mul(u64_from_u32(tmp), u64_from_u32(tmp)),
				16U);
		if (u64_ge(sq, two_q16) != 0) {
			frac_q16 |= (1U << (unsigned int) bit);
			tmp = (unsigned int) u64_shr(sq, 1U).lo;
		} else {
			tmp = (unsigned int) sq.lo;
		}
	}

	return (msb << 16) | frac_q16;
}

static unsigned int compute_entropy_pm(const unsigned int *bins,
		unsigned int total, unsigned int n_bins) {
	zevo_u64_t weighted_diff_q16 = u64_from_u32(0U);
	zevo_u64_t h_q16;
	zevo_u64_t norm_pm;
	unsigned int log2_total_q16;
	unsigned int log2_bins_q16;
	unsigned int i;

	if (bins == (const unsigned int*) 0 || total == 0U || n_bins <= 1U) {
		return 0U;
	}

	log2_total_q16 = log2_q16_u32(total);
	log2_bins_q16 = log2_q16_u32(n_bins);
	if (log2_bins_q16 == 0U) {
		return 0U;
	}

	for (i = 0U; i < n_bins; i += 1U) {
		unsigned int c = bins[i];
		if (c >= 1U) {
			unsigned int c_log2_q16 = log2_q16_u32(c);
			unsigned int diff_q16 =
					(log2_total_q16 > c_log2_q16) ?
							(log2_total_q16 - c_log2_q16) : 0U;
			zevo_u64_t term = u64_mul(u64_from_u32(c), u64_from_u32(diff_q16));
			weighted_diff_q16 = u64_add(weighted_diff_q16, term);
		}
	}

	h_q16 = u64_div(weighted_diff_q16, u64_from_u32(total));
	norm_pm = u64_div(u64_mul(h_q16, u64_from_u32(1000U)),
			u64_from_u32(log2_bins_q16));
	return clamp_pm((unsigned int) norm_pm.lo);
}

static void sample_facts(zevo_nondet_fact_t *out) {
	unsigned long t0;
	unsigned char lsr0;
	unsigned long t1;
	unsigned char scr_prev;
	unsigned long t2;
	unsigned long d_jit;
	unsigned long d_bus;
	unsigned int act_raw;

	if (out == (zevo_nondet_fact_t*) 0) {
		return;
	}

	t0 = read_tsc();
	lsr0 = io_inb(COM1_LSR);
	t1 = read_tsc();
	scr_prev = io_inb(COM1_SCR);

	io_outb(COM1_SCR, (unsigned char) ((t1 ^ (unsigned long) lsr0) & 0xFFUL));
	t2 = read_tsc();
	io_outb(COM1_SCR, scr_prev);

	d_jit = (t1 >= t0) ? (t1 - t0) : 0UL;
	d_bus = (t2 >= t1) ? (t2 - t1) : 0UL;

	out->raw_jitter = (unsigned int) ((d_jit > 0xFFFFUL) ? 0xFFFFUL : d_jit);
	out->raw_bus_delta = (unsigned int) ((d_bus > 0xFFFFUL) ? 0xFFFFUL : d_bus);

	out->permille_jitter = clamp_pm((out->raw_jitter * 1000U) / 256U);
	act_raw = ((out->raw_bus_delta * 700U) / 512U)
			+ ((((unsigned int) lsr0 ^ (unsigned int) scr_prev) & 0x0FU) * 20U);
	out->permille_activity = clamp_pm(act_raw);
}

static void fuzzify_pm(unsigned int x, zevo_fuzzy_set_t *out) {
	if (out == (zevo_fuzzy_set_t*) 0) {
		return;
	}
	x = clamp_pm(x);

	if (x <= 250U) {
		out->low = 1000U;
	} else if (x < 500U) {
		out->low = ((500U - x) * 1000U) / 250U;
	} else {
		out->low = 0U;
	}

	if (x <= 200U || x >= 800U) {
		out->med = 0U;
	} else if (x <= 500U) {
		out->med = ((x - 200U) * 1000U) / 300U;
	} else {
		out->med = ((800U - x) * 1000U) / 300U;
	}

	if (x <= 500U) {
		out->high = 0U;
	} else if (x < 750U) {
		out->high = ((x - 500U) * 1000U) / 250U;
	} else {
		out->high = 1000U;
	}
}

static unsigned int eval_mamdani_pm(unsigned int activity_pm,
		unsigned int entropy_pm) {
	zevo_fuzzy_set_t act;
	zevo_fuzzy_set_t ent;
	unsigned int w1;
	unsigned int w2;
	unsigned int w3;
	unsigned int w4;
	zevo_u64_t num;
	zevo_u64_t den;

	fuzzify_pm(activity_pm, &act);
	fuzzify_pm(entropy_pm, &ent);

	w1 = min_u(act.low, ent.low);
	w2 = max_u(act.med, ent.med);
	w3 = min_u(act.high, ent.low);
	w4 = ent.high;

	num = u64_add(
			u64_add(u64_mul(u64_from_u32(w1), u64_from_u32(200U)),
					u64_mul(u64_from_u32(w2), u64_from_u32(550U))),
			u64_add(u64_mul(u64_from_u32(w3), u64_from_u32(850U)),
					u64_mul(u64_from_u32(w4), u64_from_u32(350U))));
	den = u64_add(u64_add(u64_from_u32(w1), u64_from_u32(w2)),
			u64_add(u64_from_u32(w3), u64_from_u32(w4)));

	if (u64_is_zero(den) != 0) {
		return 500U;
	}
	return clamp_pm((unsigned int) u64_div(num, den).lo);
}

/* ------------------------------------------------------------------------- */
/* 4. Fixed-Point [8][256] SNN Spiking, STDP, Hebbian & Regime Plasticity  */
/* ------------------------------------------------------------------------- */

static long q16_stdp_decay(long abs_dt_q16) {
	zevo_u64_t x_u64;
	zevo_u64_t x2_u64;
	zevo_u64_t denom_u64;
	zevo_u64_t num_u64;
	zevo_u64_t one_u64 = u64_from_long(ZEVO_Q16_ONE);
	zevo_u64_t cutoff_u64 = u64_mul(u64_from_u32(8U), one_u64);

	if (abs_dt_q16 <= 0L) {
		return ZEVO_Q16_ONE;
	}
	x_u64 = u64_shr(u64_from_long(abs_dt_q16), 3U);
	if (u64_ge(x_u64, cutoff_u64) != 0) {
		return 0L;
	}
	x2_u64 = u64_shr(u64_mul(x_u64, x_u64), 16U);
	denom_u64 = u64_add(u64_add(one_u64, x_u64), u64_shr(x2_u64, 1U));
	if (u64_is_zero(denom_u64) != 0) {
		return 0L;
	}
	num_u64 = u64_shl(one_u64, 16U);
	return (long) u64_div(num_u64, denom_u64).lo;
}

static void regime_plasticity_params(zevo_fsm_state_t state, long *lr_scale_q16,
		long *inh_scale_q16) {
	if (lr_scale_q16 == (long*) 0 || inh_scale_q16 == (long*) 0) {
		return;
	}
	switch (state) {
	case ZEVO_FSM_ADAPT:
		*lr_scale_q16 = 81920L; /* 1.25x in Q16.16 */
		*inh_scale_q16 = 49152L; /* 0.75x in Q16.16 */
		break;
	case ZEVO_FSM_LOCKED:
		*lr_scale_q16 = 91750L; /* ~1.40x in Q16.16 */
		*inh_scale_q16 = 40960L; /* ~0.625x in Q16.16 */
		break;
	case ZEVO_FSM_STABILIZE:
		*lr_scale_q16 = 42598L; /* ~0.65x in Q16.16 */
		*inh_scale_q16 = 98304L; /* 1.50x in Q16.16 */
		break;
	case ZEVO_FSM_OBSERVE:
	case ZEVO_FSM_INIT:
	default:
		*lr_scale_q16 = ZEVO_Q16_ONE;
		*inh_scale_q16 = ZEVO_Q16_ONE;
		break;
	}
}

static void init_snn_plasticity(zevo_governor_t *gov) {
	unsigned int n;
	unsigned int e;

	if (gov == (zevo_governor_t*) 0) {
		return;
	}

	gov->snn_spike_events = 0U;
	gov->snn_last_raster = 0U;
	gov->snn_weight_sum_q16 = 0L;
	gov->snn_w_min_q16 = ZEVO_Q16_W_MAX;
	gov->snn_w_max_q16 = ZEVO_Q16_W_MIN;

	for (n = 0U; n < ZEVO_SNN_NEURONS; n += 1U) {
		gov->neurons[n].v_q16 = 0L;
		gov->neurons[n].last_spike_q16 = -ZEVO_Q16_ONE;
		gov->neurons[n].fired = 0U;
		gov->neurons[n].spike_total = 0U;
		gov->row_sum_q16[n] = 0L;
	}

	for (e = 0U; e < ZEVO_SNN_EDGES; e += 1U) {
		unsigned int src = e % ZEVO_SNN_NODES;
		unsigned int dst = ((e / ZEVO_SNN_NODES) + (e & 7U)) % ZEVO_SNN_NODES;
		if (src == dst) {
			dst = (dst + 1U) % ZEVO_SNN_NODES;
		}
		gov->syn_edges[e].src_node = src;
		gov->syn_edges[e].dst_node = dst;
		gov->syn_edges[e].gain_q16 = ((e & 1U) == 0U) ? 16384L : 8192L;
		gov->syn_edges[e].last_pre_q16 = -ZEVO_Q16_ONE;
		gov->syn_edges[e].last_post_q16 = -ZEVO_Q16_ONE;
	}

	for (n = 0U; n < ZEVO_SNN_NEURONS; n += 1U) {
		long rsum = 0L;
		for (e = 0U; e < ZEVO_SNN_EDGES; e += 1U) {
			long init_w;
			if (((n + e) & 3U) == 0U) {
				init_w = 1024L;
			} else if (((n ^ e) & 1U) == 0U) {
				init_w = 512L;
			} else {
				init_w = 256L;
			}
			gov->syn_weights[n][e] = init_w;
			rsum += init_w;
			if (init_w < gov->snn_w_min_q16) {
				gov->snn_w_min_q16 = init_w;
			}
			if (init_w > gov->snn_w_max_q16) {
				gov->snn_w_max_q16 = init_w;
			}
		}
		gov->row_sum_q16[n] = rsum;
		gov->snn_weight_sum_q16 += rsum;
	}
}

static void step_snn_stdp_hebbian(zevo_governor_t *gov,
		const zevo_nondet_fact_t *fact, unsigned int entropy_pm,
		unsigned int mamdani_pm) {
	unsigned int n;
	unsigned int e;
	long t_now_q16;
	zevo_u64_t damp_u64;
	zevo_u64_t prod_u64;
	long mod_q16;
	long lr_scale_q16 = ZEVO_Q16_ONE;
	long inh_scale_q16 = ZEVO_Q16_ONE;
	long base_lr_q16;
	long eff_lr_q16;
	long edge_drive_q16[ZEVO_SNN_NEURONS];
	long total_w_sum = 0L;
	long w_min = ZEVO_Q16_W_MAX;
	long w_max = ZEVO_Q16_W_MIN;
	unsigned int tick_spikes = 0U;
	unsigned int raster_mask = 0U;

	if (gov == (zevo_governor_t*) 0 || fact == (const zevo_nondet_fact_t*) 0) {
		return;
	}

	t_now_q16 = (long) gov->tick * ZEVO_Q16_ONE;
	damp_u64 = u64_from_u32(1000U - (clamp_pm(entropy_pm) / 3U));
	prod_u64 = u64_mul(u64_from_u32(clamp_pm(mamdani_pm)), damp_u64);
	mod_q16 = (long) u64_div(u64_mul(prod_u64, u64_from_long(ZEVO_Q16_ONE)),
			u64_from_u32(500000U)).lo;

	regime_plasticity_params(gov->state, &lr_scale_q16, &inh_scale_q16);
	base_lr_q16 = q16_mul(ZEVO_Q16_STDP_LR, lr_scale_q16);
	eff_lr_q16 = q16_mul(base_lr_q16, mod_q16);

	for (n = 0U; n < ZEVO_SNN_NEURONS; n += 1U) {
		edge_drive_q16[n] = 0L;
	}

	/* 1. Aggregate active synaptic node drive across all 256 edges */
	for (e = 0U; e < ZEVO_SNN_EDGES; e += 1U) {
		unsigned int src = gov->syn_edges[e].src_node % ZEVO_SNN_NEURONS;
		unsigned int dst = gov->syn_edges[e].dst_node % ZEVO_SNN_NEURONS;
		if (gov->neurons[src].fired != 0U) {
			long routed = q16_mul(gov->syn_weights[dst][e],
					gov->syn_edges[e].gain_q16);
			edge_drive_q16[dst] += routed >> 2;
			gov->syn_edges[e].last_pre_q16 = t_now_q16;
		}
	}

	/* 2. Leaky integrate-and-fire spiking step on synaptic nodes */
	for (n = 0U; n < ZEVO_SNN_NEURONS; n += 1U) {
		unsigned int base_pm =
				(fact->permille_activity > 250U) ?
						fact->permille_activity : 520U;
		unsigned int ext_pm = (base_pm + (n * 55U) + ((gov->tick * 37U) % 180U))
				% 1001U;
		long ext_q16 = (long) u64_div(
				u64_mul(u64_from_u32(ext_pm), u64_from_long(ZEVO_Q16_ONE)),
				u64_from_u32(1000U)).lo;

		gov->neurons[n].fired = 0U;
		gov->neurons[n].v_q16 = q16_mul(gov->neurons[n].v_q16, ZEVO_Q16_LEAK)
				+ edge_drive_q16[n] + ext_q16;

		if (gov->neurons[n].v_q16 >= ZEVO_Q16_THRESH) {
			gov->neurons[n].fired = 1U;
			gov->neurons[n].last_spike_q16 = t_now_q16;
			gov->neurons[n].v_q16 = 0L;
			gov->neurons[n].spike_total += 1U;
			tick_spikes += 1U;
			raster_mask |= (1U << n);
		}
	}

	gov->snn_spike_events += tick_spikes;
	gov->snn_last_raster = raster_mask;

	/* 3. STDP + bounded Hebbian learning across [8][256] synaptic weights */
	for (n = 0U; n < ZEVO_SNN_NEURONS; n += 1U) {
		long rsum = 0L;
		unsigned int post_fired = gov->neurons[n].fired;
		long post_t = gov->neurons[n].last_spike_q16;

		if (post_fired != 0U) {
			for (e = 0U; e < ZEVO_SNN_EDGES; e += 1U) {
				if (gov->syn_edges[e].dst_node == n) {
					gov->syn_edges[e].last_post_q16 = post_t;
				}
			}
		}

		for (e = 0U; e < ZEVO_SNN_EDGES; e += 1U) {
			unsigned int src = gov->syn_edges[e].src_node % ZEVO_SNN_NEURONS;
			unsigned int dst = gov->syn_edges[e].dst_node % ZEVO_SNN_NEURONS;
			unsigned int pre_fired = gov->neurons[src].fired;
			long pre_t = gov->neurons[src].last_spike_q16;
			long w = gov->syn_weights[n][e];
			long dw_q16 = 0L;

			if (pre_t >= 0L && post_t >= 0L
					&& (post_fired != 0U || pre_fired != 0U)) {
				long dt_q16 = post_t - pre_t;
				if (dt_q16 > 0L) {
					dw_q16 += q16_mul(eff_lr_q16, q16_stdp_decay(dt_q16)) >> 4;
				} else if (dt_q16 < 0L) {
					dw_q16 -= q16_mul(eff_lr_q16, q16_stdp_decay(-dt_q16)) >> 4;
				}
			}

			if (pre_fired != 0U && post_fired != 0U) {
				dw_q16 += eff_lr_q16 >> 4;
			} else if (post_fired != 0U && dst != n) {
				long inhib_base = q16_mul(ZEVO_Q16_LAT_INHIB,
				ZEVO_Q16_ONE >> 2);
				long inhib_dw = q16_mul(q16_mul(eff_lr_q16 >> 4, inhib_base),
						inh_scale_q16);
				dw_q16 -= inhib_dw;
			}

			w = q16_clamp_weight(w + dw_q16);
			gov->syn_weights[n][e] = w;
			rsum += w;

			if (w < w_min) {
				w_min = w;
			}
			if (w > w_max) {
				w_max = w;
			}
		}

		gov->row_sum_q16[n] = rsum;
		total_w_sum += rsum;
	}

	gov->snn_weight_sum_q16 = total_w_sum;
	gov->snn_w_min_q16 = w_min;
	gov->snn_w_max_q16 = w_max;
}

static void emit_snn_diagnostics(const zevo_governor_t *gov) {
	unsigned int i;

	if (gov == (const zevo_governor_t*) 0) {
		return;
	}

	serial_puts("[SNN_DIAG] spk=");
	serial_put_u32_hex(gov->snn_spike_events);
	serial_puts(" w_sum=");
	serial_put_u32_hex((unsigned int) gov->snn_weight_sum_q16);
	serial_puts(" w_min=");
	serial_put_u32_hex((unsigned int) gov->snn_w_min_q16);
	serial_puts(" w_max=");
	serial_put_u32_hex((unsigned int) gov->snn_w_max_q16);
	serial_puts(" raster:");
	for (i = 0U; i < ZEVO_SNN_NEURONS; i += 1U) {
		serial_puts(" n");
		serial_putc((char) ('0' + (i % 10U)));
		serial_putc('=');
		serial_put_u32_hex(gov->neurons[i].spike_total);
	}
	serial_puts(" rows[8x256]:");
	for (i = 0U; i < ZEVO_SNN_NEURONS; i += 1U) {
		serial_puts(" r");
		serial_putc((char) ('0' + (i % 10U)));
		serial_putc('=');
		serial_put_u32_hex((unsigned int) gov->row_sum_q16[i]);
	}
	serial_puts("\r\n");
}

/* ------------------------------------------------------------------------- */
/* 5. Deterministic FSM, Anti-Thrashing Guard & Tick Logging                */
/* ------------------------------------------------------------------------- */

static const char* fsm_state_name(zevo_fsm_state_t s) {
	switch (s) {
	case ZEVO_FSM_INIT:
		return "INIT";
	case ZEVO_FSM_OBSERVE:
		return "OBSERVE";
	case ZEVO_FSM_STABILIZE:
		return "STABILIZE";
	case ZEVO_FSM_ADAPT:
		return "ADAPT";
	case ZEVO_FSM_LOCKED:
		return "LOCKED";
	default:
		return "UNKNOWN";
	}
}

static zevo_fsm_state_t evaluate_fsm_target(zevo_fsm_state_t current,
		unsigned int entropy_pm, unsigned int mamdani_pm,
		unsigned int dwell_ticks, int *wants_transition) {
	zevo_fsm_state_t next_state = current;

	if (wants_transition != (int*) 0) {
		*wants_transition = 0;
	}

	switch (current) {
	case ZEVO_FSM_INIT:
		next_state = ZEVO_FSM_OBSERVE;
		if (wants_transition != (int*) 0) {
			*wants_transition = 1;
		}
		break;

	case ZEVO_FSM_OBSERVE:
		if (entropy_pm > 720U) {
			next_state = ZEVO_FSM_STABILIZE;
			if (wants_transition != (int*) 0) {
				*wants_transition = 1;
			}
		} else if (mamdani_pm >= 620U) {
			next_state = ZEVO_FSM_ADAPT;
			if (wants_transition != (int*) 0) {
				*wants_transition = 1;
			}
		}
		break;

	case ZEVO_FSM_STABILIZE:
		if (entropy_pm < 520U && mamdani_pm >= 450U) {
			next_state = ZEVO_FSM_OBSERVE;
			if (wants_transition != (int*) 0) {
				*wants_transition = 1;
			}
		}
		break;

	case ZEVO_FSM_ADAPT:
		if (entropy_pm > 720U) {
			next_state = ZEVO_FSM_STABILIZE;
			if (wants_transition != (int*) 0) {
				*wants_transition = 1;
			}
		} else if (mamdani_pm >= 700U && dwell_ticks >= ZEVO_MIN_DWELL_TICKS) {
			next_state = ZEVO_FSM_LOCKED;
			if (wants_transition != (int*) 0) {
				*wants_transition = 1;
			}
		} else if (mamdani_pm < 450U) {
			next_state = ZEVO_FSM_OBSERVE;
			if (wants_transition != (int*) 0) {
				*wants_transition = 1;
			}
		}
		break;

	case ZEVO_FSM_LOCKED:
		if (entropy_pm > 750U || mamdani_pm < 500U) {
			next_state = ZEVO_FSM_OBSERVE;
			if (wants_transition != (int*) 0) {
				*wants_transition = 1;
			}
		}
		break;

	default:
		next_state = ZEVO_FSM_INIT;
		if (wants_transition != (int*) 0) {
			*wants_transition = 1;
		}
		break;
	}

	return next_state;
}

static void apply_guarded_transition(zevo_governor_t *gov,
		zevo_fsm_state_t candidate_state, int wants_transition) {
	if (gov == (zevo_governor_t*) 0 || wants_transition == 0
			|| candidate_state == gov->state) {
		return;
	}

	if (gov->state != ZEVO_FSM_INIT && gov->dwell_ticks < ZEVO_MIN_DWELL_TICKS) {
		gov->anti_tramp_blocks += 1U;
		return;
	}

	gov->state = candidate_state;
	gov->dwell_ticks = 0U;
	gov->transition_count += 1U;

	if (candidate_state == ZEVO_FSM_LOCKED && gov->rank_level < 8U) {
		gov->rank_level += 1U;
	} else if (candidate_state == ZEVO_FSM_STABILIZE && gov->rank_level > 1U) {
		gov->rank_level -= 1U;
	}
}

static void emit_tick_log(const zevo_governor_t *gov) {
	if (gov == (const zevo_governor_t*) 0) {
		return;
	}

	serial_puts("[ZEVO] tick=");
	serial_put_u32_hex(gov->tick);
	serial_puts(" state=");
	serial_puts(fsm_state_name(gov->state));
	serial_puts(" H=");
	serial_put_permille(gov->last_entropy_pm);
	serial_puts(" M=");
	serial_put_permille(gov->last_mamdani_pm);
	serial_puts(" spk=");
	serial_put_u32_hex(gov->snn_spike_events);
	serial_puts(" rst=");
	serial_put_u8_hex(gov->snn_last_raster);
	serial_puts(" w_sum=");
	serial_put_u32_hex((unsigned int) gov->snn_weight_sum_q16);
	serial_puts(" rank=");
	serial_putc((char) ('0' + (gov->rank_level % 10U)));
	serial_puts(" tr=");
	serial_put_u32_hex(gov->transition_count);
	serial_puts(" blk=");
	serial_put_u32_hex(gov->anti_tramp_blocks);
	serial_puts("\r\n");
}

static void step_governor(zevo_governor_t *gov, const zevo_simd_caps_t *caps) {
	zevo_nondet_fact_t fact;
	unsigned int weighted_pm;
	unsigned int bin_idx;
	unsigned int entropy_pm;
	unsigned int mamdani_pm;
	zevo_fsm_state_t next_state;
	int wants_transition = 0;
	unsigned int i;

	if (gov == (zevo_governor_t*) 0) {
		return;
	}

	gov->tick += 1U;
	gov->dwell_ticks += 1U;

	sample_facts(&fact);

	for (i = 0U; i < ZEVO_VEC_LANES; i += 1U) {
		g_vec_a[i] = (int) (fact.permille_activity + i);
		g_vec_b[i] = (int) (gov->rank_level + (i & 3U));
	}
	vec8_mul2_int32(g_vec_a, g_vec_b, g_vec_out,
			(caps != (const zevo_simd_caps_t*) 0) ? caps->has_avx2 : 0U);
	gov->vec_acc ^= (unsigned int) g_vec_out[gov->tick & 7U];

	weighted_pm = (fact.permille_activity * 6U) + (fact.permille_jitter * 4U);
	if (weighted_pm > 10000U) {
		weighted_pm = 10000U;
	}
	weighted_pm = (weighted_pm + ((gov->tick * 1337U) % 10000U)) % 10001U;

	bin_idx = (weighted_pm * ZEVO_ENTROPY_BINS) / 10001U;
	if (bin_idx >= ZEVO_ENTROPY_BINS) {
		bin_idx = ZEVO_ENTROPY_BINS - 1U;
	}
	gov->hist_bins[bin_idx] += 1U;
	gov->hist_total += 1U;

	entropy_pm = compute_entropy_pm(gov->hist_bins, gov->hist_total,
	ZEVO_ENTROPY_BINS);
	mamdani_pm = eval_mamdani_pm(fact.permille_activity, entropy_pm);

	step_snn_stdp_hebbian(gov, &fact, entropy_pm, mamdani_pm);

	gov->last_entropy_pm = entropy_pm;
	gov->last_mamdani_pm = mamdani_pm;

	next_state = evaluate_fsm_target(gov->state, entropy_pm, mamdani_pm,
			gov->dwell_ticks, &wants_transition);
	apply_guarded_transition(gov, next_state, wants_transition);

	emit_tick_log(gov);
}

/* ------------------------------------------------------------------------- */
/* 6. Stage 04 Entry, .bss Zeroing & Kernel Main Body                       */
/* ------------------------------------------------------------------------- */

__attribute__((section(".kmain_entry"), naked, used)) void kmain(void) {
	__asm__ __volatile__ (
			".code64\n\t"
			"    cld\n\t"
			"    movq   %%cr0, %%rax\n\t"
			"    andq   $0xFFFFFFFFFFFFFFF3, %%rax\n\t"
			"    orq    $0x00000002, %%rax\n\t"
			"    movq   %%rax, %%cr0\n\t"
			"    movq   %%cr4, %%rax\n\t"
			"    orq    $0x00040600, %%rax\n\t"
			"    movq   %%rax, %%cr4\n\t"
			"    movl   $1, %%eax\n\t"
			"    xorl   %%ecx, %%ecx\n\t"
			"    cpuid\n\t"
			"    andl   $0x18000000, %%ecx\n\t"
			"    cmpl   $0x18000000, %%ecx\n\t"
			"    jne    .L_s04_skip_xcr0\n\t"
			"    xorl   %%ecx, %%ecx\n\t"
			"    xgetbv\n\t"
			"    orl    $0x00000006, %%eax\n\t"
			"    xsetbv\n\t"
			".L_s04_skip_xcr0:\n\t"
			"    leaq   __stage04_bss_start(%%rip), %%rdi\n\t"
			"    leaq   __stage04_bss_end(%%rip), %%rcx\n\t"
			"    subq   %%rdi, %%rcx\n\t"
			"    jbe    .L_s04_bss_done\n\t"
			"    xorl   %%eax, %%eax\n\t"
			"    rep    stosb\n\t"
			".L_s04_bss_done:\n\t"
			"    jmp    kmain_body\n\t"
			:
			:
			: "memory", "cc", "rax", "rbx", "rcx", "rdx", "rdi"
	);
}

__attribute__((used)) static void kmain_body(void) {
	unsigned int bss_dirty = 0U;
	unsigned int i;

	for (i = 0U; i < (unsigned int) sizeof(g_bss_probe); i += 1U) {
		if (g_bss_probe[i] != 0U) {
			bss_dirty = 1U;
		}
		g_bss_probe[i] = (unsigned char) (0xA0U + i);
	}

	probe_simd_caps(&g_simd_caps);

	g_gov.state = ZEVO_FSM_INIT;
	g_gov.rank_level = 2U;
	init_snn_plasticity(&g_gov);

	write_mmio_u8(ZEVO_STATUS_ADDR, (unsigned char) 'K');
	write_vga_cell(16U, (unsigned short) 0x2F4BU); /* 'K' */
	write_vga_cell(17U, (unsigned short) 0x2F36U); /* '6' */
	write_vga_cell(18U,
			(bss_dirty == 0U) ?
					(unsigned short) 0x2F42U : (unsigned short) 0x4F42U); /* 'B' */

	serial_puts("KMAIN_64 ");
	serial_puts((bss_dirty == 0U) ? "BSS_OK" : "BSS_DIRTY");
	serial_puts(" AVX=");
	serial_putc(g_simd_caps.has_avx ? '1' : '0');
	serial_puts(" AVX2=");
	serial_putc(g_simd_caps.has_avx2 ? '1' : '0');
	serial_puts(" AVX512=");
	serial_putc(g_simd_caps.has_avx512f ? '1' : '0');
	serial_puts("\r\n");

	for (i = 0U; i < ZEVO_MAX_TICKS; i += 1U) {
		step_governor(&g_gov, &g_simd_caps);
	}

	emit_snn_diagnostics(&g_gov);

	serial_puts("KMAIN_64 HALT\r\n");
	for (;;) {
		__asm__ __volatile__ ("cli\n\thlt" : : : "memory");
	}
}
