/* src/kmain.c — Strict C90 freestanding 64-bit kernel entry & unpaused HW scanner
 * Anchored on Stage 04 CR0/CR4/XCR0 SIMD setup, .bss zeroing, AVX/AVX2 kernel,
 * fixed-point Shannon entropy, Mamdani fuzzy inference, deterministic FSM &
 * anti-thrashing guard, and regime-tuned [8][256] SNN + STDP + Hebbian learning.
 */

#define COM1_THR               ((unsigned short) 0x03F8U)
#define COM1_LSR               ((unsigned short) 0x03FDU)
#define COM1_SCR               ((unsigned short) 0x03FFU)
#define COM1_TX_POLL_LIMIT     (65536U)

#define CMOS_ADDR_PORT         ((unsigned short) 0x0070U)
#define CMOS_DATA_PORT         ((unsigned short) 0x0071U)
#define CMOS_NMI_DISABLE_BIT   ((unsigned char) 0x80U)
#define CMOS_UIP_POLL_LIMIT    (65536U)

#define VGA_TEXT_BASE          ((volatile unsigned short *) 0x000B8000UL)
#define VGA_COLS               (80U)
#define VGA_ROWS               (25U)
#define VGA_RTC_COL_START      (57U)
#define VGA_TICKS_COL_START    (54U)
#define VGA_SPIN_COL           (78U)

#define VGA_ATTR_BANNER        (0x1FU) /* Bright white on blue */
#define VGA_ATTR_STATUS        (0x2FU) /* Bright white on green */
#define VGA_ATTR_CPU_BAR       (0x30U) /* Black on cyan */
#define VGA_ATTR_GOV_BAR       (0x70U) /* Black on light gray */
#define VGA_ATTR_DEV_HI        (0x0EU) /* Yellow on black (GPU / NVMe / NET / USB) */
#define VGA_ATTR_DEV_BRG       (0x0BU) /* Light cyan on black (Bridges) */
#define VGA_ATTR_DEV_NORM      (0x07U) /* Light gray on black */
#define VGA_ATTR_DIM           (0x08U) /* Dark gray on black */

#define BOOT_DRIVE_ADDR        (0x00000500UL)
#define BOOT_STAGE_STATUS_ADDR (0x00000501UL)

#define PCI_CONFIG_ADDR_PORT   ((unsigned short) 0x0CF8U)
#define PCI_CONFIG_DATA_PORT   ((unsigned short) 0x0CFCU)
#define PCI_ENABLE_BIT         (0x80000000U)
#define PCI_NO_DEVICE_16       (0xFFFFU)
#define PCI_NO_DEVICE_32       (0xFFFFFFFFU)
#define PCI_STATUS_CAP_LIST    (0x0010U)
#define PCI_CAP_WALK_LIMIT     (32U)
#define PCI_MAX_BUS_DEPTH      (8U)
#define PCI_FIRST_DEV_ROW      (4U)
#define PCI_MAX_VGA_ROWS       (20U)
#define VGA_GOV_ROW            (24U)

#define ZEVO_WARMUP_TICKS      (16U)
#define ZEVO_MIN_DWELL_TICKS   (3U)
#define ZEVO_ENTROPY_BINS      (8U)
#define ZEVO_VEC_LANES         (8U)
#define ZEVO_SNN_NEURONS       (8U)
#define ZEVO_SNN_NODES         (8U)
#define ZEVO_SNN_EDGES         (256U)  /* 2^8 = 256 synaptic edge lanes */

/* Q16.16 fixed-point constants (strict C90 long / unsigned long) */
#define ZEVO_Q16_ONE           (65536L)
#define ZEVO_Q16_LEAK          (61603L)  /* ~0.94 in Q16.16 */
#define ZEVO_Q16_THRESH        (65536L)  /* 1.00 in Q16.16 */
#define ZEVO_Q16_W_MIN         (-65536L) /* -1.00 in Q16.16 */
#define ZEVO_Q16_W_MAX         (65536L)  /* +1.00 in Q16.16 */
#define ZEVO_Q16_STDP_LR       (4096L)   /* ~0.0625 in Q16.16 */
#define ZEVO_Q16_LAT_INHIB     (16384L)  /* 0.25 in Q16.16 */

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

struct zevo_rtc_time {
	unsigned int year;
	unsigned int month;
	unsigned int day;
	unsigned int hour;
	unsigned int minute;
	unsigned int second;
};

/* .bss-resident state zeroed at Stage 04 entry */
static zevo_governor_t g_gov;
static zevo_simd_caps_t g_simd_caps;
static unsigned char g_bss_probe[16];
static unsigned char g_pci_visited_bus[256];
static unsigned int g_vga_dev_row;
static unsigned int g_pci_found_total;
static unsigned int g_rtc_ticks;
static unsigned int g_bss_dirty;

__attribute__((aligned(32))) static int g_vec_a[ZEVO_VEC_LANES];
__attribute__((aligned(32))) static int g_vec_b[ZEVO_VEC_LANES];
__attribute__((aligned(32))) static int g_vec_out[ZEVO_VEC_LANES];

extern void kmain(unsigned long boot_drive);
static void kmain_body(unsigned long boot_drive);

/* ------------------------------------------------------------------------- */
/* Stage 04 Entry, CR0/CR4/XCR0 Setup & .bss Zeroing (Preserves RDI arg)     */
/* ------------------------------------------------------------------------- */

__attribute__((section(".kmain_entry"), naked, used))
void kmain(unsigned long boot_drive) {
	(void) boot_drive;
	__asm__ __volatile__ (
			".code64\n\t"
			"    cld\n\t"
			/* Preserve System V AMD64 arg0 (boot_drive in RDI) across stosb */
			"    movq   %%rdi, %%r8\n\t"
			/* Clear CR0.EM (bit 2) and CR0.TS (bit 3), set CR0.MP (bit 1) */
			"    movq   %%cr0, %%rax\n\t"
			"    andq   $0xFFFFFFFFFFFFFFF3, %%rax\n\t"
			"    orq    $0x00000002, %%rax\n\t"
			"    movq   %%rax, %%cr0\n\t"
			/* Enable CR4.OSFXSR (bit 9), CR4.OSXMMEXACT (bit 10), CR4.OSXSAVE (bit 18) */
			"    movq   %%cr4, %%rax\n\t"
			"    orq    $0x00040600, %%rax\n\t"
			"    movq   %%rax, %%cr4\n\t"
			/* If CPUID.01H:ECX[28:27] == 11b (OSXSAVE + AVX), enable XCR0[2:1] (YMM+XMM) */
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
			/* Zero [__stage04_bss_start, __stage04_bss_end) */
			"    leaq   __stage04_bss_start(%%rip), %%rdi\n\t"
			"    leaq   __stage04_bss_end(%%rip), %%rcx\n\t"
			"    subq   %%rdi, %%rcx\n\t"
			"    jbe    .L_s04_bss_done\n\t"
			"    xorl   %%eax, %%eax\n\t"
			"    rep    stosb\n\t"
			".L_s04_bss_done:\n\t"
			"    movq   %%r8, %%rdi\n\t"
			"    jmp    kmain_body\n\t"
			:
			:
			: "memory", "cc", "rax", "rcx", "rdx", "rdi", "r8"
	);
}

/* ------------------------------------------------------------------------- */
/* Pure ANSI C89/90 64-Bit Fixed-Point Arithmetic                            */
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
/* Low-Level Port I/O, MMIO, TSC, CPUID & XCR0 Helpers                       */
/* ------------------------------------------------------------------------- */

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

static void io_outl(unsigned short port, unsigned int val) {
	__asm__ __volatile__ (
			"outl %0, %1"
			:
			: "a" (val), "Nd" (port)
			: "memory"
	);
}

static unsigned int io_inl(unsigned short port) {
	unsigned int ret;

	__asm__ __volatile__ (
			"inl %1, %0"
			: "=a" (ret)
			: "Nd" (port)
			: "memory"
	);
	return ret;
}

static void mem_write_u8(unsigned long addr, unsigned char val) {
	__asm__ __volatile__ (
			"movb %b1, (%0)"
			:
			: "r" (addr), "q" (val)
			: "memory"
	);
}

static unsigned char mem_read_u8(unsigned long addr) {
	unsigned char val;

	__asm__ __volatile__ (
			"movb (%1), %0"
			: "=q" (val)
			: "r" (addr)
			: "memory"
	);
	return val;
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

static void cpu_cpuid(unsigned int leaf, unsigned int *eax, unsigned int *ebx,
		unsigned int *ecx, unsigned int *edx) {
	unsigned int a;
	unsigned int b;
	unsigned int c;
	unsigned int d;

	__asm__ __volatile__ (
			"cpuid"
			: "=a" (a), "=b" (b), "=c" (c), "=d" (d)
			: "a" (leaf), "c" (0U)
			: "memory"
	);
	if (eax != 0) {
		*eax = a;
	}
	if (ebx != 0) {
		*ebx = b;
	}
	if (ecx != 0) {
		*ecx = c;
	}
	if (edx != 0) {
		*edx = d;
	}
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

	if (caps == 0) {
		return;
	}

	caps->has_osxsave = 0U;
	caps->has_avx = 0U;
	caps->has_avx2 = 0U;
	caps->has_avx512f = 0U;
	caps->ymm_enabled = 0U;

	cpu_cpuid(0U, &max_leaf, 0, 0, 0);
	if (max_leaf >= 1U) {
		cpu_cpuid(1U, &eax, &ebx, &ecx, &edx);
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
		cpu_cpuid(7U, &eax, &ebx, &ecx, &edx);
		caps->has_avx2 = ((ebx & (1U << 5)) != 0U) ? 1U : 0U;
		caps->has_avx512f = ((ebx & (1U << 16)) != 0U) ? 1U : 0U;
	}
}

/* ------------------------------------------------------------------------- */
/* Bounded Serial Telemetry Helpers                                          */
/* ------------------------------------------------------------------------- */

static void serial_putc(char c) {
	unsigned int spin = 0U;

	while (spin < COM1_TX_POLL_LIMIT) {
		if ((io_inb(COM1_LSR) & (unsigned char) 0x20U) != 0U) {
			io_outb(COM1_THR, (unsigned char) c);
			return;
		}
		spin += 1U;
	}
}

static void serial_puts(const char *s) {
	unsigned int i = 0U;

	if (s == 0) {
		return;
	}
	while (s[i] != '\0') {
		serial_putc(s[i]);
		i += 1U;
	}
}

static void serial_put_hex_nibble(unsigned int nib) {
	static const char hex_tab[] = "0123456789ABCDEF";
	serial_putc(hex_tab[nib & 0xFU]);
}

static void serial_put_hex8(unsigned int val) {
	serial_puts("0x");
	serial_put_hex_nibble(val >> 4);
	serial_put_hex_nibble(val);
}

static void serial_put_hex16(unsigned int val) {
	serial_puts("0x");
	serial_put_hex_nibble(val >> 12);
	serial_put_hex_nibble(val >> 8);
	serial_put_hex_nibble(val >> 4);
	serial_put_hex_nibble(val);
}

static void serial_put_hex32(unsigned int val) {
	unsigned int i;
	serial_puts("0x");
	for (i = 0U; i < 8U; i += 1U) {
		serial_put_hex_nibble(val >> ((7U - i) * 4U));
	}
}

static void serial_put_hex64(unsigned long val) {
	unsigned int i;
	serial_puts("0x");
	for (i = 0U; i < 16U; i += 1U) {
		serial_put_hex_nibble((unsigned int) (val >> ((15U - i) * 4U)));
	}
}

static void serial_put_uint(unsigned int val) {
	char buf[12];
	unsigned int pos = 0U;

	if (val == 0U) {
		serial_putc('0');
		return;
	}
	while (val > 0U && pos < 11U) {
		buf[pos] = (char) ('0' + (val % 10U));
		val /= 10U;
		pos += 1U;
	}
	while (pos > 0U) {
		pos -= 1U;
		serial_putc(buf[pos]);
	}
}

static void serial_put_dec2(unsigned int val) {
	serial_putc((char) ('0' + ((val / 10U) % 10U)));
	serial_putc((char) ('0' + (val % 10U)));
}

static void serial_put_permille(unsigned int pm) {
	unsigned int whole;
	unsigned int frac;

	if (pm > 1000U) {
		pm = 1000U;
	}
	whole = pm / 1000U;
	frac = (pm % 1000U) / 10U;
	serial_putc((char) ('0' + (whole % 10U)));
	serial_putc('.');
	serial_putc((char) ('0' + ((frac / 10U) % 10U)));
	serial_putc((char) ('0' + (frac % 10U)));
}

static void serial_emit_rtc_line(const char *tag,
		const struct zevo_rtc_time *rtc) {
	if (tag == 0 || rtc == 0) {
		return;
	}
	serial_puts(tag);
	serial_put_uint(rtc->year);
	serial_putc('-');
	serial_put_dec2(rtc->month);
	serial_putc('-');
	serial_put_dec2(rtc->day);
	serial_putc(' ');
	serial_put_dec2(rtc->hour);
	serial_putc(':');
	serial_put_dec2(rtc->minute);
	serial_putc(':');
	serial_put_dec2(rtc->second);
	serial_puts("\r\n");
}

/* ------------------------------------------------------------------------- */
/* AVX2 256-bit Vector Doubling Product Kernel (with Scalar Fallback)        */
/* Computes out[i] = (a[i] * b[i]) * 2 for 8 x int32 lanes.                */
/* ------------------------------------------------------------------------- */

static void vec8_mul2_int32(const int *a, const int *b, int *out,
		unsigned int use_avx2) {
	unsigned int i;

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
/* Integer Fixed-Point Shannon Entropy (Permille [0..1000])                  */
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

	/* H = (1 / total) * sum(c_i * (log2(total) - log2(c_i))) in Q16.16 */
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

/* ------------------------------------------------------------------------- */
/* Non-Deterministic Facts & Deterministic Mamdani Inference                 */
/* ------------------------------------------------------------------------- */

static void sample_facts(zevo_nondet_fact_t *out) {
	unsigned long t0 = read_tsc();
	unsigned char lsr0 = io_inb(COM1_LSR);
	unsigned long t1 = read_tsc();
	unsigned char scr_prev = io_inb(COM1_SCR);
	unsigned long t2;
	unsigned long d_jit = (t1 >= t0) ? (t1 - t0) : 0UL;
	unsigned long d_bus;
	unsigned int act_raw;

	io_outb(COM1_SCR, (unsigned char) ((t1 ^ (unsigned long) lsr0) & 0xFFUL));
	t2 = read_tsc();
	io_outb(COM1_SCR, scr_prev);

	d_bus = (t2 >= t1) ? (t2 - t1) : 0UL;

	/* Bound raw cycle deltas under KVM VM-exit overhead before scaling */
	out->raw_jitter = (unsigned int) ((d_jit > 0xFFFFUL) ? 0xFFFFUL : d_jit);
	out->raw_bus_delta = (unsigned int) ((d_bus > 0xFFFFUL) ? 0xFFFFUL : d_bus);

	out->permille_jitter = clamp_pm((out->raw_jitter * 1000U) / 256U);
	act_raw = ((out->raw_bus_delta * 700U) / 512U)
			+ ((((unsigned int) lsr0 ^ (unsigned int) scr_prev) & 0x0FU) * 20U);
	out->permille_activity = clamp_pm(act_raw);
}

static void fuzzify_pm(unsigned int x, zevo_fuzzy_set_t *out) {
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

/* Deterministic Mamdani rules:
 * - R1: LOW act & LOW ent  -> 200
 * - R2: MED act | MED ent  -> 550
 * - R3: HIGH act & LOW ent -> 850
 * - R4: HIGH ent           -> 350
 */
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
/* Deterministic FSM + Anti-Thrashing Guard                                  */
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

/* ------------------------------------------------------------------------- */
/* Fixed-Point [8][256] SNN Spiking, STDP, Hebbian & Regime Plasticity       */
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

	/* Anchored on current FSM regime after transition evaluation */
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
	serial_put_hex32(gov->snn_spike_events);
	serial_puts(" w_sum=");
	serial_put_hex32((unsigned int) gov->snn_weight_sum_q16);
	serial_puts(" w_min=");
	serial_put_hex32((unsigned int) gov->snn_w_min_q16);
	serial_puts(" w_max=");
	serial_put_hex32((unsigned int) gov->snn_w_max_q16);
	serial_puts(" raster:");
	for (i = 0U; i < ZEVO_SNN_NEURONS; i += 1U) {
		serial_puts(" n");
		serial_putc((char) ('0' + (i % 10U)));
		serial_putc('=');
		serial_put_hex32(gov->neurons[i].spike_total);
	}
	serial_puts(" rows[8x256]:");
	for (i = 0U; i < ZEVO_SNN_NEURONS; i += 1U) {
		serial_puts(" r");
		serial_putc((char) ('0' + (i % 10U)));
		serial_putc('=');
		serial_put_hex32((unsigned int) gov->row_sum_q16[i]);
	}
	serial_puts("\r\n");
}

static void step_governor(zevo_governor_t *gov, const zevo_simd_caps_t *caps,
		int emit_serial) {
	zevo_nondet_fact_t fact;
	unsigned int weighted_pm;
	unsigned int bin_idx;
	unsigned int entropy_pm;
	unsigned int mamdani_pm;
	zevo_fsm_state_t next_state;
	int wants_transition = 0;
	unsigned int i;

	gov->tick += 1U;
	gov->dwell_ticks += 1U;

	sample_facts(&fact);

	for (i = 0U; i < ZEVO_VEC_LANES; i += 1U) {
		g_vec_a[i] = (int) (fact.permille_activity + i);
		g_vec_b[i] = (int) (gov->rank_level + (i & 3U));
	}
	vec8_mul2_int32(g_vec_a, g_vec_b, g_vec_out, caps->has_avx2);
	gov->vec_acc ^= (unsigned int) g_vec_out[gov->tick & 7U];

	/* Map [0..10000] weighted permille signal + deterministic tick spread
	 * to [0..ZEVO_ENTROPY_BINS - 1] so multi-tick runs exercise entropy bins.
	 */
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

	/* Prevent histogram count overflow during indefinite unpaused runtime */
	if (gov->hist_total >= 4096U) {
		unsigned int new_total = 0U;
		for (i = 0U; i < ZEVO_ENTROPY_BINS; i += 1U) {
			gov->hist_bins[i] >>= 1;
			new_total += gov->hist_bins[i];
		}
		gov->hist_total = new_total;
	}

	entropy_pm = compute_entropy_pm(gov->hist_bins, gov->hist_total,
	ZEVO_ENTROPY_BINS);
	mamdani_pm = eval_mamdani_pm(fact.permille_activity, entropy_pm);

	gov->last_entropy_pm = entropy_pm;
	gov->last_mamdani_pm = mamdani_pm;

	/* Anchor: evaluate and apply guarded FSM transition first */
	next_state = evaluate_fsm_target(gov->state, entropy_pm, mamdani_pm,
			gov->dwell_ticks, &wants_transition);
	apply_guarded_transition(gov, next_state, wants_transition);

	/* Step SNN + STDP + Hebbian plasticity under the active FSM regime */
	step_snn_stdp_hebbian(gov, &fact, entropy_pm, mamdani_pm);

	if (emit_serial != 0) {
		serial_puts("[ZEVO] tick=");
		serial_put_hex32(gov->tick);
		serial_puts(" state=");
		serial_puts(fsm_state_name(gov->state));
		serial_puts(" H=");
		serial_put_permille(gov->last_entropy_pm);
		serial_puts(" M=");
		serial_put_permille(gov->last_mamdani_pm);
		serial_puts(" spk=");
		serial_put_hex32(gov->snn_spike_events);
		serial_puts(" rst=");
		serial_put_hex8(gov->snn_last_raster);
		serial_puts(" w_sum=");
		serial_put_hex32((unsigned int) gov->snn_weight_sum_q16);
		serial_puts(" rank=");
		serial_putc((char) ('0' + (gov->rank_level % 10U)));
		serial_puts(" tr=");
		serial_put_hex32(gov->transition_count);
		serial_puts(" blk=");
		serial_put_hex32(gov->anti_tramp_blocks);
		serial_puts("\r\n");
	}
}

/* ------------------------------------------------------------------------- */
/* CMOS RTC Reader                                                           */
/* ------------------------------------------------------------------------- */

static unsigned char cmos_read_reg(unsigned char reg) {
	io_outb(CMOS_ADDR_PORT,
			(unsigned char) (CMOS_NMI_DISABLE_BIT | (reg & 0x7FU)));
	return io_inb(CMOS_DATA_PORT);
}

static unsigned int bcd_to_bin(unsigned char val) {
	return (unsigned int) (((val >> 4) & 0x0FU) * 10U + (val & 0x0FU));
}

static void cmos_wait_uip_clear(void) {
	unsigned int spin = 0U;

	while (spin < CMOS_UIP_POLL_LIMIT) {
		if ((cmos_read_reg((unsigned char) 0x0AU) & (unsigned char) 0x80U)
				== 0U) {
			return;
		}
		spin += 1U;
	}
}

static unsigned int cmos_read_raw_second(unsigned char *out_reg_b) {
	unsigned char sec;
	unsigned char reg_b;

	cmos_wait_uip_clear();
	sec = cmos_read_reg((unsigned char) 0x00U);
	reg_b = cmos_read_reg((unsigned char) 0x0BU);
	if (out_reg_b != 0) {
		*out_reg_b = reg_b;
	}
	if ((reg_b & (unsigned char) 0x04U) == 0U) {
		return bcd_to_bin(sec);
	}
	return (unsigned int) sec;
}

static void cmos_read_rtc(struct zevo_rtc_time *out) {
	unsigned char sec;
	unsigned char min;
	unsigned char hr;
	unsigned char day;
	unsigned char mon;
	unsigned char yr;
	unsigned char reg_b;
	unsigned int is_pm = 0U;

	if (out == 0) {
		return;
	}

	cmos_wait_uip_clear();
	sec = cmos_read_reg((unsigned char) 0x00U);
	min = cmos_read_reg((unsigned char) 0x02U);
	hr = cmos_read_reg((unsigned char) 0x04U);
	day = cmos_read_reg((unsigned char) 0x07U);
	mon = cmos_read_reg((unsigned char) 0x08U);
	yr = cmos_read_reg((unsigned char) 0x09U);
	reg_b = cmos_read_reg((unsigned char) 0x0BU);

	if ((reg_b & (unsigned char) 0x02U) == 0U) {
		is_pm = ((hr & (unsigned char) 0x80U) != 0U) ? 1U : 0U;
		hr &= (unsigned char) 0x7FU;
	}

	if ((reg_b & (unsigned char) 0x04U) == 0U) {
		out->second = bcd_to_bin(sec);
		out->minute = bcd_to_bin(min);
		out->hour = bcd_to_bin(hr);
		out->day = bcd_to_bin(day);
		out->month = bcd_to_bin(mon);
		out->year = 2000U + bcd_to_bin(yr);
	} else {
		out->second = (unsigned int) sec;
		out->minute = (unsigned int) min;
		out->hour = (unsigned int) hr;
		out->day = (unsigned int) day;
		out->month = (unsigned int) mon;
		out->year = 2000U + (unsigned int) yr;
	}

	if ((reg_b & (unsigned char) 0x02U) == 0U) {
		if (is_pm != 0U && out->hour < 12U) {
			out->hour += 12U;
		} else if (is_pm == 0U && out->hour == 12U) {
			out->hour = 0U;
		}
	}
}

static void cpu_read_brand_string(char *buf, unsigned int buf_size) {
	unsigned int max_ext = 0U;
	unsigned int regs[4];
	char raw[49];
	unsigned int leaf_idx;
	unsigned int reg_idx;
	unsigned int byte_idx;
	unsigned int out_pos = 0U;
	unsigned int start = 0U;

	if (buf == 0 || buf_size == 0U) {
		return;
	}
	buf[0] = '\0';

	cpu_cpuid(0x80000000U, &max_ext, 0, 0, 0);
	if (max_ext < 0x80000004U) {
		const char *fallback = "x86_64 Generic CPU";
		unsigned int k = 0U;
		while (fallback[k] != '\0' && (k + 1U) < buf_size) {
			buf[k] = fallback[k];
			k += 1U;
		}
		buf[k] = '\0';
		return;
	}

	for (leaf_idx = 0U; leaf_idx < 3U; leaf_idx += 1U) {
		cpu_cpuid(0x80000002U + leaf_idx, &regs[0], &regs[1], &regs[2],
				&regs[3]);
		for (reg_idx = 0U; reg_idx < 4U; reg_idx += 1U) {
			for (byte_idx = 0U; byte_idx < 4U; byte_idx += 1U) {
				char ch = (char) ((regs[reg_idx] >> (byte_idx * 8U)) & 0xFFU);
				raw[out_pos] = ch;
				out_pos += 1U;
			}
		}
	}
	raw[48] = '\0';

	while (raw[start] == ' ') {
		start += 1U;
	}

	out_pos = 0U;
	while (raw[start] != '\0' && (out_pos + 1U) < buf_size) {
		buf[out_pos] = raw[start];
		out_pos += 1U;
		start += 1U;
	}
	buf[out_pos] = '\0';
}

/* ------------------------------------------------------------------------- */
/* VGA Text Console Rendering                                                */
/* ------------------------------------------------------------------------- */

static unsigned short vga_make_cell(char ch, unsigned char attr) {
	return (((unsigned short) attr) << 8)
			| ((unsigned short) ((unsigned char) ch));
}

static void vga_clear_screen(unsigned char attr) {
	unsigned int i;
	unsigned short blank = vga_make_cell(' ', attr);

	for (i = 0U; i < (VGA_COLS * VGA_ROWS); i += 1U) {
		VGA_TEXT_BASE[i] = blank;
	}
}

static void vga_clear_row(unsigned int row, unsigned char attr) {
	unsigned int col;
	unsigned short blank;

	if (row >= VGA_ROWS) {
		return;
	}
	blank = vga_make_cell(' ', attr);
	for (col = 0U; col < VGA_COLS; col += 1U) {
		VGA_TEXT_BASE[row * VGA_COLS + col] = blank;
	}
}

static unsigned int vga_write_str(unsigned int row, unsigned int col,
		const char *s, unsigned char attr) {
	unsigned int c = col;
	unsigned int i = 0U;

	if (row >= VGA_ROWS || s == 0) {
		return c;
	}
	while (s[i] != '\0' && c < VGA_COLS) {
		VGA_TEXT_BASE[row * VGA_COLS + c] = vga_make_cell(s[i], attr);
		c += 1U;
		i += 1U;
	}
	return c;
}

static unsigned int vga_write_hex_digits(unsigned int row, unsigned int col,
		unsigned long val, unsigned int digits, unsigned char attr) {
	static const char hex_tab[] = "0123456789ABCDEF";
	unsigned int c = col;
	unsigned int i;

	if (row >= VGA_ROWS || digits == 0U || digits > 16U) {
		return c;
	}
	for (i = 0U; i < digits && c < VGA_COLS; i += 1U) {
		unsigned int shift = (digits - 1U - i) * 4U;
		unsigned int nib = (unsigned int) ((val >> shift) & 0xFUL);
		VGA_TEXT_BASE[row * VGA_COLS + c] = vga_make_cell(hex_tab[nib], attr);
		c += 1U;
	}
	return c;
}

static unsigned int vga_write_uint(unsigned int row, unsigned int col,
		unsigned int val, unsigned char attr) {
	char buf[12];
	unsigned int pos = 0U;
	unsigned int c = col;

	if (row >= VGA_ROWS) {
		return c;
	}
	if (val == 0U) {
		return vga_write_str(row, c, "0", attr);
	}
	while (val > 0U && pos < 11U) {
		buf[pos] = (char) ('0' + (val % 10U));
		val /= 10U;
		pos += 1U;
	}
	while (pos > 0U && c < VGA_COLS) {
		pos -= 1U;
		VGA_TEXT_BASE[row * VGA_COLS + c] = vga_make_cell(buf[pos], attr);
		c += 1U;
	}
	return c;
}

static unsigned int vga_write_dec2(unsigned int row, unsigned int col,
		unsigned int val, unsigned char attr) {
	unsigned int c = col;

	if (row >= VGA_ROWS) {
		return c;
	}
	if (c < VGA_COLS) {
		VGA_TEXT_BASE[row * VGA_COLS + c] = vga_make_cell(
				(char) ('0' + ((val / 10U) % 10U)), attr);
		c += 1U;
	}
	if (c < VGA_COLS) {
		VGA_TEXT_BASE[row * VGA_COLS + c] = vga_make_cell(
				(char) ('0' + (val % 10U)), attr);
		c += 1U;
	}
	return c;
}

static unsigned int vga_write_permille(unsigned int row, unsigned int col,
		unsigned int pm, unsigned char attr) {
	unsigned int whole;
	unsigned int frac;
	unsigned int c = col;

	if (pm > 1000U) {
		pm = 1000U;
	}
	whole = pm / 1000U;
	frac = (pm % 1000U) / 10U;

	c = vga_write_uint(row, c, whole % 10U, attr);
	c = vga_write_str(row, c, ".", attr);
	return vga_write_dec2(row, c, frac, attr);
}

static void vga_render_rtc_clock_inplace(const struct zevo_rtc_time *rtc) {
	unsigned int col;

	if (rtc == 0) {
		return;
	}
	col = VGA_RTC_COL_START;
	col = vga_write_str(0U, col, "RTC ", VGA_ATTR_BANNER);
	col = vga_write_uint(0U, col, rtc->year, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, "-", VGA_ATTR_BANNER);
	col = vga_write_dec2(0U, col, rtc->month, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, "-", VGA_ATTR_BANNER);
	col = vga_write_dec2(0U, col, rtc->day, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, " ", VGA_ATTR_BANNER);
	col = vga_write_dec2(0U, col, rtc->hour, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, ":", VGA_ATTR_BANNER);
	col = vga_write_dec2(0U, col, rtc->minute, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, ":", VGA_ATTR_BANNER);
	(void) vga_write_dec2(0U, col, rtc->second, VGA_ATTR_BANNER);
}

static void vga_update_live_ticks(unsigned int ticks) {
	unsigned int col = VGA_TICKS_COL_START;

	col = vga_write_str(2U, col, "LIVE TICKS:", VGA_ATTR_STATUS);
	col = vga_write_uint(2U, col, ticks, VGA_ATTR_STATUS);
	while (col < VGA_SPIN_COL) {
		VGA_TEXT_BASE[2U * VGA_COLS + col] = vga_make_cell(' ',
		VGA_ATTR_STATUS);
		col += 1U;
	}
}

static void vga_update_live_spinner(unsigned int phase_idx) {
	static const char spin_chars[] = "|/-\\";
	char ch = spin_chars[phase_idx & 0x3U];

	VGA_TEXT_BASE[2U * VGA_COLS + VGA_SPIN_COL] = vga_make_cell(ch,
	VGA_ATTR_STATUS);
}

static void vga_update_governor_bar(const zevo_governor_t *gov,
		const zevo_simd_caps_t *caps) {
	unsigned int col = 0U;

	vga_clear_row(VGA_GOV_ROW, VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " GOV:", VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, fsm_state_name(gov->state),
	VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " R:", VGA_ATTR_GOV_BAR);
	col = vga_write_uint(VGA_GOV_ROW, col, gov->rank_level, VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " H:", VGA_ATTR_GOV_BAR);
	col = vga_write_permille(VGA_GOV_ROW, col, gov->last_entropy_pm,
	VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " M:", VGA_ATTR_GOV_BAR);
	col = vga_write_permille(VGA_GOV_ROW, col, gov->last_mamdani_pm,
	VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " SPK:", VGA_ATTR_GOV_BAR);
	col = vga_write_uint(VGA_GOV_ROW, col, gov->snn_spike_events,
	VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " TR:", VGA_ATTR_GOV_BAR);
	col = vga_write_uint(VGA_GOV_ROW, col, gov->transition_count,
	VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " BLK:", VGA_ATTR_GOV_BAR);
	col = vga_write_uint(VGA_GOV_ROW, col, gov->anti_tramp_blocks,
	VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col,
			(caps->has_avx2 != 0U) ? " SIMD:AVX2" : " SIMD:SCALAR",
			VGA_ATTR_GOV_BAR);
}

static void vga_draw_banner_and_rtc(unsigned long drv,
		const struct zevo_rtc_time *rtc) {
	unsigned int col = 0U;

	vga_clear_row(0U, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, " ZEVO-CSRTOS HW SCANNER  DRV:0x",
	VGA_ATTR_BANNER);
	(void) vga_write_hex_digits(0U, col, drv, 2U, VGA_ATTR_BANNER);
	vga_render_rtc_clock_inplace(rtc);
}

static void vga_draw_cpu_bar(const char *brand) {
	unsigned int col = 0U;

	vga_clear_row(1U, VGA_ATTR_CPU_BAR);
	col = vga_write_str(1U, col, " CPU: ", VGA_ATTR_CPU_BAR);
	(void) vga_write_str(1U, col, brand, VGA_ATTR_CPU_BAR);
}

static void vga_update_status_bar(const char *phase, unsigned int count,
		unsigned int cur_bus) {
	unsigned int col = 0U;

	vga_clear_row(2U, VGA_ATTR_STATUS);
	col = vga_write_str(2U, col, " STATE:", VGA_ATTR_STATUS);
	col = vga_write_str(2U, col, phase, VGA_ATTR_STATUS);
	col = vga_write_str(2U, col, "  BUS:0x", VGA_ATTR_STATUS);
	col = vga_write_hex_digits(2U, col, (unsigned long) cur_bus, 2U,
	VGA_ATTR_STATUS);
	col = vga_write_str(2U, col, "  PCI_DEVS:", VGA_ATTR_STATUS);
	col = vga_write_uint(2U, col, count, VGA_ATTR_STATUS);
	if (col < VGA_TICKS_COL_START) {
		vga_update_live_ticks(g_rtc_ticks);
	}

	vga_clear_row(3U, VGA_ATTR_DIM);
	(void) vga_write_str(3U, 0U,
			" B:D.F  VID:DID   CLASS  BAR0/BRIDGE         CAPS",
			VGA_ATTR_DIM);
}

/* ------------------------------------------------------------------------- */
/* PCI Configuration Space Enumeration                                       */
/* ------------------------------------------------------------------------- */

static unsigned int pci_cfg_read32(unsigned char bus, unsigned char dev,
		unsigned char func, unsigned char offset) {
	unsigned int addr = PCI_ENABLE_BIT | (((unsigned int) bus & 0xFFU) << 16)
			| (((unsigned int) dev & 0x1FU) << 11)
			| (((unsigned int) func & 0x7U) << 8)
			| ((unsigned int) offset & 0xFCU);

	io_outl(PCI_CONFIG_ADDR_PORT, addr);
	return io_inl(PCI_CONFIG_DATA_PORT);
}

static const char* pci_class_label(unsigned int class_code,
		unsigned int subclass) {
	if (class_code == 0x06U && subclass == 0x00U) {
		return "HOST";
	}
	if (class_code == 0x06U && subclass == 0x04U) {
		return "P2P ";
	}
	if (class_code == 0x06U) {
		return "BRG ";
	}
	if (class_code == 0x03U) {
		return "GPU ";
	}
	if (class_code == 0x01U && subclass == 0x08U) {
		return "NVME";
	}
	if (class_code == 0x01U && subclass == 0x06U) {
		return "SATA";
	}
	if (class_code == 0x01U) {
		return "STOR";
	}
	if (class_code == 0x02U) {
		return "NET ";
	}
	if (class_code == 0x0CU && subclass == 0x03U) {
		return "USB ";
	}
	if (class_code == 0x04U) {
		return "AUD ";
	}
	return "DEV ";
}

static unsigned char pci_row_attr(unsigned int class_code,
		unsigned int subclass) {
	if (class_code == 0x03U || (class_code == 0x01U && subclass == 0x08U)
			|| class_code == 0x02U
			|| (class_code == 0x0CU && subclass == 0x03U)) {
		return VGA_ATTR_DEV_HI;
	}
	if (class_code == 0x06U) {
		return VGA_ATTR_DEV_BRG;
	}
	return VGA_ATTR_DEV_NORM;
}

static unsigned long pci_decode_bar0(unsigned char bus, unsigned char dev,
		unsigned char func, unsigned int hdr_type, char *tag_out,
		unsigned int *digits_out) {
	unsigned int bar0;
	unsigned int bar1;
	unsigned int mem_type;

	if (hdr_type != 0x00U) {
		tag_out[0] = 'B';
		tag_out[1] = 'R';
		tag_out[2] = 'G';
		tag_out[3] = '\0';
		*digits_out = 0U;
		return 0UL;
	}

	bar0 = pci_cfg_read32(bus, dev, func, (unsigned char) 0x10U);
	if (bar0 == 0U || bar0 == PCI_NO_DEVICE_32) {
		tag_out[0] = '-';
		tag_out[1] = '-';
		tag_out[2] = '-';
		tag_out[3] = '\0';
		*digits_out = 0U;
		return 0UL;
	}

	if ((bar0 & 0x1U) != 0U) {
		tag_out[0] = 'I';
		tag_out[1] = 'O';
		tag_out[2] = ':';
		tag_out[3] = '\0';
		*digits_out = 4U;
		return (unsigned long) (bar0 & 0xFFFFFFFCU);
	}

	mem_type = (bar0 >> 1) & 0x3U;
	if (mem_type == 0x2U) {
		bar1 = pci_cfg_read32(bus, dev, func, (unsigned char) 0x14U);
		tag_out[0] = 'M';
		tag_out[1] = '6';
		tag_out[2] = ':';
		tag_out[3] = '\0';
		*digits_out = 10U;
		return (((unsigned long) bar1) << 32)
				| (unsigned long) (bar0 & 0xFFFFFFF0U);
	}

	tag_out[0] = 'M';
	tag_out[1] = '3';
	tag_out[2] = ':';
	tag_out[3] = '\0';
	*digits_out = 8U;
	return (unsigned long) (bar0 & 0xFFFFFFF0U);
}

static void pci_scan_caps_summary(unsigned char bus, unsigned char dev,
		unsigned char func, char *vga_caps, unsigned int vga_cap_max,
		int log_serial) {
	unsigned int cmd_sts = pci_cfg_read32(bus, dev, func,
			(unsigned char) 0x04U);
	unsigned int status = (cmd_sts >> 16) & 0xFFFFU;
	unsigned int cap_ptr;
	unsigned int hops = 0U;
	unsigned int out_pos = 0U;

	if (vga_cap_max > 0U) {
		vga_caps[0] = '\0';
	}

	if ((status & PCI_STATUS_CAP_LIST) == 0U) {
		if (log_serial) {
			serial_puts(" CAPS=NONE");
		}
		return;
	}

	cap_ptr = pci_cfg_read32(bus, dev, func, (unsigned char) 0x34U) & 0xFCU;
	if (cap_ptr < 0x40U) {
		if (log_serial) {
			serial_puts(" CAPS=EMPTY");
		}
		return;
	}

	if (log_serial) {
		serial_puts(" CAPS=[");
	}

	while (cap_ptr >= 0x40U && hops < PCI_CAP_WALK_LIMIT) {
		unsigned int cap_dw = pci_cfg_read32(bus, dev, func,
				(unsigned char) cap_ptr);
		unsigned int cap_id = cap_dw & 0xFFU;
		unsigned int next_ptr = (cap_dw >> 8) & 0xFCU;
		const char *short_code = 0;

		if (log_serial) {
			if (hops > 0U) {
				serial_putc(',');
			}
			serial_put_hex8(cap_id);
		}

		if (cap_id == 0x05U) {
			short_code = "MSI ";
		} else if (cap_id == 0x11U) {
			short_code = "MSIX";
		} else if (cap_id == 0x10U) {
			short_code = "PCIE";
		} else if (cap_id == 0x01U) {
			short_code = "PM  ";
		}

		if (short_code != 0 && (out_pos + 4U) < vga_cap_max) {
			unsigned int k;
			if (out_pos > 0U) {
				vga_caps[out_pos] = ',';
				out_pos += 1U;
			}
			for (k = 0U;
					k < 4U && short_code[k] != ' '
							&& (out_pos + 1U) < vga_cap_max; k += 1U) {
				vga_caps[out_pos] = short_code[k];
				out_pos += 1U;
			}
			vga_caps[out_pos] = '\0';
		}

		if (next_ptr == cap_ptr) {
			break;
		}
		cap_ptr = next_ptr;
		hops += 1U;
	}

	if (log_serial) {
		serial_putc(']');
	}
}

static void vga_render_pci_device(unsigned int bus, unsigned int dev,
		unsigned int func, unsigned int vid, unsigned int did,
		unsigned int class_code, unsigned int subclass, unsigned int hdr_type,
		unsigned int sec_bus, unsigned int sub_bus, unsigned long bar0_val,
		const char *bar_tag, unsigned int bar_digits, const char *caps_str) {
	unsigned int row;
	unsigned int col = 0U;
	unsigned char attr = pci_row_attr(class_code, subclass);
	unsigned int last_dev_row = PCI_FIRST_DEV_ROW + PCI_MAX_VGA_ROWS - 1U;

	if (g_vga_dev_row > last_dev_row) {
		unsigned int r;
		for (r = PCI_FIRST_DEV_ROW; r < last_dev_row; r += 1U) {
			unsigned int c;
			for (c = 0U; c < VGA_COLS; c += 1U) {
				VGA_TEXT_BASE[r * VGA_COLS + c] =
				VGA_TEXT_BASE[(r + 1U) * VGA_COLS + c];
			}
		}
		row = last_dev_row;
		vga_clear_row(row, attr);
	} else {
		row = g_vga_dev_row;
		g_vga_dev_row += 1U;
		vga_clear_row(row, attr);
	}

	col = vga_write_str(row, col, " ", attr);
	col = vga_write_hex_digits(row, col, (unsigned long) bus, 2U, attr);
	col = vga_write_str(row, col, ":", attr);
	col = vga_write_hex_digits(row, col, (unsigned long) dev, 2U, attr);
	col = vga_write_str(row, col, ".", attr);
	col = vga_write_uint(row, col, func, attr);

	col = vga_write_str(row, col, " ", attr);
	col = vga_write_hex_digits(row, col, (unsigned long) vid, 4U, attr);
	col = vga_write_str(row, col, ":", attr);
	col = vga_write_hex_digits(row, col, (unsigned long) did, 4U, attr);

	col = vga_write_str(row, col, " ", attr);
	col = vga_write_str(row, col, pci_class_label(class_code, subclass), attr);

	col = vga_write_str(row, col, " ", attr);
	if (hdr_type == 0x01U) {
		col = vga_write_str(row, col, "B", attr);
		col = vga_write_hex_digits(row, col, (unsigned long) sec_bus, 2U, attr);
		col = vga_write_str(row, col, "-", attr);
		col = vga_write_hex_digits(row, col, (unsigned long) sub_bus, 2U, attr);
		col = vga_write_str(row, col, "        ", attr);
	} else {
		col = vga_write_str(row, col, bar_tag, attr);
		if (bar_digits > 0U) {
			col = vga_write_hex_digits(row, col, bar0_val, bar_digits, attr);
		} else {
			col = vga_write_str(row, col, "--------", attr);
		}
		while (col < 46U && col < VGA_COLS) {
			VGA_TEXT_BASE[row * VGA_COLS + col] = vga_make_cell(' ', attr);
			col += 1U;
		}
	}

	if (caps_str[0] != '\0' && col < VGA_COLS) {
		(void) vga_write_str(row, 46U, caps_str, attr);
	}
}

static void pci_walk_bus_range(unsigned char start_bus, unsigned char end_bus,
		unsigned int depth) {
	unsigned int b;

	if (depth > PCI_MAX_BUS_DEPTH
			|| (unsigned int) start_bus > (unsigned int) end_bus) {
		return;
	}

	for (b = (unsigned int) start_bus;; b += 1U) {
		unsigned int dev;

		if (b > (unsigned int) end_bus) {
			break;
		}

		if (g_pci_visited_bus[b] == (unsigned char) 0U) {
			g_pci_visited_bus[b] = (unsigned char) 1U;
			vga_update_status_bar("SCANNING", g_pci_found_total, b);

			for (dev = 0U; dev < 32U; dev += 1U) {
				unsigned int id_dw = pci_cfg_read32((unsigned char) b,
						(unsigned char) dev, (unsigned char) 0U,
						(unsigned char) 0x00U);
				unsigned int vendor_id;
				unsigned int hdr_dw;
				unsigned int func_limit = 1U;
				unsigned int func;

				if (id_dw == PCI_NO_DEVICE_32 || id_dw == 0U) {
					continue;
				}
				vendor_id = id_dw & 0xFFFFU;
				if (vendor_id == PCI_NO_DEVICE_16 || vendor_id == 0U) {
					continue;
				}

				hdr_dw = pci_cfg_read32((unsigned char) b, (unsigned char) dev,
						(unsigned char) 0U, (unsigned char) 0x0CU);
				if (((hdr_dw >> 16) & 0x80U) != 0U) {
					func_limit = 8U;
				}

				for (func = 0U; func < func_limit; func += 1U) {
					unsigned int cur_id =
							(func == 0U) ?
									id_dw :
									pci_cfg_read32((unsigned char) b,
											(unsigned char) dev,
											(unsigned char) func,
											(unsigned char) 0x00U);
					unsigned int vid;
					unsigned int did;
					unsigned int cls_dw;
					unsigned int class_code;
					unsigned int subclass;
					unsigned int fn_hdr_dw;
					unsigned int hdr_type;
					unsigned int bus_dw = 0U;
					unsigned int pri_bus = 0U;
					unsigned int sec_bus = 0U;
					unsigned int sub_bus = 0U;
					unsigned long bar0_val;
					char bar_tag[4];
					unsigned int bar_digits = 0U;
					char caps_buf[32];

					if (cur_id == PCI_NO_DEVICE_32 || cur_id == 0U) {
						continue;
					}
					vid = cur_id & 0xFFFFU;
					did = (cur_id >> 16) & 0xFFFFU;
					if (vid == PCI_NO_DEVICE_16 || vid == 0U) {
						continue;
					}

					cls_dw = pci_cfg_read32((unsigned char) b,
							(unsigned char) dev, (unsigned char) func,
							(unsigned char) 0x08U);
					class_code = (cls_dw >> 24) & 0xFFU;
					subclass = (cls_dw >> 16) & 0xFFU;

					fn_hdr_dw =
							(func == 0U) ?
									hdr_dw :
									pci_cfg_read32((unsigned char) b,
											(unsigned char) dev,
											(unsigned char) func,
											(unsigned char) 0x0CU);
					hdr_type = (fn_hdr_dw >> 16) & 0x7FU;

					if (hdr_type == 0x01U) {
						bus_dw = pci_cfg_read32((unsigned char) b,
								(unsigned char) dev, (unsigned char) func,
								(unsigned char) 0x18U);
						pri_bus = bus_dw & 0xFFU;
						sec_bus = (bus_dw >> 8) & 0xFFU;
						sub_bus = (bus_dw >> 16) & 0xFFU;
					}

					bar0_val = pci_decode_bar0((unsigned char) b,
							(unsigned char) dev, (unsigned char) func, hdr_type,
							bar_tag, &bar_digits);

					serial_puts("  PCI ");
					serial_put_hex8(b);
					serial_putc(':');
					serial_put_hex8(dev);
					serial_putc('.');
					serial_put_uint(func);
					serial_puts(" VID=");
					serial_put_hex16(vid);
					serial_puts(" DID=");
					serial_put_hex16(did);
					serial_puts(" CLASS=");
					serial_put_hex8(class_code);
					serial_puts(" SUB=");
					serial_put_hex8(subclass);
					serial_puts(" [");
					serial_puts(pci_class_label(class_code, subclass));
					serial_putc(']');

					if (hdr_type == 0x01U) {
						serial_puts(" BRG=");
						serial_put_hex8(pri_bus);
						serial_putc('/');
						serial_put_hex8(sec_bus);
						serial_putc('/');
						serial_put_hex8(sub_bus);
					} else if (bar_digits > 0U) {
						serial_puts(" BAR0=");
						serial_put_hex64(bar0_val);
					}

					pci_scan_caps_summary((unsigned char) b,
							(unsigned char) dev, (unsigned char) func, caps_buf,
							(unsigned int) sizeof(caps_buf), 1);
					serial_puts("\r\n");

					g_pci_found_total += 1U;
					vga_render_pci_device(b, dev, func, vid, did, class_code,
							subclass, hdr_type, sec_bus, sub_bus, bar0_val,
							bar_tag, bar_digits, caps_buf);
					vga_update_status_bar("SCANNING", g_pci_found_total, b);
					step_governor(&g_gov, &g_simd_caps, 0);
					vga_update_governor_bar(&g_gov, &g_simd_caps);

					if (hdr_type == 0x01U && depth < PCI_MAX_BUS_DEPTH
							&& sec_bus != 0U && sec_bus > b
							&& sec_bus <= sub_bus
							&& g_pci_visited_bus[sec_bus]
									== (unsigned char) 0U) {
						pci_walk_bus_range((unsigned char) sec_bus,
								(unsigned char) sub_bus, depth + 1U);
					}
				}
			}
		}

		if (b == 255U) {
			break;
		}
	}
}

static void zevo_dynamic_hw_scan(void) {
	unsigned int i;
	unsigned int eax = 0U;
	unsigned int ecx = 0U;
	unsigned int edx = 0U;

	for (i = 0U; i < 256U; i += 1U) {
		g_pci_visited_bus[i] = (unsigned char) 0U;
	}
	g_pci_found_total = 0U;
	g_vga_dev_row = PCI_FIRST_DEV_ROW;

	cpu_cpuid(0U, &eax, 0, 0, 0);
	if (eax >= 1U) {
		cpu_cpuid(1U, 0, 0, &ecx, &edx);
	}

	serial_puts("HW_SCAN_START CPUID_MAX=");
	serial_put_hex32(eax);
	serial_puts(" APIC=");
	serial_putc(((edx & (1U << 9)) != 0U) ? '1' : '0');
	serial_puts(" X2APIC=");
	serial_putc(((ecx & (1U << 21)) != 0U) ? '1' : '0');
	serial_puts("\r\n");

	pci_walk_bus_range((unsigned char) 0U, (unsigned char) 0U, 0U);

	vga_update_status_bar("COMPLETE", g_pci_found_total, 0U);
	serial_puts("HW_SCAN_DONE TOTAL=");
	serial_put_uint(g_pci_found_total);
	serial_puts("\r\n");
}

/* ------------------------------------------------------------------------- */
/* Kernel Main Body                                                          */
/* ------------------------------------------------------------------------- */

__attribute__((used))
static void kmain_body(unsigned long boot_drive) {
	unsigned long effective_drive = boot_drive;
	struct zevo_rtc_time rtc;
	char cpu_brand[52];
	unsigned int prev_sec;
	unsigned int cur_sec;
	unsigned int spin_count = 0U;
	unsigned int i;

	g_bss_dirty = 0U;
	for (i = 0U; i < (unsigned int) sizeof(g_bss_probe); i += 1U) {
		if (g_bss_probe[i] != 0U) {
			g_bss_dirty = 1U;
		}
		g_bss_probe[i] = (unsigned char) (0xA0U + i);
	}

	probe_simd_caps(&g_simd_caps);

	g_gov.state = ZEVO_FSM_INIT;
	g_gov.rank_level = 2U;
	init_snn_plasticity(&g_gov);

	mem_write_u8(BOOT_STAGE_STATUS_ADDR, (unsigned char) 'K');
	VGA_TEXT_BASE[16] = (unsigned short) 0x2F4BU; /* 'K' */
	VGA_TEXT_BASE[17] = (unsigned short) 0x2F36U; /* '6' */
	VGA_TEXT_BASE[18] =
			(g_bss_dirty == 0U) ?
					(unsigned short) 0x2F42U : (unsigned short) 0x4F42U; /* 'B' */

	if (effective_drive == 0UL) {
		effective_drive = (unsigned long) mem_read_u8(BOOT_DRIVE_ADDR);
	} else {
		mem_write_u8(BOOT_DRIVE_ADDR,
				(unsigned char) (effective_drive & 0xFFUL));
	}

	g_rtc_ticks = 0U;

	serial_puts("KMAIN_64 ");
	serial_puts((g_bss_dirty == 0U) ? "BSS_OK" : "BSS_DIRTY");
	serial_puts(" AVX=");
	serial_putc(g_simd_caps.has_avx ? '1' : '0');
	serial_puts(" AVX2=");
	serial_putc(g_simd_caps.has_avx2 ? '1' : '0');
	serial_puts(" AVX512=");
	serial_putc(g_simd_caps.has_avx512f ? '1' : '0');
	serial_puts("\r\n");

	cmos_read_rtc(&rtc);
	prev_sec = rtc.second;
	cpu_read_brand_string(cpu_brand, (unsigned int) sizeof(cpu_brand));

	serial_puts("CPU_BRAND=");
	serial_puts(cpu_brand);
	serial_puts("\r\n");
	serial_emit_rtc_line("CMOS_RTC=", &rtc);

	vga_clear_screen(VGA_ATTR_DEV_NORM);
	vga_draw_banner_and_rtc(effective_drive, &rtc);
	vga_draw_cpu_bar(cpu_brand);
	vga_update_status_bar("INIT", 0U, 0U);
	vga_update_governor_bar(&g_gov, &g_simd_caps);

	for (i = 0U; i < ZEVO_WARMUP_TICKS; i += 1U) {
		step_governor(&g_gov, &g_simd_caps, 1);
	}
	emit_snn_diagnostics(&g_gov);
	vga_update_governor_bar(&g_gov, &g_simd_caps);

	zevo_dynamic_hw_scan();
	emit_snn_diagnostics(&g_gov);

	for (;;) {
		spin_count += 1U;
		if ((spin_count & 0x1FFFU) == 0U) {
			vga_update_live_spinner(spin_count >> 13);
		}

		cur_sec = cmos_read_raw_second(0);
		if (cur_sec != prev_sec) {
			cmos_read_rtc(&rtc);
			prev_sec = rtc.second;
			g_rtc_ticks += 1U;
			step_governor(&g_gov, &g_simd_caps, 1);
			if ((g_rtc_ticks & 0x0FU) == 0U) {
				emit_snn_diagnostics(&g_gov);
			}
			vga_render_rtc_clock_inplace(&rtc);
			vga_update_live_ticks(g_rtc_ticks);
			vga_update_governor_bar(&g_gov, &g_simd_caps);
			serial_emit_rtc_line("CMOS_TICK ", &rtc);
		}
	}
}
