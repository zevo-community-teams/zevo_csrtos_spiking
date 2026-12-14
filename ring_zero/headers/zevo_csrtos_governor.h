/* ========================================================================= */
/* @file zevo_csrtos_governor.h                                                     */
/* @brief Freestanding C90 Governor, Entropy, Mamdani & [8][256] SNN API    */
/* @standard ANSI C89/90                                                     */
/* ========================================================================= */

#ifndef ZEVO_CSRTOS_GOVERNOR_H
#define ZEVO_CSRTOS_GOVERNOR_H

#define COM1_THR             ((unsigned short)0x03F8U)
#define COM1_LSR             ((unsigned short)0x03FDU)
#define COM1_SCR             ((unsigned short)0x03FFU)
#define VGA_TEXT_BASE        ((volatile unsigned short *)0x000B8000UL)

#define ZEVO_MAX_TICKS        16U
#define ZEVO_MIN_DWELL_TICKS   3U
#define ZEVO_ENTROPY_BINS      8U
#define ZEVO_VEC_LANES         8U
#define ZEVO_SNN_NEURONS       8U
#define ZEVO_SNN_NODES         8U
#define ZEVO_SNN_EDGES       256U

#define ZEVO_Q16_ONE           65536L
#define ZEVO_Q16_LEAK          61603L
#define ZEVO_Q16_THRESH        65536L
#define ZEVO_Q16_W_MIN       (-65536L)
#define ZEVO_Q16_W_MAX         65536L
#define ZEVO_Q16_STDP_LR        4096L
#define ZEVO_Q16_LAT_INHIB     16384L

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
	unsigned int permille_activity;
	unsigned int permille_jitter;
} zevo_nondet_fact_t;

typedef struct {
	unsigned int low;
	unsigned int med;
	unsigned int high;
} zevo_fuzzy_set_t;

typedef struct {
	long v_q16;
	long last_spike_q16;
	unsigned int fired;
	unsigned int spike_total;
} zevo_snn_neuron_t;

typedef struct {
	unsigned int src_node;
	unsigned int dst_node;
	long gain_q16;
	long last_pre_q16;
	long last_post_q16;
} zevo_synaptic_edge_t;

typedef struct {
	zevo_fsm_state_t state;
	unsigned int tick;
	unsigned int dwell_ticks;
	unsigned int rank_level;
	unsigned int last_entropy_pm;
	unsigned int last_mamdani_pm;
	unsigned int transition_count;
	unsigned int anti_tramp_blocks;
	unsigned int hist_bins[ZEVO_ENTROPY_BINS];
	unsigned int hist_total;
	unsigned int vec_acc;
	unsigned int snn_spike_events;
	unsigned int snn_last_raster;
	long snn_weight_sum_q16;
	long snn_w_min_q16;
	long snn_w_max_q16;
	long row_sum_q16[ZEVO_SNN_NEURONS];
	zevo_snn_neuron_t neurons[ZEVO_SNN_NEURONS];
	zevo_synaptic_edge_t syn_edges[ZEVO_SNN_EDGES];
	long syn_weights[ZEVO_SNN_NEURONS][ZEVO_SNN_EDGES];
} zevo_governor_t;

void kmain(void);

#endif /* ZEVO_CSRTOS_GOVERNOR_H */
