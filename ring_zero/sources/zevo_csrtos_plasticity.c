/* ========================================================================= */
/* @file zevo_csrtos_plasticity.c                                              */
/* @brief SNN Spiking, Pair-Based STDP & Bounded Hebbian Learning Core     */
/* @standard ANSI C89/90 (Freestanding / No libc)                            */
/* ========================================================================= */

#include "zevo_csrtos_plasticity.h"

#define SCPU_LEAK_DECAY        0.92f
#define SCPU_REFRACTORY_WINDOW 2.0f
#define SCPU_STDP_TAU_POS      20.0f
#define SCPU_STDP_TAU_NEG      20.0f
#define SCPU_WEIGHT_MIN       (-1.0f)
#define SCPU_WEIGHT_MAX         1.0f
#define SCPU_DEFAULT_THRESHOLD  1.0f
#define SCPU_DEFAULT_LR         0.0625f
#define SCPU_DEFAULT_INHIB      0.25f

static SCPUDynamicNode g_scpu_node_pool[SCPU_MAX_RANK];
static int g_scpu_node_pool_in_use = 0;

static float g_scpu_weight_pool[SCPU_MAX_RANK * SCPU_MAX_RANK];
static int g_scpu_weight_pool_in_use = 0;

static void scpu_zero_bytes(void *dst, size_t n) {
	unsigned char *p = (unsigned char*) dst;
	size_t i;
	if (p == NULL) {
		return;
	}
	for (i = 0; i < n; i += 1) {
		p[i] = 0U;
	}
}

static void scpu_copy_bytes(void *dst, const void *src, size_t n) {
	unsigned char *d = (unsigned char*) dst;
	const unsigned char *s = (const unsigned char*) src;
	size_t i;
	if (d == NULL || s == NULL) {
		return;
	}
	for (i = 0; i < n; i += 1) {
		d[i] = s[i];
	}
}

static SCPUDynamicNode* scpu_alloc_nodes(int count) {
	if (count <= 0 || count > SCPU_MAX_RANK || g_scpu_node_pool_in_use != 0) {
		return NULL;
	}
	g_scpu_node_pool_in_use = 1;
	scpu_zero_bytes(g_scpu_node_pool, sizeof(g_scpu_node_pool));
	return g_scpu_node_pool;
}

static void scpu_free_nodes(SCPUDynamicNode *ptr) {
	if (ptr == g_scpu_node_pool) {
		scpu_zero_bytes(g_scpu_node_pool, sizeof(g_scpu_node_pool));
		g_scpu_node_pool_in_use = 0;
	}
}

static float* scpu_alloc_weights(int count) {
	int max_edges = SCPU_MAX_RANK * SCPU_MAX_RANK;
	if (count <= 0 || count > max_edges || g_scpu_weight_pool_in_use != 0) {
		return NULL;
	}
	g_scpu_weight_pool_in_use = 1;
	scpu_zero_bytes(g_scpu_weight_pool, sizeof(g_scpu_weight_pool));
	return g_scpu_weight_pool;
}

static void scpu_free_weights(float *ptr) {
	if (ptr == g_scpu_weight_pool) {
		scpu_zero_bytes(g_scpu_weight_pool, sizeof(g_scpu_weight_pool));
		g_scpu_weight_pool_in_use = 0;
	}
}

static int scpu_clamp_rank(int rank) {
	if (rank < SCPU_MIN_RANK) {
		return SCPU_MIN_RANK;
	}
	if (rank > SCPU_MAX_RANK) {
		return SCPU_MAX_RANK;
	}
	return rank;
}

static int scpu_edge_index_valid(const SCPUModelDynamic *model, int pre_idx,
		int post_idx, int *out_idx) {
	int idx;

	if (model == NULL || out_idx == NULL) {
		return 0;
	}
	if (pre_idx < 0 || pre_idx >= model->total_nodes || post_idx < 0
			|| post_idx >= model->total_nodes) {
		return 0;
	}
	idx = (pre_idx * model->total_nodes) + post_idx;
	if (idx < 0 || idx >= model->total_edges) {
		return 0;
	}
	*out_idx = idx;
	return 1;
}

static int scpu_in_refractory(const SCPUDynamicNode *node, float now) {
	if (node == NULL || node->last_spike_time < 0.0f) {
		return 0;
	}
	return ((now - node->last_spike_time) < SCPU_REFRACTORY_WINDOW) ? 1 : 0;
}

static float scpu_clamp_weight(float w) {
	if (w > SCPU_WEIGHT_MAX) {
		return SCPU_WEIGHT_MAX;
	}
	if (w < SCPU_WEIGHT_MIN) {
		return SCPU_WEIGHT_MIN;
	}
	return w;
}

static float scpu_exp_neg_abs_dt(float abs_dt, float tau) {
	float x;

	if (abs_dt <= 0.0f) {
		return 1.0f;
	}
	if (tau <= 0.0f) {
		return 0.0f;
	}
	x = abs_dt / tau;
	return 1.0f / (1.0f + x + 0.5f * x * x);
}

static void scpu_populate_node_layout(SCPUModelDynamic *model, int start_idx) {
	int i;
	int r;

	if (model == NULL || model->nodes == NULL) {
		return;
	}

	for (i = start_idx; i < model->total_nodes; i += 1) {
		int rem = i;
		scpu_zero_bytes(&model->nodes[i], sizeof(SCPUDynamicNode));
		model->nodes[i].node_id = i;
		model->nodes[i].rank_index = model->current_rank;
		model->nodes[i].threshold = SCPU_DEFAULT_THRESHOLD;
		model->nodes[i].last_spike_time = -1.0f;

		for (r = 0; r < SCPU_MAX_RANK; r += 1) {
			if (r < model->current_rank) {
				model->nodes[i].coords[r] = rem % 2;
				rem /= 2;
			} else {
				model->nodes[i].coords[r] = 0;
			}
		}
	}
}

static void scpu_apply_stdp_pair(SCPUModelDynamic *model, int pre_idx,
		int post_idx) {
	const SCPUDynamicNode *pre;
	const SCPUDynamicNode *post;
	int edge_idx = 0;
	float dt;
	float dw = 0.0f;

	if (!scpu_edge_index_valid(model, pre_idx, post_idx, &edge_idx)) {
		return;
	}

	pre = &model->nodes[pre_idx];
	post = &model->nodes[post_idx];

	if (pre->last_spike_time < 0.0f || post->last_spike_time < 0.0f) {
		return;
	}

	dt = post->last_spike_time - pre->last_spike_time;
	if (dt > 0.0f) {
		dw = model->stdp_learning_rate
				* scpu_exp_neg_abs_dt(dt, SCPU_STDP_TAU_POS);
	} else if (dt < 0.0f) {
		dw = -model->stdp_learning_rate
				* scpu_exp_neg_abs_dt(-dt, SCPU_STDP_TAU_NEG);
	}

	model->edge_weights[edge_idx] = scpu_clamp_weight(
			model->edge_weights[edge_idx] + dw);
}

static void scpu_apply_hebbian_step(SCPUModelDynamic *model, float reward_scale) {
	int i;
	int j;
	float lr;

	if (model == NULL || model->nodes == NULL || model->edge_weights == NULL) {
		return;
	}

	lr = model->stdp_learning_rate * reward_scale;

	for (i = 0; i < model->total_nodes; i += 1) {
		for (j = 0; j < model->total_nodes; j += 1) {
			int idx = 0;
			float co_fire;
			float inhibition;
			float w;

			if (!scpu_edge_index_valid(model, i, j, &idx)) {
				continue;
			}

			co_fire =
					(model->nodes[i].fired_flag != 0
							&& model->nodes[j].fired_flag != 0) ? 1.0f : 0.0f;
			inhibition =
					(i != j && model->nodes[j].fired_flag != 0) ?
							model->lateral_inhibition_weight : 0.0f;

			w = model->edge_weights[idx];
			w = w + (lr * co_fire) - (lr * 0.25f * inhibition);
			model->edge_weights[idx] = scpu_clamp_weight(w);
		}
	}
}

void scpu_model_init(SCPUModelDynamic *model, int initial_rank) {
	int rank;
	int n_nodes;
	int n_edges;
	SCPUDynamicNode *new_nodes;
	float *new_weights;

	if (model == NULL) {
		return;
	}

	scpu_zero_bytes(model, sizeof(SCPUModelDynamic));
	rank = scpu_clamp_rank(initial_rank);
	n_nodes = rank;
	n_edges = n_nodes * n_nodes;

	new_nodes = scpu_alloc_nodes(n_nodes);
	new_weights = scpu_alloc_weights(n_edges);

	if (new_nodes == NULL || new_weights == NULL) {
		scpu_free_nodes(new_nodes);
		scpu_free_weights(new_weights);
		return;
	}

	model->current_rank = rank;
	model->total_nodes = n_nodes;
	model->total_edges = n_edges;
	model->nodes = new_nodes;
	model->edge_weights = new_weights;
	model->global_time = 0.0f;
	model->stdp_learning_rate = SCPU_DEFAULT_LR;
	model->lateral_inhibition_weight = SCPU_DEFAULT_INHIB;

	scpu_populate_node_layout(model, 0);
}

int scpu_model_resize(SCPUModelDynamic *model, int new_rank) {
	int clamped;
	int new_nodes_cnt;
	int new_edges_cnt;
	int copy_nodes;
	int i;
	int j;
	SCPUDynamicNode saved_nodes[SCPU_MAX_RANK];
	float saved_weights[SCPU_MAX_RANK * SCPU_MAX_RANK];
	int had_old_nodes = 0;
	int had_old_weights = 0;
	int old_total_nodes;
	int old_total_edges;
	SCPUDynamicNode *new_nodes;
	float *new_weights;

	if (model == NULL) {
		return -1;
	}

	clamped = scpu_clamp_rank(new_rank);
	new_nodes_cnt = clamped;
	new_edges_cnt = new_nodes_cnt * new_nodes_cnt;
	old_total_nodes = model->total_nodes;
	old_total_edges = model->total_edges;

	copy_nodes =
			(old_total_nodes < new_nodes_cnt) ? old_total_nodes : new_nodes_cnt;

	if (model->nodes != NULL
			&& old_total_nodes > 0 && old_total_nodes <= SCPU_MAX_RANK) {
		scpu_copy_bytes(saved_nodes, model->nodes,
				(size_t) old_total_nodes * sizeof(SCPUDynamicNode));
		had_old_nodes = 1;
	}
	if (model->edge_weights != NULL && old_total_edges > 0
			&& old_total_edges <= (SCPU_MAX_RANK * SCPU_MAX_RANK)) {
		scpu_copy_bytes(saved_weights, model->edge_weights,
				(size_t) old_total_edges * sizeof(float));
		had_old_weights = 1;
	}

	scpu_free_nodes(model->nodes);
	scpu_free_weights(model->edge_weights);

	new_nodes = scpu_alloc_nodes(new_nodes_cnt);
	new_weights = scpu_alloc_weights(new_edges_cnt);
	if (new_nodes == NULL || new_weights == NULL) {
		scpu_free_nodes(new_nodes);
		scpu_free_weights(new_weights);
		model->nodes = NULL;
		model->edge_weights = NULL;
		model->total_nodes = 0;
		model->total_edges = 0;
		return -1;
	}

	if (had_old_nodes != 0 && copy_nodes > 0) {
		scpu_copy_bytes(new_nodes, saved_nodes,
				(size_t) copy_nodes * sizeof(SCPUDynamicNode));
	}

	if (had_old_weights != 0 && old_total_nodes > 0 && copy_nodes > 0) {
		for (i = 0; i < copy_nodes; i += 1) {
			for (j = 0; j < copy_nodes; j += 1) {
				int old_idx = (i * old_total_nodes) + j;
				int new_idx = (i * new_nodes_cnt) + j;
				if (old_idx >= 0 && old_idx < old_total_edges && new_idx >= 0
						&& new_idx < new_edges_cnt) {
					new_weights[new_idx] = scpu_clamp_weight(
							saved_weights[old_idx]);
				}
			}
		}
	}

	model->current_rank = clamped;
	model->total_nodes = new_nodes_cnt;
	model->total_edges = new_edges_cnt;
	model->nodes = new_nodes;
	model->edge_weights = new_weights;

	if (new_nodes_cnt > copy_nodes) {
		scpu_populate_node_layout(model, copy_nodes);
	}
	for (i = 0; i < new_nodes_cnt; i += 1) {
		model->nodes[i].rank_index = clamped;
	}

	return 0;
}

void scpu_vector_multiply_avx(const SPUVector8 *a, const SPUVector8 *b,
		SPUVector8 *result) {
	int i;

	if (a == NULL || b == NULL || result == NULL) {
		return;
	}

	for (i = 0; i < SCPU_LATENT_DIM; i += 1) {
		result->elements[i] = a->elements[i] * b->elements[i];
	}
}

void scpu_model_step(SCPUModelDynamic *model, const SPUVector8 *input) {
	scpu_snn_stdp_hebbian_tick(model, input, 1.0f, 500.0f);
}

void scpu_model_inject_prompt_embedding(SCPUModelDynamic *model,
		const unsigned char *prompt, size_t len) {
	size_t idx;
	int n;

	if (model == NULL || model->nodes == NULL || model->total_nodes <= 0
			|| prompt == NULL || len == 0) {
		return;
	}

	for (n = 0; n < model->total_nodes; n += 1) {
		float acc = 0.0f;
		size_t count = 0;
		for (idx = (size_t) n; idx < len; idx += (size_t) model->total_nodes) {
			float byte_val = (float) prompt[idx];
			acc += (byte_val / 255.0f) - 0.5f;
			count += 1;
		}
		if (count > 0) {
			model->nodes[n].membrane_potential += acc / (float) count;
		}
	}
}

void scpu_model_extract_context(const SCPUModelDynamic *model,
		float *context_out) {
	int d;
	int n;

	if (context_out == NULL) {
		return;
	}

	for (d = 0; d < SCPU_LATENT_DIM; d += 1) {
		context_out[d] = 0.0f;
	}

	if (model == NULL || model->nodes == NULL || model->total_nodes <= 0) {
		return;
	}

	for (n = 0; n < model->total_nodes; n += 1) {
		int lane = n % SCPU_LATENT_DIM;
		float signal = model->nodes[n].membrane_potential;
		if (model->nodes[n].fired_flag != 0) {
			signal += model->nodes[n].threshold;
		}
		context_out[lane] += signal;
	}

	for (d = 0; d < SCPU_LATENT_DIM; d += 1) {
		context_out[d] /= (float) model->total_nodes;
	}
}

float scpu_model_hopfield_retrieve(const SCPUModelDynamic *model,
		const float *query_vector) {
	int i;
	int j;
	float dot = 0.0f;
	float q_norm_sq = 0.0f;
	float w_norm_sq = 0.0f;
	float denom;

	if (model == NULL || model->edge_weights == NULL
			|| model->total_nodes
					<= 0 || model->total_edges <= 0 || query_vector == NULL) {
		return 0.0f;
	}

	for (i = 0; i < model->total_nodes; i += 1) {
		float q_i = query_vector[i % SCPU_LATENT_DIM];
		float row_acc = 0.0f;

		q_norm_sq += q_i * q_i;

		for (j = 0; j < model->total_nodes; j += 1) {
			int idx = 0;
			if (scpu_edge_index_valid(model, i, j, &idx)) {
				float w = model->edge_weights[idx];
				row_acc += w * query_vector[j % SCPU_LATENT_DIM];
				w_norm_sq += w * w;
			}
		}

		dot += q_i * row_acc;
	}

	if (q_norm_sq <= 0.0f || w_norm_sq <= 0.0f) {
		return 0.0f;
	}

	denom = q_norm_sq * w_norm_sq;
	return dot / (1.0f + denom);
}

void scpu_snn_stdp_hebbian_tick(SCPUModelDynamic *model,
		const SPUVector8 *input, float dt_step, float modulator_pm) {
	int i;
	int j;
	float reward_scale;

	if (model == NULL || model->nodes == NULL || model->edge_weights == NULL
			|| model->total_nodes <= 0 || model->total_edges <= 0) {
		return;
	}

	model->global_time += dt_step;
	reward_scale = 0.25f + ((modulator_pm / 1000.0f) * 1.25f);

	for (i = 0; i < model->total_nodes; i += 1) {
		float syn_drive = 0.0f;
		float ext_drive =
				(input != NULL) ? input->elements[i % SCPU_LATENT_DIM] : 0.0f;

		for (j = 0; j < model->total_nodes; j += 1) {
			int e_idx = 0;
			if (model->nodes[j].fired_flag != 0
					&& scpu_edge_index_valid(model, j, i, &e_idx)) {
				syn_drive += model->edge_weights[e_idx];
			}
		}

		model->nodes[i].fired_flag = 0;
		model->nodes[i].membrane_potential = (model->nodes[i].membrane_potential
				* SCPU_LEAK_DECAY) + syn_drive + ext_drive;

		if (!scpu_in_refractory(&model->nodes[i], model->global_time)
				&& model->nodes[i].membrane_potential
						>= model->nodes[i].threshold) {
			model->nodes[i].fired_flag = 1;
			model->nodes[i].last_spike_time = model->global_time;
			model->nodes[i].membrane_potential = 0.0f;
		}
	}

	for (i = 0; i < model->total_nodes; i += 1) {
		if (model->nodes[i].fired_flag != 0) {
			for (j = 0; j < model->total_nodes; j += 1) {
				if (i != j) {
					scpu_apply_stdp_pair(model, j, i);
					scpu_apply_stdp_pair(model, i, j);
				}
			}
		}
	}

	scpu_apply_hebbian_step(model, reward_scale);
}

void scpu_model_free(SCPUModelDynamic *model) {
	if (model == NULL) {
		return;
	}

	scpu_free_nodes(model->nodes);
	scpu_free_weights(model->edge_weights);
	model->nodes = NULL;
	model->edge_weights = NULL;
	model->total_nodes = 0;
	model->total_edges = 0;
	model->current_rank = 0;
}
