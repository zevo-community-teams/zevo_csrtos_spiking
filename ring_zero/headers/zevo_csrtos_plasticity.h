/* ========================================================================= */
/* @file zevo_csrtos_plasticity.h                                              */
/* @brief Dynamic Rank-Scalable Graph Model & SNN Memory Readout Header      */
/* @standard ANSI C89/90                                                     */
/* ========================================================================= */

#ifndef ZEVO_CSRTOS_PLASTICITY_H
#define ZEVO_CSRTOS_PLASTICITY_H

#include <stddef.h>

#define SCPU_MIN_RANK 1
#define SCPU_MAX_RANK 8
#define SCPU_LATENT_DIM 8

typedef struct __attribute__((aligned(32))) {
	float elements[8];
} SPUVector8;

typedef struct __attribute__((aligned(32))) {
	int node_id;
	int rank_index;
	int coords[SCPU_MAX_RANK];
	float membrane_potential;
	float threshold;
	float last_spike_time;
	int fired_flag;
} SCPUDynamicNode;

typedef struct {
	int current_rank;
	int total_nodes;
	int total_edges;
	SCPUDynamicNode *nodes;
	float *edge_weights;
	float global_time;
	float stdp_learning_rate;
	float lateral_inhibition_weight;
} SCPUModelDynamic;

void scpu_model_init(SCPUModelDynamic *model, int initial_rank);
int scpu_model_resize(SCPUModelDynamic *model, int new_rank);
void scpu_vector_multiply_avx(const SPUVector8 *a, const SPUVector8 *b,
		SPUVector8 *result);
void scpu_model_step(SCPUModelDynamic *model, const SPUVector8 *input);
void scpu_model_inject_prompt_embedding(SCPUModelDynamic *model,
		const unsigned char *prompt, size_t len);
void scpu_model_extract_context(const SCPUModelDynamic *model,
		float *context_out);
float scpu_model_hopfield_retrieve(const SCPUModelDynamic *model,
		const float *query_vector);
void scpu_snn_stdp_hebbian_tick(SCPUModelDynamic *model,
		const SPUVector8 *input, float dt_step, float modulator_pm);
void scpu_model_free(SCPUModelDynamic *model);

#endif /* ZEVO_CSRTOS_PLASTICITY_H */
