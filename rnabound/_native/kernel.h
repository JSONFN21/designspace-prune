// scaling support file
// not very useful to focus on

#pragma once
#ifdef _OPENMP
#include <omp.h>
#else
#include <time.h>
static inline int omp_get_thread_num(void) { return 0; }
static inline double omp_get_wtime(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + 1e-9 * (double)now.tv_nsec;
}
#endif

#include "energy.h"


typedef volatile _Atomic int StopFlag;
typedef double * restrict RestrictDoublePointer;
typedef const double * restrict RestrictConstDoublePointer;


typedef struct {
    EnergyModel *energy_model;
    const double *upper_weights;
    const double *boundary_thresholds;
    const double *core_multiloop_weights;

    int upper_weights_min_energy;
    int upper_weights_count;
    int length;
    int mode;
    int flanks;
    int is_scoring;
    int exact_internal_loops;
    int scale_step;
    int total_scale_shift;

    int variable_count;
    int factor_count;
    int variable_order_length;
    int max_leaves;

    const int *core_partner;
    const int *inside_core;
    const int *scale_prefix;
    const int *core_ends_before;
    const int *previous_core_end;
    const int *next_core_end;
    const int *variable_left_position;
    const int *variable_right_position;
    const int *variable_state_count;

    const int *factor_kind;
    const int *factor_outer_left;
    const int *factor_outer_right;
    const int *factor_inner_left;
    const int *factor_inner_right;
    const int *factor_scope_size;
    const int *factor_scope;
    const int *factor_stride;
    const int *factor_table_offset;
    const int *factor_tables;

    const int *variable_factor_offset;
    const int *variable_factor_ids;
    const int *variable_order;

    double *negative_powers_of_two;
    double *incumbents;
    double threshold;
    double deadline;
    double margin;

    int *hairpin_partner;
    int *stem_partner;
    int *internal_loop_partner;
    int *internal_loop_inner_left;
    int *internal_loop_inner_right;
    int *multiloop_partner;
    int *leaf_rows;
    int *leaf_counter;

    int has_hairpins;
    int has_stems;
    int has_internal_loops;
    int has_multiloops;
} BoxProblem;


typedef struct {
    double *dp_memory;
    short *active_ends;

    int *pinned_hairpin_energy;
    int *pinned_stem_energy;
    int *pinned_internal_loop_energy;
    int *pinned_multiloop_energy;
    int *partition_scratch;
    int *assignment;
    int *factor_table_index;
    int *factor_energy;
    int *int_memory;

    char *sequence;
    unsigned char *domain_mask;

    int min_target_energy;
    int timed_out;
    int failed;
    int boundary_index;
    long long node_count;
} ThreadWorkspace;


double partition_lower_bound(const BoxProblem *problem, ThreadWorkspace *workspace);

void initialize_box_state(const BoxProblem *problem, ThreadWorkspace *workspace, const int *box);

double evaluate_box(const BoxProblem *problem, ThreadWorkspace *workspace, int variable, int value);

int depth_first_search(const BoxProblem *problem, ThreadWorkspace *workspace, int depth,
                       StopFlag *stop, int *witness);


static inline int leaf_count(int *counter) {
    return __atomic_load_n(counter, __ATOMIC_RELAXED);
}

static inline int take_leaf(int *counter) {
    return __atomic_fetch_add(counter, 1, __ATOMIC_RELAXED);
}

static inline double incumbent_score(const BoxProblem *problem, const ThreadWorkspace *workspace) {
    double score;
#pragma omp atomic read
    score = problem->incumbents[workspace->boundary_index];
    return score;
}

static inline void publish_incumbent(const BoxProblem *problem, ThreadWorkspace *workspace,
                                     int variable, int value, double score) {
#pragma omp critical(incumbent_update)
    if (score > incumbent_score(problem, workspace)) {
#pragma omp atomic write
        problem->incumbents[workspace->boundary_index] = score;
        if (problem->leaf_rows) {
            int *leaf_row = problem->leaf_rows + (size_t)workspace->boundary_index * problem->variable_count;
            memcpy(leaf_row, workspace->assignment, sizeof(int) * problem->variable_count);
            leaf_row[variable] = value;
        }
    }
}
