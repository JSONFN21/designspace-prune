// the model.py of c, rounding direction, 2004 params etc

#pragma once
#include <dlfcn.h>
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && FLT_EVAL_METHOD == 0,
               "IEEE binary64 required");


#define MAX_INTERNAL_LOOP_SIZE   30
#define LOOP_LENGTH_COUNT        (MAX_INTERNAL_LOOP_SIZE + 1)
#define SMALL_LOOP_LIMIT         3
#define PAIR_TYPE_COUNT          8
#define BASE_CODE_COUNT          5
#define NEIGHBOR_CODE_COUNT      6
#define STEM_KIND_COUNT          2
#define LOOP_CLASS_COUNT         4
#define SPECIAL_HAIRPIN_MAX_SIZE 6


typedef int (*hairpin_energy_fn)(unsigned size,
                                 unsigned pair_type,
                                 int first_unpaired_base,
                                 int last_unpaired_base,
                                 const char *loop_sequence,
                                 void *params);

typedef int (*internal_loop_energy_fn)(unsigned left_unpaired,
                                       unsigned right_unpaired,
                                       unsigned outer_pair_type,
                                       unsigned reversed_inner_pair_type,
                                       int outer_left_base,
                                       int outer_right_base,
                                       int inner_left_base,
                                       int inner_right_base,
                                       void *params);

typedef int (*stem_energy_fn)(unsigned pair_type,
                              int left_neighbor_base,
                              int right_neighbor_base,
                              void *params);


typedef struct {
    void *vienna_library;
    void *vienna_params;
    hairpin_energy_fn vienna_hairpin;
    internal_loop_energy_fn vienna_internal_loop;
    stem_energy_fn vienna_multiloop_stem;
    stem_energy_fn vienna_exterior_stem;

    double *lower_weights;
    int lower_weights_min_energy;
    int lower_weights_count;

    int multiloop_unpaired_energy;
    int multiloop_closing_energy;

    int pair_type_of_bases[BASE_CODE_COUNT * BASE_CODE_COUNT];
    int reverse_pair_type[PAIR_TYPE_COUNT];
    int reverse_pair_type_of_bases[BASE_CODE_COUNT * BASE_CODE_COUNT];
} EnergyModel;


extern int16_t *SMALL_LOOP_ENERGY;
extern int16_t LOOP_LENGTHS_ENERGY[LOOP_LENGTH_COUNT][LOOP_LENGTH_COUNT];
extern int16_t *OUTER_MISMATCH_ENERGY;
extern int16_t *INNER_MISMATCH_ENERGY;
extern int16_t OUTER_MISMATCH_ENERGY_BY_CLASS[LOOP_CLASS_COUNT][PAIR_TYPE_COUNT][BASE_CODE_COUNT][BASE_CODE_COUNT];
extern int16_t INNER_MISMATCH_ENERGY_BY_CLASS[LOOP_CLASS_COUNT][PAIR_TYPE_COUNT][BASE_CODE_COUNT][BASE_CODE_COUNT];

extern int16_t STEM_ENERGY[STEM_KIND_COUNT][PAIR_TYPE_COUNT][NEIGHBOR_CODE_COUNT][NEIGHBOR_CODE_COUNT];

extern int16_t *GENERIC_HAIRPIN_ENERGY;
extern int16_t *SPECIAL_HAIRPIN_ENERGY[SPECIAL_HAIRPIN_MAX_SIZE + 1];


extern double LOOP_SIZE_WEIGHT[LOOP_LENGTH_COUNT];
extern double LOOP_SIZE_WEIGHT_SCALE1[LOOP_LENGTH_COUNT];
extern double LOOP_SIZE_WEIGHT_SCALE2[LOOP_LENGTH_COUNT];
extern double ASYMMETRY_WEIGHT[LOOP_LENGTH_COUNT];
extern double LOOP_LENGTHS_WEIGHT[LOOP_LENGTH_COUNT][LOOP_LENGTH_COUNT];
extern double LOOP_LENGTHS_WEIGHT_SCALE1[LOOP_LENGTH_COUNT][LOOP_LENGTH_COUNT];
extern double OUTER_MISMATCH_WEIGHT_CLASS0[PAIR_TYPE_COUNT][BASE_CODE_COUNT][BASE_CODE_COUNT];
extern double INNER_MISMATCH_WEIGHT_CLASS0[PAIR_TYPE_COUNT][BASE_CODE_COUNT][BASE_CODE_COUNT];

extern int ENERGY_TABLES_READY;
extern int FAST_WEIGHTS_OK;


#define SMALL_LOOP_INDEX(left_unpaired, right_unpaired, outer_pair_type, reversed_inner_pair_type,   \
                         outer_left_base, outer_right_base, inner_left_base, inner_right_base)       \
    ((((((((left_unpaired)               * SMALL_LOOP_LIMIT                                          \
         + (right_unpaired))             * PAIR_TYPE_COUNT                                           \
         + (outer_pair_type))            * PAIR_TYPE_COUNT                                           \
         + (reversed_inner_pair_type))   * BASE_CODE_COUNT                                           \
         + (outer_left_base))            * BASE_CODE_COUNT                                           \
         + (outer_right_base))           * BASE_CODE_COUNT                                           \
         + (inner_left_base))            * BASE_CODE_COUNT                                           \
         + (inner_right_base))

#define MISMATCH_INDEX(left_unpaired, right_unpaired, pair_type, left_base, right_base)              \
    (((((left_unpaired)                  * LOOP_LENGTH_COUNT                                         \
         + (right_unpaired))             * PAIR_TYPE_COUNT                                           \
         + (pair_type))                  * BASE_CODE_COUNT                                           \
         + (left_base))                  * BASE_CODE_COUNT                                           \
         + (right_base))

#define HAIRPIN_INDEX(size, pair_type, left_base, right_base)                                        \
    ((((size)                            * PAIR_TYPE_COUNT                                           \
         + (pair_type))                  * BASE_CODE_COUNT                                           \
         + (left_base))                  * BASE_CODE_COUNT                                           \
         + (right_base))


static inline double step_down(double value) {
    uint64_t bits;
    memcpy(&bits, &value, 8);
    if (bits > 0)
        bits -= 1;
    memcpy(&value, &bits, 8);
    return value;
}

static inline double step_up(double value) {
    if (isinf(value))
        return value;
    uint64_t bits;
    memcpy(&bits, &value, 8);
    bits += 1;
    memcpy(&value, &bits, 8);
    return value;
}

static inline double add_round_down(double left, double right) {
    if (left == 0.0)
        return right;
    if (right == 0.0)
        return left;
    return step_down(left + right);
}

static inline double add_round_up(double left, double right) {
    if (left == 0.0)
        return right;
    if (right == 0.0)
        return left;
    return step_up(left + right);
}

static inline double multiply_round_down(double left, double right) {
    if (left == 0.0 || right == 0.0)
        return 0.0;
    if (left == 1.0)
        return right;
    if (right == 1.0)
        return left;
    return step_down(left * right);
}

static inline double multiply_round_up(double left, double right) {
    if (left == 0.0 || right == 0.0)
        return 0.0;
    if (left == 1.0)
        return right;
    if (right == 1.0)
        return left;
    return step_up(left * right);
}


static inline int base_code(char letter) {
    switch (letter) {
        case 'A': return 1;
        case 'C': return 2;
        case 'G': return 3;
        case 'U': return 4;
        default:  return 0;
    }
}

static inline int internal_loop_energy(int left_unpaired, int right_unpaired,
                                       int outer_pair_type, int reversed_inner_pair_type,
                                       int outer_left_base, int outer_right_base,
                                       int inner_left_base, int inner_right_base) {
    if (left_unpaired < SMALL_LOOP_LIMIT && right_unpaired < SMALL_LOOP_LIMIT)
        return SMALL_LOOP_ENERGY[SMALL_LOOP_INDEX(left_unpaired, right_unpaired,
                                                  outer_pair_type, reversed_inner_pair_type,
                                                  outer_left_base, outer_right_base,
                                                  inner_left_base, inner_right_base)];

    int size_energy = LOOP_LENGTHS_ENERGY[left_unpaired][right_unpaired];
    int outer_energy = OUTER_MISMATCH_ENERGY[MISMATCH_INDEX(left_unpaired, right_unpaired, outer_pair_type,
                                                            outer_left_base, outer_right_base)];
    int inner_energy = INNER_MISMATCH_ENERGY[MISMATCH_INDEX(left_unpaired, right_unpaired, reversed_inner_pair_type,
                                                            inner_left_base, inner_right_base)];
    return size_energy + outer_energy + inner_energy;
}
