// SPDX-License-Identifier: Apache-2.0
// masked_softmax_bf16 with one more output: the row maxima m [1, R] f32 (the scores' maximum, unscaled), for
// merging the softmaxes of several context segments (split attention).
#define WITH_MAXES
#include "masked_softmax_bf16_gaudi2.c"
