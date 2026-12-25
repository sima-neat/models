"""Run Faster R-CNN ResNet-50 FPN v2 object detection on a Modalix DevKit.

See docs/getting-started.md for environment setup and package extraction. The CPU steps are C code that this script
builds when it starts, so the DevKit needs gcc.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import shutil
import subprocess
import tarfile
import tempfile
import weakref
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Hosts without PyNeat load this module to compare the detection kernel with its NumPy reference.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise
    pyneat = None


# Torchvision's fasterrcnn_resnet50_fpn_v2 steps outside its two networks, with torchvision's inference defaults: region
# proposals, RoIAlign and the final box decoding. The C code reads and writes the components' raw INT8 or BF16 values in
# place, so that no frame converts the backbone's 24 million values to float32.
KERNEL_SOURCE = r"""
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CHANNELS 256
#define ANCHORS 3
#define LEVELS 5
#define POOL 7
#define PITCH 8
#define CLASSES 91
#define LEVEL_TOP 1000
#define MAX_THREADS 16
#define KEY_CHUNK 4096
#define REGION_CHUNK 8
#define KEYS 65536
#define WEIGHT_ONE 16384
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

static const float ANCHOR_SIZES[LEVELS] = {32, 64, 128, 256, 512};
static const float RATIO_ROOTS[ANCHORS] = {0.70710678f, 1.0f, 1.41421356f};
static const float RPN_MIN_SIZE = 1e-3f, RPN_NMS = 0.7f;
static const float SIZE_LIMIT = 4.135166556742356f;  // log(1000 / 16)

// Rows of raw values: INT8, where real = (value - zero_point) * step, or BF16.
typedef struct {
    const void *data;
    long stride;  // Values from one row to the next.
    float step;
    int zero_point;
    int bf16;
} Raw;

typedef struct {
    float x1[LEVEL_TOP], y1[LEVEL_TOP], x2[LEVEL_TOP], y2[LEVEL_TOP], area[LEVEL_TOP], score[LEVEL_TOP];
    int dead[LEVEL_TOP], top[LEVEL_TOP], count;
    int positions[KEYS];
} Level;

typedef struct {
    float x1, y1, x2, y2, score;
    int label, order;
} Candidate;

typedef struct Kernel Kernel;
struct Kernel {
    int height, width, regions, grid_columns;
    int level_rows[LEVELS], level_columns[LEVELS];
    long first_row[LEVELS + 1];
    uint16_t *keys;
    Level *levels;
    Candidate *candidates;

    // The workers sleep between calls: starting threads per call costs more than some of these steps.
    pthread_t workers[MAX_THREADS];
    int worker_count, tasks, next_task, busy, stop;
    int not_finite;  // Set by any thread that meets a value which is not finite.
    unsigned generation;
    void (*task)(Kernel *, int);
    pthread_mutex_t lock;
    pthread_cond_t wake, done;

    // The call in progress.
    Raw backbone;
    float right, bottom, objectness_gain, delta_gain;
    const float *boxes;
    int box_count;
    void *grid;
    float grid_step;
    int grid_zero_point;
};

static inline float bf16_to_float(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t float_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);  // To nearest, ties to even.
}

static inline float real(const Raw *raw, long index) {
    if (raw->bf16) return bf16_to_float(((const uint16_t *)raw->data)[index]);
    return (float)(((const int8_t *)raw->data)[index] - raw->zero_point) * raw->step;
}

// BF16 values whose exponent bits are all set are infinite or NaN.
static inline int bf16_not_finite(uint16_t value) { return (value & 0x7F80) == 0x7F80; }

static inline int all_finite(float a, float b, float c, float d) {
    return isfinite(a) && isfinite(b) && isfinite(c) && isfinite(d);
}

static inline float clampf(float value, float low, float high) {
    return value < low ? low : value > high ? high : value;
}

static void work(Kernel *kernel) {
    for (;;) {
        int task = __atomic_fetch_add(&kernel->next_task, 1, __ATOMIC_RELAXED);
        if (task >= kernel->tasks) return;
        kernel->task(kernel, task);
    }
}

static void *worker(void *argument) {
    Kernel *kernel = argument;
    unsigned seen = 0;
    pthread_mutex_lock(&kernel->lock);
    for (;;) {
        while (kernel->generation == seen && !kernel->stop) pthread_cond_wait(&kernel->wake, &kernel->lock);
        if (kernel->stop) break;
        seen = kernel->generation;
        pthread_mutex_unlock(&kernel->lock);
        work(kernel);
        pthread_mutex_lock(&kernel->lock);
        if (--kernel->busy == 0) pthread_cond_signal(&kernel->done);
    }
    pthread_mutex_unlock(&kernel->lock);
    return NULL;
}

static void run(Kernel *kernel, void (*task)(Kernel *, int), int tasks) {
    pthread_mutex_lock(&kernel->lock);
    kernel->task = task;
    kernel->tasks = tasks;
    kernel->next_task = 0;
    kernel->busy = kernel->worker_count;
    kernel->generation++;
    pthread_cond_broadcast(&kernel->wake);
    pthread_mutex_unlock(&kernel->lock);
    work(kernel);
    pthread_mutex_lock(&kernel->lock);
    while (kernel->busy) pthread_cond_wait(&kernel->done, &kernel->lock);
    pthread_mutex_unlock(&kernel->lock);
}

void frcnn_close(Kernel *kernel) {
    pthread_mutex_lock(&kernel->lock);
    kernel->stop = 1;
    pthread_cond_broadcast(&kernel->wake);
    pthread_mutex_unlock(&kernel->lock);
    for (int i = 0; i < kernel->worker_count; i++) pthread_join(kernel->workers[i], NULL);
    free(kernel->keys);
    free(kernel->levels);
    free(kernel->candidates);
    free(kernel);
}

// One kernel holds every buffer and thread for one input size. Its calls run one at a time, except frcnn_detections,
// which uses only its own buffer and may overlap the others.
Kernel *frcnn_open(int height, int width, int regions, int grid_columns, int threads) {
    Kernel *kernel = calloc(1, sizeof(Kernel));
    if (!kernel) return NULL;
    kernel->height = height;
    kernel->width = width;
    kernel->regions = regions;
    kernel->grid_columns = grid_columns;
    for (int level = 0; level < LEVELS; level++) {
        int stride = 4 << level;
        kernel->level_rows[level] = (height + stride - 1) / stride;
        kernel->level_columns[level] = (width + stride - 1) / stride;
        kernel->first_row[level + 1] =
            kernel->first_row[level] + (long)kernel->level_rows[level] * kernel->level_columns[level];
    }
    pthread_mutex_init(&kernel->lock, NULL);
    pthread_cond_init(&kernel->wake, NULL);
    pthread_cond_init(&kernel->done, NULL);
    kernel->keys = malloc(sizeof(uint16_t) * ANCHORS * kernel->first_row[LEVELS]);
    kernel->levels = calloc(LEVELS, sizeof(Level));
    kernel->candidates = malloc(sizeof(Candidate) * regions * CLASSES);
    int ready = kernel->keys && kernel->levels && kernel->candidates;
    while (ready && kernel->worker_count < MIN(threads, MAX_THREADS) - 1) {
        ready = pthread_create(&kernel->workers[kernel->worker_count], NULL, worker, kernel) == 0;
        kernel->worker_count += ready;
    }
    if (!ready) {
        frcnn_close(kernel);
        return NULL;
    }
    return kernel;
}

// Objectness as integers that sort like the values. The backbone's rows are a cache miss apart, so every thread takes
// a share of them, and ranking then reads only this compact copy.
static void rank_keys(Kernel *kernel, int chunk) {
    const Raw *raw = &kernel->backbone;
    long first = (long)chunk * KEY_CHUNK, last = MIN(first + KEY_CHUNK, kernel->first_row[LEVELS]);
    uint16_t *out = kernel->keys + first * ANCHORS;
    for (long row = first; row < last; row++) {
        long index = row * raw->stride + CHANNELS;
        for (int anchor = 0; anchor < ANCHORS; anchor++) {
            if (raw->bf16) {
                uint16_t bits = ((const uint16_t *)raw->data)[index + anchor];
                if (bits == 0x8000) bits = 0;
                *out++ = bits & 0x8000 ? (uint16_t)~bits : bits | 0x8000;
            } else {
                *out++ = (uint16_t)(((const int8_t *)raw->data)[index + anchor] + 128);
            }
        }
    }
}

// The level's best anchors, by decreasing objectness and then increasing index: a counting sort that stops placing at
// the count kept. Return their count, or -1 for an objectness that is not finite.
static int best_anchors(Kernel *kernel, int index) {
    Level *level = &kernel->levels[index];
    const uint16_t *keys = kernel->keys + kernel->first_row[index] * ANCHORS;
    int total = (int)(kernel->first_row[index + 1] - kernel->first_row[index]) * ANCHORS;
    int kept = MIN(total, LEVEL_TOP), *positions = level->positions;
    int highest = kernel->backbone.bf16 ? KEYS - 1 : 255;
    memset(positions, 0, sizeof(int) * (highest + 1));
    for (int i = 0; i < total; i++) positions[keys[i]]++;
    if (kernel->backbone.bf16) {
        // BF16 infinities and NaNs have the 128 lowest and the 128 highest keys.
        int not_finite = 0;
        for (int i = 0; i < 128; i++) not_finite += positions[i] + positions[highest - i];
        if (not_finite) return -1;
    }
    int placed = 0, threshold = highest + 1;
    while (placed < kept) {
        int count = positions[--threshold];
        positions[threshold] = placed;
        placed += count;
    }
    for (int i = 0; i < total; i++) {
        if (keys[i] < threshold) continue;
        int position = positions[keys[i]]++;
        if (position < kept) level->top[position] = i;
    }
    return kept;
}

// Greedy NMS over boxes sorted by decreasing score, compacted in place.
static void suppress_overlaps(Level *level) {
    int count = level->count, kept = 0;
    float *restrict x1 = level->x1, *restrict y1 = level->y1, *restrict x2 = level->x2, *restrict y2 = level->y2;
    float *restrict area = level->area;
    int *restrict dead = level->dead;
    memset(dead, 0, sizeof(int) * count);
    for (int i = 0; i < count; i++) {
        if (dead[i]) continue;
        const float ax1 = x1[i], ay1 = y1[i], ax2 = x2[i], ay2 = y2[i], a_area = area[i];
        for (int j = i + 1; j < count; j++) {
            float w = MIN(ax2, x2[j]) - MAX(ax1, x1[j]), h = MIN(ay2, y2[j]) - MAX(ay1, y1[j]);
            w = MAX(w, 0.0f);
            h = MAX(h, 0.0f);
            dead[j] |= w * h > RPN_NMS * (a_area + area[j] - w * h);
        }
        x1[kept] = ax1, y1[kept] = ay1, x2[kept] = ax2, y2[kept] = ay2;
        level->score[kept++] = level->score[i];
    }
    level->count = kept;
}

static void level_proposals(Kernel *kernel, int index) {
    Level *level = &kernel->levels[index];
    const Raw *raw = &kernel->backbone;
    int top = best_anchors(kernel, index), columns = kernel->level_columns[index], count = 0;
    if (top < 0) {
        __atomic_store_n(&kernel->not_finite, 1, __ATOMIC_RELAXED);
        return;
    }
    // torchvision's anchor strides, which differ from the network's where P6 rounds up.
    int stride_y = kernel->height / kernel->level_rows[index], stride_x = kernel->width / columns;
    float half_w[ANCHORS], half_h[ANCHORS];
    for (int anchor = 0; anchor < ANCHORS; anchor++) {
        half_w[anchor] = rintf(ANCHOR_SIZES[index] / RATIO_ROOTS[anchor] / 2);
        half_h[anchor] = rintf(ANCHOR_SIZES[index] * RATIO_ROOTS[anchor] / 2);
    }
    for (int i = 0; i < top; i++) {
        int anchor = level->top[i] % ANCHORS, cell = level->top[i] / ANCHORS;
        long row = (kernel->first_row[index] + cell) * raw->stride + CHANNELS;
        long delta = row + ANCHORS + anchor * 4;
        float dx = real(raw, delta) * kernel->delta_gain, dy = real(raw, delta + 1) * kernel->delta_gain;
        float dw = real(raw, delta + 2) * kernel->delta_gain, dh = real(raw, delta + 3) * kernel->delta_gain;
        float w = 2 * half_w[anchor], h = 2 * half_h[anchor];
        float x = dx * w + (float)(cell % columns * stride_x), y = dy * h + (float)(cell / columns * stride_y);
        // MIN and the size check below would hide a NaN.
        if (!all_finite(x, y, dw, dh)) {
            __atomic_store_n(&kernel->not_finite, 1, __ATOMIC_RELAXED);
            break;
        }
        w *= 0.5f * expf(MIN(dw, SIZE_LIMIT));
        h *= 0.5f * expf(MIN(dh, SIZE_LIMIT));
        float x1 = clampf(x - w, 0, kernel->right), y1 = clampf(y - h, 0, kernel->bottom);
        float x2 = clampf(x + w, 0, kernel->right), y2 = clampf(y + h, 0, kernel->bottom);
        if (!(x2 - x1 >= RPN_MIN_SIZE && y2 - y1 >= RPN_MIN_SIZE)) continue;
        level->x1[count] = x1, level->y1[count] = y1, level->x2[count] = x2, level->y2[count] = y2;
        level->area[count] = (x2 - x1) * (y2 - y1);
        level->score[count++] = 1.0f / (1.0f + expf(-real(raw, row + anchor) * kernel->objectness_gain));
    }
    level->count = count;
    suppress_overlaps(level);
}

// Write the best (x1, y1, x2, y2) boxes of all levels in input pixels, by decreasing score, and return their count, or
// -1 for an objectness, or an offset of a level's best anchors, that is not finite. The picture fills the input's
// top-left right x bottom pixels, and boxes stop at its edges.
int frcnn_proposals(Kernel *kernel, const Raw *backbone, float objectness_gain, float delta_gain, float right,
                    float bottom, float *boxes) {
    kernel->backbone = *backbone;
    kernel->objectness_gain = objectness_gain;
    kernel->delta_gain = delta_gain;
    kernel->right = right;
    kernel->bottom = bottom;
    kernel->not_finite = 0;
    run(kernel, rank_keys, (int)((kernel->first_row[LEVELS] + KEY_CHUNK - 1) / KEY_CHUNK));
    run(kernel, level_proposals, LEVELS);
    if (kernel->not_finite) return -1;
    int next[LEVELS] = {0}, count = 0;
    while (count < kernel->regions) {
        int best = -1;
        for (int i = 0; i < LEVELS; i++) {
            if (next[i] == kernel->levels[i].count) continue;
            if (best < 0 || kernel->levels[i].score[next[i]] > kernel->levels[best].score[next[best]]) best = i;
        }
        if (best < 0) break;
        const Level *level = &kernel->levels[best];
        int i = next[best]++;
        boxes[count * 4] = level->x1[i], boxes[count * 4 + 1] = level->y1[i];
        boxes[count * 4 + 2] = level->x2[i], boxes[count++ * 4 + 3] = level->y2[i];
    }
    return count;
}

// The map cells one output bin reads along one axis, with their share of the bin.
typedef struct {
    int cells[4], count;
    float weights[4];
} Taps;

static void add_tap(Taps *taps, int cell, float weight) {
    if (weight == 0.0f) return;
    for (int i = 0; i < taps->count; i++) {
        if (taps->cells[i] == cell) {
            taps->weights[i] += weight;
            return;
        }
    }
    taps->cells[taps->count] = cell;
    taps->weights[taps->count++] = weight;
}

// roi_align along one axis with aligned=False and sampling ratio 2. Both samples of a bin often share cells, and
// merging them here saves whole rows of 256 channels later.
static void axis_taps(float start, float end, int size, Taps *bins) {
    float bin = MAX(end - start, 1.0f) / POOL;
    for (int p = 0; p < POOL; p++) {
        bins[p].count = 0;
        for (int sample = 0; sample < 2; sample++) {
            float position = start + p * bin + (sample + 0.5f) * bin / 2;
            if (position < -1.0f || position > (float)size) continue;
            position = MAX(position, 0.0f);
            int low = (int)position;
            if (low >= size - 1) {
                add_tap(&bins[p], size - 1, 0.5f);
            } else {
                add_tap(&bins[p], low, 0.5f * (1.0f - (position - low)));
                add_tap(&bins[p], low + 1, 0.5f * (position - low));
            }
        }
    }
}

static void pool_int8(const Kernel *kernel, const long *rows, const float *weights, int taps, int8_t *restrict out) {
    const int8_t *data = kernel->backbone.data;
    int32_t sum[CHANNELS] = {0};
    int total = 0;
    for (int t = 0; t < taps; t += 4) {
        const int8_t *p[4];
        int16_t w[4];
        for (int i = 0; i < 4; i++) {
            p[i] = data + rows[t + i < taps ? t + i : 0];
            w[i] = t + i < taps ? (int16_t)lrintf(weights[t + i] * WEIGHT_ONE) : 0;
            total += w[i];
        }
        const int8_t *restrict p0 = p[0], *restrict p1 = p[1], *restrict p2 = p[2], *restrict p3 = p[3];
        const int16_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        for (int i = 0; i < CHANNELS; i++) {
            sum[i] += (int16_t)p0[i] * w0 + (int16_t)p1[i] * w1 + (int16_t)p2[i] * w2 + (int16_t)p3[i] * w3;
        }
    }
    const float scale = kernel->backbone.step / (WEIGHT_ONE * kernel->grid_step);
    const float shift = (float)kernel->grid_zero_point;
    const int offset = kernel->backbone.zero_point * total;
    for (int i = 0; i < CHANNELS; i++) {
        float value = (float)(sum[i] - offset) * scale + shift;
        int rounded = (int)(value + (value < 0.0f ? -0.5f : 0.5f));
        out[i] = (int8_t)(rounded < -128 ? -128 : rounded > 127 ? 127 : rounded);
    }
}

// Return whether an output is not finite.
static int pool_bf16(const Kernel *kernel, const long *rows, const float *weights, int taps, uint16_t *restrict out) {
    const uint16_t *data = kernel->backbone.data;
    float sum[CHANNELS] = {0};
    for (int t = 0; t < taps; t++) {
        const uint16_t *restrict p = data + rows[t];
        const float w = weights[t];
        for (int i = 0; i < CHANNELS; i++) sum[i] += w * bf16_to_float(p[i]);
    }
    int not_finite = 0;
    for (int i = 0; i < CHANNELS; i++) {
        out[i] = float_to_bf16(sum[i]);
        not_finite |= bf16_not_finite(out[i]);
    }
    return not_finite;
}

// Values from the grid's start to a region's cell: regions fill the grid row by row.
static long cell_offset(const Kernel *kernel, int region) {
    long grid_width = (long)kernel->grid_columns * PITCH;
    return (region / kernel->grid_columns * PITCH * grid_width + region % kernel->grid_columns * PITCH) * CHANNELS;
}

static void pool_regions(Kernel *kernel, int chunk) {
    int last = MIN((chunk + 1) * REGION_CHUNK, kernel->box_count), not_finite = 0;
    for (int region = chunk * REGION_CHUNK; region < last; region++) {
        const float *box = kernel->boxes + region * 4;
        // The FPN paper's level for the box's size, P2 to P5.
        float size = sqrtf((box[2] - box[0]) * (box[3] - box[1]));
        int index = (int)clampf(floorf(4.0f + log2f(size / 224.0f + 1e-6f)), 2, 5) - 2;
        float scale = 1.0f / (4 << index);
        Taps ys[POOL], xs[POOL];
        axis_taps(box[1] * scale, box[3] * scale, kernel->level_rows[index], ys);
        axis_taps(box[0] * scale, box[2] * scale, kernel->level_columns[index], xs);
        for (int bin = 0; bin < POOL * POOL; bin++) {
            const Taps *y = &ys[bin / POOL], *x = &xs[bin % POOL];
            long rows[16];
            float weights[16];
            int taps = 0;
            for (int i = 0; i < y->count; i++) {
                long row = kernel->first_row[index] + (long)y->cells[i] * kernel->level_columns[index];
                for (int j = 0; j < x->count; j++) {
                    rows[taps] = (row + x->cells[j]) * kernel->backbone.stride;
                    weights[taps++] = y->weights[i] * x->weights[j];
                }
            }
            long out = cell_offset(kernel, region) +
                       ((long)(bin / POOL) * kernel->grid_columns * PITCH + bin % POOL) * CHANNELS;
            if (kernel->backbone.bf16) {
                not_finite |= pool_bf16(kernel, rows, weights, taps, (uint16_t *)kernel->grid + out);
            } else {
                pool_int8(kernel, rows, weights, taps, (int8_t *)kernel->grid + out);
            }
        }
    }
    if (not_finite) __atomic_store_n(&kernel->not_finite, 1, __ATOMIC_RELAXED);
}

// Pool each box from its FPN level into its cell of the box head's raw input grid, and return the cells above count
// to zero up to previous, the count this grid last held. A new grid starts filled with the box head's zero. Return -1
// for a pooled value that is not finite, and 0 otherwise.
int frcnn_pool(Kernel *kernel, const Raw *backbone, const float *boxes, int count, void *grid, float grid_step,
               int grid_zero_point, int previous) {
    kernel->backbone = *backbone;
    kernel->boxes = boxes;
    kernel->box_count = count;
    kernel->grid = grid;
    kernel->grid_step = grid_step;
    kernel->grid_zero_point = grid_zero_point;
    kernel->not_finite = 0;
    run(kernel, pool_regions, (count + REGION_CHUNK - 1) / REGION_CHUNK);
    size_t bytes = backbone->bf16 ? 2 : 1;
    for (int region = count; region < previous; region++) {
        for (int y = 0; y < POOL; y++) {
            long offset = cell_offset(kernel, region) + (long)y * kernel->grid_columns * PITCH * CHANNELS;
            memset((char *)grid + offset * bytes, backbone->bf16 ? 0 : grid_zero_point, POOL * CHANNELS * bytes);
        }
    }
    return kernel->not_finite ? -1 : 0;
}

static int by_score(const void *a, const void *b) {
    const Candidate *x = a, *y = b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    return x->order - y->order;
}

// Write up to limit rows of x1, y1, x2, y2, score and class from the box head's raw outputs, best first, and return
// their count, or -1 for a class logit, or a candidate's box, that is not finite. Boxes are in input pixels, clipped to
// the picture.
int frcnn_detections(Kernel *kernel, const Raw *logits, const Raw *deltas, const float *boxes, int count, float right,
                     float bottom, float score_threshold, float nms_threshold, float min_size, int limit, float *out) {
    Candidate *candidates = kernel->candidates;
    int found = 0;
    // INT8 logits below the region's best differ from it by at most 255 steps, so the softmax needs 256 exponentials.
    float exponentials[256], values[CLASSES];
    for (int i = 0; i < 256; i++) exponentials[i] = expf(-(float)i * logits->step);
    for (int region = 0; region < count; region++) {
        float sum = 0;
        if (logits->bf16) {
            const uint16_t *row = (const uint16_t *)logits->data + region * logits->stride;
            float best = bf16_to_float(row[0]);
            int not_finite = 0;
            for (int c = 0; c < CLASSES; c++) not_finite |= bf16_not_finite(row[c]);
            if (not_finite) return -1;
            for (int c = 1; c < CLASSES; c++) best = MAX(best, bf16_to_float(row[c]));
            for (int c = 0; c < CLASSES; c++) sum += values[c] = expf(bf16_to_float(row[c]) - best);
        } else {
            const int8_t *row = (const int8_t *)logits->data + region * logits->stride;
            int best = row[0];
            for (int c = 1; c < CLASSES; c++) best = MAX(best, row[c]);
            for (int c = 0; c < CLASSES; c++) sum += values[c] = exponentials[best - row[c]];
        }
        const float *box = boxes + region * 4;
        float width = box[2] - box[0], height = box[3] - box[1];
        for (int c = 1; c < CLASSES; c++) {
            float score = values[c] / sum;
            if (!(score > score_threshold)) continue;
            long delta = region * deltas->stride + c * 4;
            float dw = real(deltas, delta + 2) / 5.0f, dh = real(deltas, delta + 3) / 5.0f;
            float x = real(deltas, delta) / 10.0f * width + box[0] + 0.5f * width;
            float y = real(deltas, delta + 1) / 10.0f * height + box[1] + 0.5f * height;
            // MIN, clampf and the size check below would hide a NaN or an infinity.
            if (!all_finite(x, y, dw, dh)) return -1;
            float w = 0.5f * width * expf(MIN(dw, SIZE_LIMIT));
            float h = 0.5f * height * expf(MIN(dh, SIZE_LIMIT));
            Candidate candidate = {clampf(x - w, 0, right), clampf(y - h, 0, bottom), clampf(x + w, 0, right),
                                   clampf(y + h, 0, bottom), score, c, found};
            if (candidate.x2 - candidate.x1 < min_size || candidate.y2 - candidate.y1 < min_size) continue;
            candidates[found++] = candidate;
        }
    }
    qsort(candidates, found, sizeof(Candidate), by_score);
    int kept = 0;
    for (int i = 0; i < found && kept < limit; i++) {
        const Candidate *a = &candidates[i];
        int overlaps = 0;
        for (int j = 0; j < kept && !overlaps; j++) {
            const Candidate *b = &candidates[j];
            if (a->label != b->label) continue;
            float w = MIN(a->x2, b->x2) - MAX(a->x1, b->x1), h = MIN(a->y2, b->y2) - MAX(a->y1, b->y1);
            float shared = MAX(w, 0.0f) * MAX(h, 0.0f);
            float areas = (a->x2 - a->x1) * (a->y2 - a->y1) + (b->x2 - b->x1) * (b->y2 - b->y1);
            overlaps = shared > nms_threshold * (areas - shared);
        }
        if (overlaps) continue;
        float *row = out + kept * 6;
        row[0] = a->x1, row[1] = a->y1, row[2] = a->x2, row[3] = a->y2, row[4] = a->score, row[5] = (float)a->label;
        // Kept candidates move to the front, where later ones are compared with them.
        candidates[kept++] = *a;
    }
    return kept;
}
"""


class RawRows(ctypes.Structure):
    """The kernel's Raw struct: one row of raw values per map cell or region."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("stride", ctypes.c_long),
        ("step", ctypes.c_float),
        ("zero_point", ctypes.c_int),
        ("bf16", ctypes.c_int),
    ]


@dataclass(frozen=True)
class RawFormat:
    """INT8 values, where real = (value - zero_point) / scale, or BF16 values when scale is None."""

    scale: float | None = None
    zero_point: int = 0

    @property
    def dtype(self) -> type:
        return np.uint16 if self.scale is None else np.int8

    def real(self, values: np.ndarray) -> np.ndarray:
        """Convert raw values to float32."""
        if self.scale is None:
            return (values.astype(np.uint32) << 16).view(np.float32)

        return (values.astype(np.float32) - self.zero_point) * np.float32(1 / self.scale)

    def rows(self, values: np.ndarray, count: int, channels: int) -> RawRows:
        """Describe count rows of channels raw values, which must outlive the kernel call.

        The MLA pads each row to 16 channels. Neat returns the padding as extra channels or hides it in the strides.
        """
        rows = values.reshape(-1, values.shape[-1])
        # reshape() copies when the rows are not evenly spaced.
        in_place = rows.ctypes.data == values.ctypes.data and rows.strides[1] == values.itemsize
        if values.dtype != self.dtype or not in_place or len(rows) != count or rows.shape[1] < channels:
            raise ValueError(
                f"expected {count} evenly spaced rows of {channels} {self.dtype.__name__} values, got {values.dtype} "
                f"{values.shape} with strides {values.strides}"
            )

        step = 1.0 if self.scale is None else 1.0 / self.scale
        return RawRows(
            values.ctypes.data, rows.strides[0] // values.itemsize, step, self.zero_point, self.scale is None
        )


class DetectionKernel:
    """The CPU steps around both components, built from KERNEL_SOURCE for one input size."""

    THREADS = 8

    def __init__(self, height: int, width: int, regions: int, grid_rows: int, *, threads: int = THREADS) -> None:
        self.regions = regions
        self._library = self._build()
        self._handle = self._library.frcnn_open(height, width, regions, regions // grid_rows, threads)
        if not self._handle:
            raise MemoryError("could not start the detection kernel")

        # The worker threads sleep between frames, so they can live as long as this object.
        weakref.finalize(self, self._library.frcnn_close, self._handle)

    def proposals(
        self, backbone: RawRows, objectness_gain: float, delta_gain: float, picture: tuple[float, float]
    ) -> np.ndarray:
        """Return up to regions (x1, y1, x2, y2) boxes inside the picture's (width, height), best first."""
        boxes = np.empty((self.regions, 4), np.float32)
        count = self._library.frcnn_proposals(
            self._handle, backbone, objectness_gain, delta_gain, *picture, boxes.ctypes.data
        )
        if count < 0:
            raise RuntimeError("the backbone returned an objectness or a box offset that is not finite")

        return boxes[:count]

    def pool(self, backbone: RawRows, boxes: np.ndarray, grid: np.ndarray, raw: RawFormat, previous: int) -> None:
        """Pool each box's 7x7 cells into the box head's raw grid, which last held previous regions."""
        step = 1.0 if raw.scale is None else 1.0 / raw.scale
        status = self._library.frcnn_pool(
            self._handle, backbone, boxes.ctypes.data, len(boxes), grid.ctypes.data, step, raw.zero_point, previous
        )
        if status < 0:
            raise RuntimeError("the backbone returned a feature that is not finite")

    def detections(
        self,
        logits: RawRows,
        deltas: RawRows,
        boxes: np.ndarray,
        picture: tuple[float, float],
        *,
        score_threshold: float,
        nms_threshold: float,
        min_size: float,
        limit: int,
    ) -> np.ndarray:
        """Return up to limit [x1, y1, x2, y2, score, class] rows in input pixels, best first."""
        rows = np.empty((limit, 6), np.float32)
        count = self._library.frcnn_detections(
            self._handle,
            logits,
            deltas,
            boxes.ctypes.data,
            len(boxes),
            *picture,
            score_threshold,
            nms_threshold,
            min_size,
            limit,
            rows.ctypes.data,
        )
        if count < 0:
            raise RuntimeError("the box head returned a class logit or a box that is not finite")

        return rows[:count]

    @staticmethod
    def _build() -> ctypes.CDLL:
        compiler = shutil.which("gcc")
        if compiler is None:
            raise FileNotFoundError("gcc not found: Faster R-CNN builds its CPU steps with gcc on the DevKit")

        target = ["-mcpu=cortex-a65"] if platform.machine() == "aarch64" else []
        with tempfile.TemporaryDirectory(prefix="faster_rcnn-") as directory:
            source, library = Path(directory) / "kernel.c", Path(directory) / "kernel.so"
            source.write_text(KERNEL_SOURCE, encoding="utf-8")
            command = [compiler, "-O3", *target, "-shared", "-fPIC", "-pthread", "-o", library, source, "-lm"]
            subprocess.run(command, check=True)
            kernel = ctypes.CDLL(str(library))

        raw, number, whole, address = ctypes.POINTER(RawRows), ctypes.c_float, ctypes.c_int, ctypes.c_void_p
        kernel.frcnn_open.argtypes = [whole] * 5
        kernel.frcnn_open.restype = address
        kernel.frcnn_close.argtypes = [address]
        kernel.frcnn_close.restype = None
        kernel.frcnn_proposals.argtypes = [address, raw, number, number, number, number, address]
        kernel.frcnn_proposals.restype = whole
        kernel.frcnn_pool.argtypes = [address, raw, address, whole, address, number, whole, whole]
        kernel.frcnn_pool.restype = whole
        kernel.frcnn_detections.argtypes = [address, raw, raw, address, whole, *[number] * 5, whole, address]
        kernel.frcnn_detections.restype = whole
        return kernel


class FasterRcnnResnet50FpnV2:
    """Runs the backbone, CPU proposals and RoIAlign, the box head and CPU box decoding on RGB frames."""

    # The backbone's fixed input: the size torchvision resizes a landscape image to fit in, rounded up to strides.
    INPUT_HEIGHT = 800
    INPUT_WIDTH = 1344
    # The box head runs this many regions as one image: a grid of 8x8 cells, each with a region's 7x7 cells of 256
    # channels and a gap of zeros.
    REGIONS = 300
    GRID_ROWS = 25
    PITCH = 8
    CHANNELS = 256
    CLASSES = 91
    # Factors that surgery.py divides out of the region proposal outputs, so they share the features' INT8 scale.
    OBJECTNESS_GAIN = 16.0
    DELTA_GAIN = 2.0
    # Torchvision's limits on the final boxes. The minimum size is in input pixels.
    SCORE_THRESHOLD = 0.05
    NMS_THRESHOLD = 0.5
    BOX_MIN_SIZE = 0.01
    MAX_DETECTIONS = 100

    def __init__(
        self, model_package_dir: str | Path, *, max_frame_width: int = 1280, max_frame_height: int = 720
    ) -> None:
        if max_frame_width < 1:
            raise ValueError(f"max_frame_width must be a positive integer, got {max_frame_width!r}")

        if max_frame_height < 1:
            raise ValueError(f"max_frame_height must be a positive integer, got {max_frame_height!r}")

        backbone, box_head = self._find_mpks(Path(model_package_dir))

        self.max_frame_width = max_frame_width
        self.max_frame_height = max_frame_height

        # Before the components load, so that a DevKit without gcc fails at once.
        self._kernel = DetectionKernel(self.INPUT_HEIGHT, self.INPUT_WIDTH, self.REGIONS, self.GRID_ROWS)

        backbone_options = pyneat.ModelOptions()

        backbone_options.preprocess.kind = pyneat.InputKind.Image
        backbone_options.preprocess.input_max_width = max_frame_width
        backbone_options.preprocess.input_max_height = max_frame_height
        backbone_options.preprocess.resize.enable = pyneat.AutoFlag.On
        backbone_options.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
        # Torchvision pads on the right and bottom, so its anchors start at the picture's corner.
        backbone_options.preprocess.resize.placement = pyneat.LetterboxPlacement.TopLeft
        backbone_options.preprocess.preset = pyneat.NormalizePreset.ImageNet
        # The kernel reads the backbone's raw values in place.
        backbone_options.inference_terminal.mla_only = True

        box_head_options = pyneat.ModelOptions()

        box_head_options.preprocess.kind = pyneat.InputKind.Tensor
        box_head_options.preprocess.resize.enable = pyneat.AutoFlag.Off
        box_head_options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
        box_head_options.preprocess.normalize.enable = pyneat.AutoFlag.Off
        box_head_options.inference_terminal.mla_only = True

        self.backbone = pyneat.Model(str(backbone), backbone_options)
        self.box_head = pyneat.Model(str(box_head), box_head_options)

        self._mpks = backbone, box_head
        # Regions the grid holds from its last frame.
        self._grid_regions = 0
        self._backbone_runner: Any | None = None
        self._box_head_runner: Any | None = None

    def __enter__(self) -> FasterRcnnResnet50FpnV2:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        box_head, backbone = self._box_head_runner, self._backbone_runner
        self._box_head_runner = self._backbone_runner = None

        try:
            if box_head is not None:
                box_head.close()
        finally:
            if backbone is not None:
                backbone.close()

    def infer(self, frame_rgb: np.ndarray, *, timeout_ms: int = 120_000) -> np.ndarray:
        """Detect objects in an HWC uint8 RGB frame, returning owned float32 [N, 6] rows.

        Each row holds [x1, y1, x2, y2, score, category_id] in frame pixels, best score first.
        """
        if frame_rgb.dtype != np.uint8 or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or not frame_rgb.size:
            raise ValueError(f"expected an HWC uint8 RGB frame, got {frame_rgb.dtype} {frame_rgb.shape}")

        height, width = frame_rgb.shape[:2]
        if width > self.max_frame_width or height > self.max_frame_height:
            raise ValueError(
                f"the {width}x{height} frame exceeds the {self.max_frame_width}x{self.max_frame_height} frame limit"
            )

        tensor = self.frame_tensor(frame_rgb)

        # A failed run may leave a runner mid-frame, so the next call builds new ones.
        try:
            if self._backbone_runner is None:
                self._backbone_runner = self.build_backbone([tensor])

            backbone_outputs = self._backbone_runner.run([tensor], timeout_ms=timeout_ms)

            box_head_inputs, proposals = self.box_head_inputs(backbone_outputs, width, height)
            if self._box_head_runner is None:
                self._box_head_runner = self.build_box_head(box_head_inputs)

            box_head_outputs = self._box_head_runner.run(box_head_inputs, timeout_ms=timeout_ms)

            return self.detections(box_head_outputs, proposals, width, height)
        except BaseException:
            self.close()
            raise

    def build_backbone(self, inputs: list[Any], *, queue_depth: int | None = None) -> Any:
        return self.backbone.build(inputs, run_options=self._run_options(queue_depth))

    def build_box_head(self, inputs: list[Any], *, queue_depth: int | None = None) -> Any:
        """Build the box head without its input quantization, because the kernel writes its raw input values."""
        graph = pyneat.Graph()
        graph.add(pyneat.nodes.input(pyneat.InputOptions()))
        graph.add(self.box_head.fragment(pyneat.ModelStage.Inference))
        graph.add(pyneat.nodes.output(pyneat.OutputOptions()))

        return graph.build(inputs, options=self._run_options(queue_depth))

    @staticmethod
    def frame_tensor(frame_rgb: np.ndarray) -> Any:
        frame_rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        # PyNeat rejects a read-only frame and a zero stride, and np.ascontiguousarray keeps both.
        if not frame_rgb.flags.writeable or 0 in frame_rgb.strides:
            frame_rgb = frame_rgb.copy(order="C")

        return pyneat.Tensor.from_numpy(
            frame_rgb,
            copy=True,
            image_format=pyneat.PixelFormat.RGB,
            memory=pyneat.TensorMemory.EV74,
        )

    def box_head_inputs(self, outputs: list[Any], width: int, height: int) -> tuple[list[Any], np.ndarray]:
        """Propose regions of a width x height frame and pool them into the box head's input.

        Returns the input tensors and the proposals, which detections() needs with the box head's outputs.
        """
        if len(outputs) != 1:
            raise RuntimeError(f"expected the backbone's one output, got {len(outputs)} tensors")

        values = self._raw_values(outputs[0])
        # Each cell holds its features, and an objectness and four box offsets for each of its three anchors.
        rows = self._backbone_format.rows(values, self._map_cells(), self.CHANNELS + 3 * 5)

        _, picture = self.letterbox(width, height)
        proposals = self._kernel.proposals(rows, self.OBJECTNESS_GAIN, self.DELTA_GAIN, picture)
        # Counted before the call, because a frame that pool() rejects has filled the grid too.
        previous, self._grid_regions = self._grid_regions, len(proposals)
        self._kernel.pool(rows, proposals, self._grid, self._box_head_formats[0], previous)

        # PyNeat maps device memory read-only, so the kernel fills a host grid that this call copies. MLA memory,
        # because Neat holds on to past inputs, and at this size they outgrow the smaller EV74 heap.
        tensor = pyneat.Tensor.from_numpy(
            self._grid, copy=False, layout=pyneat.TensorLayout.HWC, memory=pyneat.TensorMemory.MLA
        )

        return [tensor], proposals

    def region_values(self) -> np.ndarray:
        """Return the last frame's pooled regions as the box head's float32 HWC input, before its quantization."""
        return self._box_head_formats[0].real(self._grid)

    def detections(self, outputs: list[Any], proposals: np.ndarray, width: int, height: int) -> np.ndarray:
        """Decode the box head's raw outputs into boxes in the pixels of a width x height frame."""
        if len(outputs) != 2:
            raise RuntimeError(f"expected the box head's class logits and box deltas, got {len(outputs)} tensors")

        # Padding never makes up for the box deltas' four times as many channels.
        logits, deltas = sorted((self._raw_values(output) for output in outputs), key=lambda values: values.shape[-1])
        _, logit_format, delta_format = self._box_head_formats
        logit_rows = logit_format.rows(logits, self.REGIONS, self.CLASSES)
        delta_rows = delta_format.rows(deltas, self.REGIONS, 4 * self.CLASSES)

        scale, picture = self.letterbox(width, height)
        detections = self._kernel.detections(
            logit_rows,
            delta_rows,
            proposals,
            picture,
            score_threshold=self.SCORE_THRESHOLD,
            nms_threshold=self.NMS_THRESHOLD,
            min_size=self.BOX_MIN_SIZE,
            limit=self.MAX_DETECTIONS,
        )
        detections[:, :4] /= scale

        return detections

    @cached_property
    def _backbone_format(self) -> RawFormat:
        """The raw format of the backbone's one output."""
        _, outputs = self._raw_formats(self._mpks[0])
        (raw_format,) = outputs.values()

        return raw_format

    @cached_property
    def _box_head_formats(self) -> tuple[RawFormat, RawFormat, RawFormat]:
        """The raw formats of the box head's regions, class logits and box deltas."""
        regions, outputs = self._raw_formats(self._mpks[1])

        return regions, outputs[self.CLASSES], outputs[4 * self.CLASSES]

    @cached_property
    def _grid(self) -> np.ndarray:
        """The box head's raw input. One serves every frame, because box_head_inputs() copies it to device memory."""
        raw_format = self._box_head_formats[0]
        shape = (self.GRID_ROWS * self.PITCH, self.REGIONS // self.GRID_ROWS * self.PITCH, self.CHANNELS)

        return np.full(shape, raw_format.zero_point, raw_format.dtype)

    @classmethod
    def letterbox(cls, width: int, height: int) -> tuple[float, tuple[float, float]]:
        """The scale that fits a frame into the backbone's input, and the picture's (width, height) there."""
        scale = min(cls.INPUT_WIDTH / width, cls.INPUT_HEIGHT / height)

        return scale, (width * scale, height * scale)

    @classmethod
    def _map_cells(cls) -> int:
        """Rows in the backbone's output: one per cell of maps P2 to P6."""
        return sum(-(-cls.INPUT_HEIGHT // stride) * -(-cls.INPUT_WIDTH // stride) for stride in (4, 8, 16, 32, 64))

    @staticmethod
    def _run_options(queue_depth: int | None) -> Any:
        # The kernel reads both components' outputs in their own buffers.
        options = pyneat.RunOptions()
        options.output_memory = pyneat.OutputMemory.ZeroCopy
        if queue_depth is not None:
            options.queue_depth = queue_depth

        return options

    @staticmethod
    def _raw_values(tensor: Any) -> np.ndarray:
        # NumPy has no BF16 type. Relabeled as uint16, the same values need no copy.
        if tensor.dtype == pyneat.TensorDType.BFloat16:
            tensor.dtype = pyneat.TensorDType.UInt16

        return tensor.to_numpy(copy=False)

    @staticmethod
    def _raw_formats(mpk: Path) -> tuple[RawFormat, dict[int, RawFormat]]:
        """Read a component's raw input format, and its raw output formats by channel count, from its MPK manifest."""
        with tarfile.open(mpk, "r:gz") as archive:
            (name,) = [member for member in archive.getnames() if member.endswith("_mpk.json")]
            plugins = json.load(archive.extractfile(name))["plugins"]

        inputs, outputs = [], {}
        for plugin in plugins:
            if plugin["processor"] != "EV74":
                continue

            step = plugin["config_params"]
            kernel, parameters = step["kernel"], step.get("params", {})
            if kernel in ("quantization_transform", "dequantization_transform"):
                ((scale, zero_point),) = parameters["channel_params"]
                raw_format = RawFormat(float(scale), int(zero_point))
            elif kernel == "cast_transform":
                raw_format = RawFormat()
            elif kernel in ("slice_transform", "pass_through"):
                # The slice drops the channel padding, which rows() steps over.
                continue
            else:
                raise ValueError(f"unexpected {kernel} step in {mpk.name}, which could reorder the raw values")

            if kernel == "quantization_transform" or parameters.get("out_dtype") == "bfloat16":
                inputs.append(raw_format)
            else:
                outputs[parameters["output_shapes"][0][-1]] = raw_format

        if len(inputs) != 1:
            raise ValueError(f"expected one input conversion in {mpk.name}, found {len(inputs)}")

        return inputs[0], outputs

    @staticmethod
    def _find_mpks(model_package_dir: Path) -> tuple[Path, Path]:
        if not model_package_dir.is_dir():
            raise FileNotFoundError(f"model package directory not found: {model_package_dir}")

        mpks: list[Path] = []
        for role in ("backbone", "box_head"):
            matches = [path for path in sorted(model_package_dir.glob(f"*_{role}_mpk.tar.gz")) if path.is_file()]
            if len(matches) != 1:
                raise ValueError(f"expected one *_{role}_mpk.tar.gz in {model_package_dir}, found {len(matches)}")
            mpks.append(matches[0])

        return mpks[0], mpks[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-package-dir", type=Path, required=True, help="directory created by unzipping the model package"
    )
    parser.add_argument("--input", type=Path, required=True, help="image to detect objects in")
    args = parser.parse_args(argv)

    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read image: {args.input}")

    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Size the backbone's input buffer to this image.
    height, width = frame.shape[:2]

    try:
        detector = FasterRcnnResnet50FpnV2(args.model_package_dir, max_frame_width=width, max_frame_height=height)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with detector:
        detections = detector.infer(frame)

    for x1, y1, x2, y2, score, category_id in detections:
        print(f"class={int(category_id)} score={score:.3f} box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
