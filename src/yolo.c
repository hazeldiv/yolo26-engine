#include "yolo.h"
#include "graph.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct yolo_model {
    yolo_graph g;
    float* outHost;
    int outElems;
    int* anchorIdx;
    float* boxHost;
};

static char g_lastError[512] = "";

int yolo_open(const char* onnx_path, const char* shader_dir, yolo_model** out) {
    yolo_model* m = (yolo_model*)calloc(1, sizeof(yolo_model));
    if (m == NULL) {
        snprintf(g_lastError, sizeof(g_lastError), "out of memory");
        return -1;
    }
    if (graphLoad(&m->g, onnx_path, shader_dir) != 0) {
        snprintf(g_lastError, sizeof(g_lastError), "failed to load model from %s", onnx_path);
        free(m);
        return -1;
    }
    m->outElems = m->g.outChannels * m->g.outAnchors;
    m->outHost = (float*)malloc(sizeof(float) * (size_t)m->outElems);
    if (m->outHost == NULL) {
        snprintf(g_lastError, sizeof(g_lastError), "out of memory for output buffer");
        graphFree(&m->g);
        free(m);
        return -1;
    }
    m->anchorIdx = (int*)malloc(sizeof(int) * (size_t)m->g.outTopk);
    if (m->anchorIdx == NULL) {
        snprintf(g_lastError, sizeof(g_lastError), "out of memory for anchor index buffer");
        free(m->outHost);
        graphFree(&m->g);
        free(m);
        return -1;
    }
    if (m->g.hasProto) {
        m->boxHost = (float*)malloc(sizeof(float) * 4 * (size_t)m->g.maxMasks);
        if (m->boxHost == NULL) {
            snprintf(g_lastError, sizeof(g_lastError), "out of memory for box buffer");
            free(m->anchorIdx);
            free(m->outHost);
            graphFree(&m->g);
            free(m);
            return -1;
        }
    }
    *out = m;
    return 0;
}

int yolo_infer(yolo_model* m, const float* rgb, yolo_detection* dets, int max_dets, int* n_dets) {
    graphRun(&m->g, rgb);
    graphReadOutput(&m->g, m->outHost);
    int n = yoloDecode(m->outHost, m->g.outChannels, m->g.outAnchors, m->g.outBoxes,
                       m->g.outClasses, m->g.outTopk, dets, max_dets);
    *n_dets = n;
    return 0;
}

int yolo_task(yolo_model* m) {
    if (m == NULL) return YOLO_TASK_DETECT;
    return m->g.hasProto ? YOLO_TASK_SEGMENT : YOLO_TASK_DETECT;
}

int yolo_mask_info(yolo_model* m, int* channels, int* height, int* width, int* max_masks) {
    if (m == NULL || !m->g.hasProto) return -1;
    if (channels != NULL) *channels = m->g.protoChannels;
    if (height != NULL) *height = m->g.protoHeight;
    if (width != NULL) *width = m->g.protoWidth;
    if (max_masks != NULL) *max_masks = m->g.maxMasks;
    return 0;
}

int yolo_infer_seg(yolo_model* m, const float* rgb, yolo_detection* dets, int max_dets,
                   int* n_dets, float* coeffs) {
    if (m == NULL || !m->g.hasProto) {
        snprintf(g_lastError, sizeof(g_lastError), "model has no segmentation head");
        return -1;
    }
    graphRun(&m->g, rgb);
    graphReadOutput(&m->g, m->outHost);
    int n = yoloDecodeIdx(m->outHost, m->g.outChannels, m->g.outAnchors, m->g.outBoxes,
                          m->g.outClasses, m->g.outTopk, dets, m->anchorIdx, max_dets);
    int nc = m->g.outClasses;
    int ch = m->g.protoChannels;
    int A = m->g.outAnchors;
    for (int j = 0; j < n; j++) {
        int a = m->anchorIdx[j];
        for (int c = 0; c < ch; c++) {
            coeffs[(size_t)j * ch + c] = m->outHost[(size_t)(4 + nc + c) * A + a];
        }
    }
    int nm = n < m->g.maxMasks ? n : m->g.maxMasks;
    for (int j = 0; j < nm; j++) {
        m->boxHost[j * 4 + 0] = dets[j].x1;
        m->boxHost[j * 4 + 1] = dets[j].y1;
        m->boxHost[j * 4 + 2] = dets[j].x2;
        m->boxHost[j * 4 + 3] = dets[j].y2;
    }
    graphRunMasks(&m->g, coeffs, m->boxHost, nm);
    *n_dets = n;
    return 0;
}

int yolo_read_masks(yolo_model* m, unsigned char* out, int n_masks) {
    if (m == NULL || !m->g.hasProto) return -1;
    graphReadMasks(&m->g, out, n_masks);
    return 0;
}

void yolo_close(yolo_model* m) {
    if (m == NULL) return;
    graphFree(&m->g);
    free(m->outHost);
    free(m->anchorIdx);
    free(m->boxHost);
    free(m);
}

const char* yolo_last_error(void) {
    return g_lastError;
}

const char* yolo_names(yolo_model* m) {
    if (m == NULL || m->g.namesValue == NULL) return "";
    return m->g.namesValue;
}
