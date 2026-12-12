#ifndef graph_h
#define graph_h

#include "dispatch.h"

typedef struct yolo_graph {
    session sess;
    buffer* buffers;
    char** bufferNames;
    int bufferCount;
    buffer* weights;
    char** weightNames;
    int weightCount;
    operation* ops;
    int opCount;
    operation* maskOps;
    int maskOpCount;
    int inputIndex;
    int outputIndex;
    int outChannels;
    int outAnchors;
    int outBoxes;
    int outClasses;
    int outTopk;
    int hasProto;
    int protoIndex;
    int protoChannels;
    int protoHeight;
    int protoWidth;
    int maskIndex;
    int maskCoeffIndex;
    int maskBoxIndex;
    int maxMasks;
    VkCommandPool uploadPool;
    VkCommandBuffer uploadCmd;
    char** onnxNames;
    int* onnxBuf;
    int* onnxOff;
    int onnxCount;
    char* namesValue;
} yolo_graph;

int graphLoad(yolo_graph* g, const char* onnxPath, const char* shaderDir);
void graphFree(yolo_graph* g);
void graphRun(yolo_graph* g, const float* input);
void graphRunLogged(yolo_graph* g, const float* input, const char* phase, int token);
void graphReadOutput(yolo_graph* g, float* out);
int graphReadTensor(yolo_graph* g, const char* onnxName, float* out, int* count);
void graphRunMasks(yolo_graph* g, const float* coeffs, const float* boxes, int nMasks);
void graphReadMasks(yolo_graph* g, unsigned char* out, int nMasks);

#endif
