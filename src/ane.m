#import <CoreML/CoreML.h>
#include "ane.h"

struct ane_model { void * m; };   // MLModel, retained

ane_model * ane_load(const char * path) { @autoreleasepool {
    MLModelConfiguration * cfg = [MLModelConfiguration new];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSError * err = nil;
    MLModel * m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(path)] configuration:cfg error:&err];
    if (!m) { fprintf(stderr, "ane: cannot load %s: %s\n", path, err.localizedDescription.UTF8String); return NULL; }
    ane_model * a = calloc(1, sizeof(*a));
    a->m = (__bridge_retained void *) m;
    return a;
} }

bool ane_run(ane_model * a, const float * x, float * y, int T, int K, int N) { @autoreleasepool {
    MLModel * m = (__bridge MLModel *) a->m;
    NSError * err = nil;
    MLMultiArray * xa = [[MLMultiArray alloc] initWithDataPointer:(void *) x shape:@[@(T), @(K)] dataType:MLMultiArrayDataTypeFloat32
                                                          strides:@[@(K), @1] deallocator:nil error:&err];
    MLMultiArray * ya = [[MLMultiArray alloc] initWithDataPointer:y shape:@[@(T), @(N)] dataType:MLMultiArrayDataTypeFloat32
                                                          strides:@[@(N), @1] deallocator:nil error:&err];
    MLDictionaryFeatureProvider * in = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{ @"x": xa } error:&err];
    MLPredictionOptions * opt = [MLPredictionOptions new];
    opt.outputBackings = @{ @"y": ya };
    id<MLFeatureProvider> o = [m predictionFromFeatures:in options:opt error:&err];
    if (!o) { fprintf(stderr, "ane: prediction failed: %s\n", err.localizedDescription.UTF8String); return false; }
    MLMultiArray * yo = [o featureValueForName:@"y"].multiArrayValue;
    if (yo.dataPointer != y) memcpy(y, yo.dataPointer, sizeof(float) * (size_t) T * N);   // not written in place
    return true;
} }

void ane_free(ane_model * a) {
    if (!a) return;
    CFRelease(a->m);
    free(a);
}
