// coreml_bridge.mm - runs the Citrus v2 net through Core ML, for v2cpp's
// "ane" backend and its lanes (Neural Engine, GPU, CPU). Objective-C++,
// because Core ML is only reachable from Objective-C or Swift; the rest of
// the engine sees the plain C interface in coreml_bridge.h.
//
// export_coreml.py writes one model per batch size (the Neural Engine only
// runs fixed shapes). A batch goes to the smallest model it fits, padded with
// empty boards; a batch bigger than the largest model is split. Each
// .mlpackage is compiled to .mlmodelc on first use and the result kept
// beside it, so later loads skip the compile.
//
// Each model keeps its own input and output arrays for the whole run: the
// planes are copied into the input array, and Core ML writes its outputs
// into the arrays it is handed (outputBackings) instead of allocating
// ~900 KB of fresh policy rows on every call. The caller then reads only the
// logits it needs straight out of them.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "coreml_bridge.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace {

const int PLANE = 17 * 64, POLICY = 4672;

struct Sized {
    int batch;
    MLModel *model;
    MLMultiArray *in;                      // (batch, 17, 8, 8) float32, ours
    MLDictionaryFeatureProvider *features; // {"planes": in}
    MLMultiArray *policy, *value;          // output arrays Core ML fills
    MLPredictionOptions *options;
};

struct CmlNet {
    std::vector<Sized> models;     // ascending batch size
};

MLModel *load_one(NSString *package, int units, std::string &err) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *compiled = [[package stringByDeletingPathExtension] stringByAppendingPathExtension:@"mlmodelc"];
    NSError *e = nil;
    BOOL fresh = NO;
    if ([fm fileExistsAtPath:compiled]) {
        NSDate *src = [[fm attributesOfItemAtPath:package error:nil] fileModificationDate];
        NSDate *dst = [[fm attributesOfItemAtPath:compiled error:nil] fileModificationDate];
        // a compiled model with no package beside it is used as it is
        fresh = !src || (dst && [dst compare:src] != NSOrderedAscending);
    }
    if (!fresh) {
        NSURL *tmp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:package] error:&e];
        if (!tmp) { err = std::string("compiling ") + package.UTF8String + ": " + e.localizedDescription.UTF8String; return nil; }
        [fm removeItemAtPath:compiled error:nil];
        if (![fm moveItemAtURL:tmp toURL:[NSURL fileURLWithPath:compiled] error:&e]) {
            err = std::string("saving compiled model: ") + e.localizedDescription.UTF8String;
            return nil;
        }
    }
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = units == CML_GPU ? MLComputeUnitsCPUAndGPU
                     : units == CML_CPU ? MLComputeUnitsCPUOnly
                     : MLComputeUnitsCPUAndNeuralEngine;
    MLModel *m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:compiled] configuration:cfg error:&e];
    if (!m) err = std::string("loading ") + compiled.UTF8String + ": " + e.localizedDescription.UTF8String;
    return m;
}

// Element i of an output array (float32, float16 or double) as a float.
struct Reader {
    const void *p = nullptr;
    MLMultiArrayDataType type = MLMultiArrayDataTypeFloat32;
    size_t count = 0;
    bool set(MLMultiArray *a) {
        if (!a) return false;
        type = a.dataType;
        count = (size_t)a.count;
        p = a.dataPointer;
        return p && (type == MLMultiArrayDataTypeFloat32 || type == MLMultiArrayDataTypeFloat16
                     || type == MLMultiArrayDataTypeDouble);
    }
    inline float at(size_t i) const {
        if (type == MLMultiArrayDataTypeFloat32) return ((const float *)p)[i];
        if (type == MLMultiArrayDataTypeFloat16) return (float)((const __fp16 *)p)[i];
        return (float)((const double *)p)[i];
    }
    void copy(float *out, size_t first, size_t n) const {
        if (type == MLMultiArrayDataTypeFloat32) std::memcpy(out, (const float *)p + first, n * sizeof(float));
        else for (size_t i = 0; i < n; ++i) out[i] = at(first + i);
    }
};

// One padded batch through the model that fits it. On success `pol` and
// `val` read the outputs, which stay valid until this handle's next call.
int run_model(Sized &use, const float *planes, int n, Reader &pol, Reader &val) {
    float *x = (float *)use.in.dataPointer;
    std::memcpy(x, planes, (size_t)n * PLANE * sizeof(float));
    if (n < use.batch)
        std::memset(x + (size_t)n * PLANE, 0, (size_t)(use.batch - n) * PLANE * sizeof(float));
    NSError *e = nil;
    id<MLFeatureProvider> out = [use.model predictionFromFeatures:use.features options:use.options error:&e];
    if (!out) return 2;
    if (!pol.set([out featureValueForName:@"policy"].multiArrayValue)
        || !val.set([out featureValueForName:@"value"].multiArrayValue)) return 3;
    if (pol.count < (size_t)use.batch * POLICY || val.count < (size_t)use.batch) return 3;
    return 0;
}

Sized *pick(CmlNet *h, int left) {
    for (Sized &s : h->models)
        if (s.batch >= left) return &s;
    return &h->models.back();
}

}  // namespace

extern "C" void *cml_load(const char *dir, const int *batches, int count, int units,
                          char *err, int err_size) {
    @autoreleasepool {
        auto *h = new CmlNet;
        NSFileManager *fm = [NSFileManager defaultManager];
        for (int i = 0; i < count; ++i) {
            NSString *pkg = [NSString stringWithFormat:@"%s/b%d.mlpackage", dir, batches[i]];
            NSString *compiled = [NSString stringWithFormat:@"%s/b%d.mlmodelc", dir, batches[i]];
            if (![fm fileExistsAtPath:pkg] && ![fm fileExistsAtPath:compiled]) continue;   // size not exported
            std::string e;
            MLModel *m = load_one(pkg, units, e);
            if (!m) {
                std::snprintf(err, err_size, "%s", e.c_str());
                delete h;
                return nullptr;
            }
            Sized s;
            s.batch = batches[i];
            s.model = m;
            NSError *ne = nil;
            s.in = [[MLMultiArray alloc] initWithShape:@[@(s.batch), @17, @8, @8]
                                              dataType:MLMultiArrayDataTypeFloat32 error:&ne];
            s.policy = [[MLMultiArray alloc] initWithShape:@[@(s.batch), @(POLICY)]
                                                  dataType:MLMultiArrayDataTypeFloat32 error:&ne];
            s.value = [[MLMultiArray alloc] initWithShape:@[@(s.batch)]
                                                 dataType:MLMultiArrayDataTypeFloat32 error:&ne];
            s.features = s.in ? [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"planes": s.in} error:&ne] : nil;
            if (!s.in || !s.features) {
                std::snprintf(err, err_size, "allocating the input for batch %d", s.batch);
                delete h;
                return nullptr;
            }
            s.options = [[MLPredictionOptions alloc] init];
            if (s.policy && s.value && !getenv("V2CPP_NO_BACKINGS"))
                s.options.outputBackings = @{@"policy": s.policy, @"value": s.value};
            h->models.push_back(s);
        }
        if (h->models.empty()) {
            std::snprintf(err, err_size, "no b{N}.mlpackage found in %s", dir);
            delete h;
            return nullptr;
        }
        std::sort(h->models.begin(), h->models.end(),
                  [](const Sized &a, const Sized &b) { return a.batch < b.batch; });
        // The first prediction on a model pays for its setup (on the GPU,
        // compiling the graph): do it now rather than in the first search.
        std::vector<float> zero((size_t)h->models.back().batch * PLANE, 0.0f);
        for (Sized &s : h->models) {
            @autoreleasepool {
                Reader pol, val;
                if (run_model(s, zero.data(), s.batch, pol, val)) {
                    std::snprintf(err, err_size, "the batch-%d model does not run", s.batch);
                    delete h;
                    return nullptr;
                }
            }
        }
        return h;
    }
}

extern "C" void cml_free(void *handle) {
    @autoreleasepool { delete (CmlNet *)handle; }
}

extern "C" int cml_predict(void *handle, const float *planes, int batch,
                           float *policy_out, float *value_out) {
    auto *h = (CmlNet *)handle;
    int done = 0;
    while (done < batch) {
        int left = batch - done;
        Sized *use = pick(h, left);
        int n = std::min(left, use->batch);
        @autoreleasepool {
            Reader pol, val;
            if (int rc = run_model(*use, planes + (size_t)done * PLANE, n, pol, val)) return rc;
            pol.copy(policy_out + (size_t)done * POLICY, 0, (size_t)n * POLICY);
            val.copy(value_out + done, 0, (size_t)n);
        }
        done += n;
    }
    return 0;
}

extern "C" int cml_predict_gather(void *handle, const float *planes, int batch,
                                  const int *idx, const int *offs,
                                  float *logits_out, float *value_out) {
    auto *h = (CmlNet *)handle;
    int done = 0;
    while (done < batch) {
        int left = batch - done;
        Sized *use = pick(h, left);
        int n = std::min(left, use->batch);
        @autoreleasepool {
            Reader pol, val;
            if (int rc = run_model(*use, planes + (size_t)done * PLANE, n, pol, val)) return rc;
            for (int i = 0; i < n; ++i) {
                size_t row = (size_t)i * POLICY;
                for (int k = offs[done + i]; k < offs[done + i + 1]; ++k)
                    logits_out[k] = pol.at(row + idx[k]);
            }
            val.copy(value_out + done, 0, (size_t)n);
        }
        done += n;
    }
    return 0;
}

extern "C" void *ane_load(const char *dir, const int *batches, int count, char *err, int err_size) {
    return cml_load(dir, batches, count, CML_ANE, err, err_size);
}

extern "C" int ane_predict(void *handle, const float *planes, int batch,
                           float *policy_out, float *value_out) {
    return cml_predict(handle, planes, batch, policy_out, value_out);
}
