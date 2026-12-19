// coreml_bridge.h - plain C interface to coreml_bridge.mm (the Core ML
// backends: Neural Engine, GPU, CPU). Planes are float32, (batch, 17, 8, 8).
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Which processor Core ML may use (beside the CPU, which it can always fall
// back to).
enum { CML_ANE = 0, CML_GPU = 1, CML_CPU = 2 };

// Load b{N}.mlpackage for each N in `batches` from `dir`. One handle serves
// one thread at a time; load another handle for another thread.
void *cml_load(const char *dir, const int *batches, int count, int units,
               char *err, int err_size);
void cml_free(void *handle);

// Raw outputs: all policy logits (batch, 4672) and values (batch).
int cml_predict(void *handle, const float *planes, int batch,
                float *policy_out, float *value_out);

// Only the logits that are wanted. Board i's policy indices are
// idx[offs[i] .. offs[i + 1]); its logits go to the same places in
// logits_out. Saves copying the full 4,672-wide rows out of Core ML.
int cml_predict_gather(void *handle, const float *planes, int batch,
                       const int *idx, const int *offs,
                       float *logits_out, float *value_out);

// The original names, for the Neural Engine.
void *ane_load(const char *dir, const int *batches, int count, char *err, int err_size);
int ane_predict(void *handle, const float *planes, int batch,
                float *policy_out, float *value_out);

#ifdef __cplusplus
}
#endif
