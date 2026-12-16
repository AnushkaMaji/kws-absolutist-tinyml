/* Class labels for absolutist keyword spotting.
   Order MUST match CLASSES = ['silence', 'unknown', 'never', 'none', 'all', 'must', 'only'] in the training notebook. */

#include "micro_features_micro_model_settings.h"

const char* kCategoryLabels[kCategoryCount] = {
    "silence",
    "unknown",
    "never",
    "none",
    "all",
    "must",
    "only",
};
