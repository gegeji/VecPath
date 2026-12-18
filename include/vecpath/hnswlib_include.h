// Includes the vendored hnswlib (include/hnswlib/, unmodified) without its own compiler warnings.
#pragma once

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "hnswlib/hnswlib.h"
#pragma GCC diagnostic pop
