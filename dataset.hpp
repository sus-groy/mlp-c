#ifndef DATASET_IMPLEMENTATION
#define DATASET_IMPLEMENTATION 

typedef enum{
    OR = 0, 
    AND,
    NOT,
    XOR,
    XNOR
}LogicGateType;

#include "matrix.hpp"

struct Dataset{

    int sample_count;
    int inputs_per_sample;
    int outputs_per_sample;

    FloatMatrix2D *input_vectors;  // array of input vectors
    FloatMatrix2D *output_vectors;    // array of output vectors

    Dataset();

    Dataset(const Dataset &ds);

    void operator=(const Dataset &ds);

    Dataset(LogicGateType gate_type, int var_count);

    ~Dataset();
};
#endif