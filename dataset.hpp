#ifndef DATASET_IMPLEMENTATION
#define DATASET_IMPLEMENTATION 

#include <stdio.h>
#include <stdlib.h>
#include "matrix.hpp"


typedef enum{
    OR = 0, 
    AND,
    NOT,
    XOR,
    XNOR
}LogicGateType;

struct Dataset{

    int sample_count;
    int inputs_per_sample;
    int outputs_per_sample;

    FloatMatrix2D *input_vectors;  // array of input vectors
    FloatMatrix2D *output_vectors;    // array of output vectors

    Dataset(){
        this->sample_count = -1;    // empty/invalid state
        this->inputs_per_sample = -1;
        this->outputs_per_sample = -1;
        this->input_vectors = nullptr;
        this->output_vectors = nullptr;
    }

    Dataset(const Dataset &ds){
        this->sample_count = ds.sample_count;
        this->inputs_per_sample = ds.inputs_per_sample;
        this->outputs_per_sample = ds.outputs_per_sample;
        
        this->input_vectors = new FloatMatrix2D[sample_count];
        this->output_vectors = new FloatMatrix2D[sample_count];

        for(int i = 0; i < sample_count; i++){
            this->input_vectors[i] = ds.input_vectors[i];
            this->output_vectors[i] = ds.output_vectors[i];
        }
    }

    void operator=(const Dataset &ds){
        this->sample_count = ds.sample_count;
        this->inputs_per_sample = ds.inputs_per_sample;
        this->outputs_per_sample = ds.outputs_per_sample;
        
        delete[] this->input_vectors;
        delete[] this->output_vectors;
        
        this->input_vectors = new FloatMatrix2D[sample_count];
        this->output_vectors = new FloatMatrix2D[sample_count];

        for(int i = 0; i < sample_count; i++){
            this->input_vectors[i] = ds.input_vectors[i];
            this->output_vectors[i] = ds.output_vectors[i];
        }

    }

    Dataset(LogicGateType gate_type, int var_count){
        // for logic gates, input vector for a sample is one dimensional, output vector is one number (1 x 1 FloatMatrix2D)

        this->inputs_per_sample = var_count;
        this->outputs_per_sample = 1;

        int combinations = 1 << var_count;
        this->sample_count = combinations;
        this->input_vectors = new FloatMatrix2D[sample_count];
        this->output_vectors = new FloatMatrix2D[sample_count];

        for(int i = 0; i < sample_count; i++){
            this->input_vectors[i] = FloatMatrix2D(var_count, 1);
            this->input_vectors[i].clear_values();
            this->output_vectors[i] = FloatMatrix2D(1, 1);
            this->output_vectors[i].clear_values();
        }

        for(int i = 0; i < combinations; i++)
            for(int j = 0; j < var_count; j++)
                input_vectors[i][j, 0] = (i >> (var_count - 1 - j)) & 1;
        // ^ construct input vectors for samples

        for(int i = 0; i < combinations; i++)
            switch(gate_type){
                case OR:
                    output_vectors[i][0,0] = 0;
                    for(int j = 0; j < var_count; j++)
                        if(input_vectors[i][j, 0] == 1){
                            output_vectors[i][0,0] = 1;
                            break;
                        }
                break;

                case AND:
                    output_vectors[i][0,0] = 1;
                    for(int j = 0; j < var_count; j++)
                        if(input_vectors[i][j, 0] == 0){
                            output_vectors[i][0, 0] = 0;
                            break;
                        }
                break;

                case NOT:
                    output_vectors[0][0,0] = !input_vectors[0][0, 0]; // only one input and output
                break;
                case XOR:{

                    int true_count = 0;
                    for(int j = 0; j < var_count; j++)
                    if(input_vectors[i][j, 0] == 1)
                    true_count++;
                    output_vectors[i][0, 0] = true_count % 2;
                }
                    break;
                case XNOR:{
                    int true_count = 1;
                    for(int j = 0; j < var_count; j++)
                        if(input_vectors[i][j, 0] == 1)
                            true_count++;
                    output_vectors[i][0,0] = true_count % 2;
                }
                break;
            }
    }


    ~Dataset(){
        delete[] input_vectors;
        delete[] output_vectors;
    }
};
#endif