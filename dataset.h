#ifndef DATASET_IMPLEMENTATION
#define DATASET_IMPLEMENTATION 

#include <stdio.h>
#include <stdlib.h>
#include "matrix.h"

typedef struct {
    int var_count;
    FloatMatrix2D *input_matrix;    // all parameters per training example
    FloatMatrix2D *output_matrix;   // single column only
}Dataset;

typedef enum{
    OR = 0, 
    AND,
    NOT,
    XOR
}LogicGateType;

Dataset *get_new_dataset(LogicGateType gate_type, int var_count){
    Dataset *ds = (Dataset *)malloc(sizeof(Dataset));
    int combinations = 1;
    combinations = 1 << var_count;  // 2 ^ var_count combinations
    
    // ^ contiguous block of memory for all 3 types of elements (pointers, inputs and outputs)
    
    ds->input_matrix = create_2d_flt_mtrx(var_count, combinations);
    ds->output_matrix = create_2d_flt_mtrx(1, combinations);

    for(int i = 0; i < combinations; i++)
        for(int j = 0; j < var_count; j++)
            set_val(ds->input_matrix, i, j, (i >> (var_count - 1 - j)) & 1);
    
    for(int i = 0; i < combinations; i++){
        switch(gate_type){
            case OR:
                set_val(ds->output_matrix, i, 0, 0);
                for(int j = 0; j < var_count; j++)
                    if(get_val(ds->output_matrix, i, j) == 1){
                        set_val(ds->output_matrix, i, 0, 1);
                        break;
                    }                    
            break;
            case AND:
                set_val(ds->output_matrix, i, 0, 1);
                for(int j = 0; j < var_count; j++)
                    if(get_val(ds->output_matrix, i, j) == 0){
                        set_val(ds->output_matrix, i, 0, 0);
                        break;
                    }
            break;
            case NOT:
                set_val(ds->output_matrix, 0, 0, !get_val(ds->output_matrix, 0, 0));
            break;
            case XOR:{
                int true_count = 0;    
                for(int j = 0; j < var_count; j++)
                    true_count += get_val(ds->output_matrix, i, j);
                set_val(ds->output_matrix, i, 0, true_count % 2);
            }
            break;
            default: fprintf(stderr, "Invalid gate type.\n");
                    exit(1);
        }
    }

    return ds;
}

#endif