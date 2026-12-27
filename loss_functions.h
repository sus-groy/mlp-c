#ifndef LOSS_FUNCTIONS_IMPLEMENTATION
#define LOSS_FUNCTIONS_IMPLEMENTATION

#include "matrix.h"
#include <math.h>

typedef enum{
    MEAN_SQ_ERR = 0,
    MEAN_ABS_ERR,
    BINARY_CROSS_ENTROPY
}LossFunction;

float mse_loss(FloatMatrix2D *expected_output_vector, FloatMatrix2D *actual_output_vector);
float mae_loss(FloatMatrix2D *expected_output_vector, FloatMatrix2D *actual_output_vector);
float bce_loss(FloatMatrix2D *expected_output_vector, FloatMatrix2D *actual_output_vector);
// ^ available loss functions

float mse_slope_wrt_pred(float prediction, float true_label);
float mae_slope_wrt_pred(float prediction, float true_label);
float bce_slope_wrt_pred(float prediction, float true_label);
// ^ respective derivatives with respected to predicted value
// MUST NORMALISE BY DIVIDING BY BATCH SIZE


float mse_loss(FloatMatrix2D *expected_output_vector, FloatMatrix2D *actual_output_vector){
    if(expected_output_vector->rows != actual_output_vector->rows){
        fprintf(stderr, "Can't compute square error as dimensions are not same.\n");
        exit(1);
    }

    float total_error = 0.0f;
    for(int i = 0; i < actual_output_vector->rows; i++){
        float err = get_val(expected_output_vector, i, 0) - get_val(actual_output_vector, i, 0);
        total_error += err * err;
    }
    return total_error / actual_output_vector->rows;
}

float mse_slope_wrt_pred(float prediction, float true_label){
    return 2 * (prediction - true_label);
}

float mae_loss(FloatMatrix2D *expected_output_vector, FloatMatrix2D *actual_output_vector){
    if(expected_output_vector->rows != actual_output_vector->rows){
        fprintf(stderr, "Can't compute square error as dimensions are not same.\n");
        exit(1);
    }

    float total_error = 0.0f;
    for(int i = 0; i < actual_output_vector->rows; i++)
        total_error += fabs(get_val(expected_output_vector, i, 0) - get_val(actual_output_vector, i, 0));
    return total_error / actual_output_vector->rows;
}

float mae_slope_wrt_pred(float prediction, float true_label){
    return prediction > true_label ? 1.0f : -1.0f;
}

float bce_loss(FloatMatrix2D *expected_output_vector, FloatMatrix2D *actual_output_vector){
    if(expected_output_vector->rows != actual_output_vector->rows){
        fprintf(stderr, "Can't compute square error as dimensions are not same.\n");
        exit(1);
    }

    float total_error = 0.0f;
    for(int i = 0; i < actual_output_vector->rows; i++){
        float true_label = get_val(expected_output_vector, i, 0);
        float predicted = get_val(actual_output_vector, i, 0);
        total_error += true_label * log(predicted) + (1 - true_label) * log(1 - predicted);
    }
    return total_error / actual_output_vector->rows;
}

float bce_slope_wrt_pred(float prediction, float true_label){
    return (true_label - prediction) / (prediction * (1 - prediction));
}

#endif