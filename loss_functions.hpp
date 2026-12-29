#ifndef LOSS_FUNCTIONS_IMPLEMENTATION
#define LOSS_FUNCTIONS_IMPLEMENTATION

#include "matrix.hpp"
#include <math.h>
#include "dataset.hpp"

typedef enum{
    MEAN_SQ_ERR = 0,
    MEAN_ABS_ERR,
    BINARY_CROSS_ENTROPY
}LossFuncType;

float mse_loss(FloatMatrix2D &expected_output_vector, FloatMatrix2D &actual_output_vector);
float mae_loss(FloatMatrix2D &expected_output_vector, FloatMatrix2D &actual_output_vector);
float bce_loss(FloatMatrix2D &expected_output_vector, FloatMatrix2D &actual_output_vector);
// ^ available loss functions

float mse_slope_wrt_pred(float true_label, float prediction);
float mae_slope_wrt_pred(float true_label, float prediction);
float bce_slope_wrt_pred(float true_label, float prediction);
// ^ respective derivatives
// MUST NORMALISE BY DIVIDING BY BATCH SIZE


float mse_loss(FloatMatrix2D &true_labels, FloatMatrix2D &predictions){
    if(true_labels.rows != predictions.rows){
        throw std::runtime_error("True labels' and predictions' vector lengths don't match.\n");
    }

    float sample_total_error = 0.0f;

    for(int i = 0; i < true_labels.rows; i++){  // number of output values is constant ( == number of neurons in last layer)
        float err = true_labels[i, 0] - predictions[i, 0];
        sample_total_error += err * err;
    }
    return sample_total_error / true_labels.rows;
}

float mse_slope_wrt_pred(float true_label, float prediction){
    return 2 * (prediction - true_label);
}

float mae_loss(FloatMatrix2D &true_labels, FloatMatrix2D &predictions){
    if(true_labels.rows != predictions.rows){
        throw std::runtime_error("True labels' and predictions' vector lengths don't match.\n");
    }

    float sample_total_error = 0.0f;

    for(int i = 0; i < true_labels.rows; i++){  // number of output values is constant ( == number of neurons in last layer)
        float err = true_labels[i, 0] - predictions[i, 0];
        sample_total_error += fabs(err);
    }
    return sample_total_error / true_labels.rows;
}

float mae_slope_wrt_pred(float true_label, float prediction){
    return prediction > true_label ? 1.0f : -1.0f;
}

float bce_loss(FloatMatrix2D &true_labels, FloatMatrix2D &predictions){
    if(true_labels.rows != predictions.rows){
        throw std::runtime_error("True labels' and predictions' vector lengths don't match.\n");
    }

    float sample_total_error = 0.0f;

    for(int i = 0; i < true_labels.rows; i++){  // number of output values is constant ( == number of neurons in last layer)
        float true_label = true_labels[i, 0];
        float predicted = predictions[i, 0];
        sample_total_error += true_label * log(predicted) + (1 - true_label) * log(1 - predicted);
    }
    return sample_total_error / true_labels.rows;
}

float bce_slope_wrt_pred(float true_label, float prediction){
    return (prediction - true_label) / (prediction * (1 - prediction));
}


typedef float (*LossFunction)(FloatMatrix2D &true_labels, FloatMatrix2D &predictions); 

LossFunction get_loss_fn(LossFuncType loss_fn_type){
    
    switch(loss_fn_type){
            case MEAN_SQ_ERR: 
                return mse_loss;
            break;
            case MEAN_ABS_ERR:
                return mae_loss;
            break;
            case BINARY_CROSS_ENTROPY:
                return bce_loss;
            break;
            default: throw std::runtime_error("Invalid loss function type.\n");
        }

}

typedef float (*LossFuncSlopeAtPoint)(float true_label, float prediction);

LossFuncSlopeAtPoint get_loss_slope_fn(LossFuncType loss_fn_type){
    switch(loss_fn_type){
        case MEAN_SQ_ERR: 
            return mse_slope_wrt_pred;
        break;
        case MEAN_ABS_ERR:
            return mae_slope_wrt_pred;
        break;
        case BINARY_CROSS_ENTROPY:
            return bce_slope_wrt_pred;
        break;
        default:
            throw std::runtime_error("Invalid loss slope type type.\n");
    }
}

#endif