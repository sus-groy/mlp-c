#ifndef ACTIVATION_FUNCTIONS_IMPLEMENTATION
#define ACTIVATION_FUNCTIONS_IMPLEMENTATION

#include <math.h>
#include <iostream>

float relu(float x){
    return x > 0? x : 0;
}

float relu_slope_wrt_x(float post_actvn_val){
    return post_actvn_val > 0? 1 : 0;
}

float sigmoid(float x){
    return 1 / (1 + exp(-x));
}

float sigmoid_slope_wrt_x(float post_actvn_val){
    return post_actvn_val * (1 - post_actvn_val);
}

// void softmax(NeuronLayer &layer){
//     float sum_exps = 0;
//     for(int i = 0; i < layer.neuron_count; i++){
//         set_val(layer.neuron_outputs, i, 0, exp(get_val(layer.neuron_outputs, i, 0)));
//         sum_exps += get_val(layer.neuron_outputs, i, 0);
//     }
//     for(int i = 0; i < layer.neuron_count; i++)
//         set_val(layer.neuron_outputs, i, 0, 1 / get_val(layer.neuron_outputs, i, 0));
// }

#include <stdexcept>

typedef enum{
    RELU = 0,
    SIGMOID
}ActivationFunctType;

typedef float (*ActivationFunction)(float pre_activation_value); 

ActivationFunction get_actvn_fn(ActivationFunctType actv_fn_type){
    
    switch(actv_fn_type){
            case RELU: 
                return relu;
            break;
            case SIGMOID:
                return sigmoid;
            break;
            default: throw std::runtime_error("Invalid loss function type.\n");
        }

}

typedef float (*ActivationDerivative)(float pre_actvn);    // da/dz

ActivationDerivative get_actvn_derv(ActivationFunctType actvn_fn_type){
    switch(actvn_fn_type){
        case RELU: 
            return relu_slope_wrt_x;
        break;
        case SIGMOID:
            return sigmoid_slope_wrt_x;
        break;
        default:
            throw std::runtime_error("Invalid loss slope type type.\n");
    }
}


#endif