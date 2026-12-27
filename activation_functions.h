#ifndef ACTIVATION_FUNCTIONS_IMPLEMENTATION
#define ACTIVATION_FUNCTIONS_IMPLEMENTATION

#include <math.h>

float relu(float x){
    return x > 0? x : 0;
}

float relu_slope_wrt_x(float x){
    return x > 0? 1 : 0;
}

float sigmoid(float x){
    return 1 / (1 + exp(-x));
}

float sigmoid_slope_wrt_x(float x){
    float sigm = sigmoid(x);
    return sigm * (1 - sigm);
}

void softmax(NeuronLayer layer){
    float sum_exps = 0;
    for(int i = 0; i < layer.neuron_count; i++){
        set_val(layer.neuron_outputs, i, 0, exp(get_val(layer.neuron_outputs, i, 0)));
        sum_exps += get_val(layer.neuron_outputs, i, 0);
    }
    for(int i = 0; i < layer.neuron_count; i++)
        set_val(layer.neuron_outputs, i, 0, 1 / get_val(layer.neuron_outputs, i, 0));
}

typedef enum{
    RELU = 0,
    SIGMOID
}ActivationFunction;

#endif