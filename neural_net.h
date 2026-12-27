#ifndef NN_IMPLEMENTATION
#define NN_IMPLEMENTATION

#include <stdio.h>
#include <stdlib.h>

#include "matrix.h"
#include "dataset.h"
#include "loss_functions.h"
#include "activation_functions.h"

typedef struct{
    int neuron_count;
    float (*actvn_fn)(float);
    FloatMatrix2D *neuron_outputs;  // Y = f(WX + B)
    FloatMatrix2D *input_mtrx;  // propagated from previous layer ( = original input for first layer)
    FloatMatrix2D *weight_mtrx; 
    FloatMatrix2D *bias_mtrx;   // vector (cols = 1)  
    FloatMatrix2D *grad_weights;
    FloatMatrix2D *grad_biases;
}NeuronLayer;

#define MAX_NUM_OF_LAYERS 50

typedef struct{
    int layers_count;
    int total_parameters_count;
    NeuronLayer layers[MAX_NUM_OF_LAYERS];
}NeuralNet;

NeuralNet *create_new_nn(){
    NeuralNet *nn = malloc(sizeof(NeuralNet));
    nn->layers_count = 0;
    nn->total_parameters_count = 0;
    return nn;
}

void add_layer(NeuralNet *net, int neuron_count, ActivationFunction actv_fn){
    
    if(net->layers_count == 0){
        net->layers_count = 1;
    }
    
    if(net->layers_count < MAX_NUM_OF_LAYERS){
        NeuronLayer *nl = malloc(sizeof(NeuronLayer));
        nl->neuron_count = neuron_count;
        switch(actv_fn){
            case RELU:
            nl->actvn_fn = relu;
            break;
            case SIGMOID: 
            nl->actvn_fn = sigmoid;
            break;
            default: fprintf(stderr, "Invalid activation function chosen.\n");
            exit(1);
        }
        
        int prev_layer_neuron_cnt = net->layers_count - 1;
        nl->input_mtrx = create_2d_flt_mtrx(prev_layer_neuron_cnt, 1);  // will get values from previous layer during forward pass
        nl->weight_mtrx = create_2d_flt_mtrx(neuron_count, prev_layer_neuron_cnt);
        fill_random_weights(nl->weight_mtrx);
        nl->bias_mtrx = create_2d_flt_mtrx(neuron_count, 1);
        clear_values(nl->bias_mtrx);

        nl->grad_weights = create_2d_flt_mtrx(neuron_count, prev_layer_neuron_cnt);
        clear_values(nl->grad_weights);
        nl->grad_biases = create_2d_flt_mtrx(neuron_count, 1);
        clear_values(nl->grad_biases);

        net->total_parameters_count += neuron_count * (prev_layer_neuron_cnt + 1);
        net->layers_count++;
    }
    else{
        fprintf(stderr, "Maximum number of layers for the neural network reached.\n");
        exit(1);
    }
}

void feed_input(NeuralNet *net, Dataset *ds){
    flatten_to_1D(ds->input_matrix);
    net->layers[0].input_mtrx = ds->input_matrix;        
}

void fwd_pass(NeuralNet *net){
    int layers_cnt = net->layers_count;
    
    for(int l = 0; l < layers_cnt - 1; l++){
        net->layers[l].neuron_outputs = 
            add_mtrcs(multiply_mtrcs(net->layers[l].weight_mtrx, net->layers[l].input_mtrx),
                    net->layers[l].bias_mtrx);
        apply_fn(net->layers[l].neuron_outputs, net->layers[l].actvn_fn);
        if(l < layers_cnt - 1)
            net->layers[l + 1].input_mtrx = net->layers[l].neuron_outputs;  // output for layer L = input for layer L + 1
    }
}

void compute_grad(NeuronLayer *layer){

}

void back_prop(NeuralNet *net, LossFunction loss_func_type, Dataset *ds){
    float (*loss_fn)(FloatMatrix2D *true_labels, FloatMatrix2D *predictions);
    switch(loss_func_type){
        case MEAN_SQ_ERR: 
            loss_fn = mse_loss;
        break;
        case MEAN_ABS_ERR:
            loss_fn = mae_loss;
        break;
        case BINARY_CROSS_ENTROPY:
            loss_fn = bce_loss;
        break;
        default: {
            fprintf(stderr, "Invalid loss function type.\n");
            exit(1);
        }
    }

    float total_cost = loss_fn(ds->output_matrix, net->layers[net->layers_count - 1].neuron_outputs);
    


}

void gradient_descent(NeuralNet *net){

}

int main(){

    return 0;
}

#endif