#ifndef NN_IMPLEMENTATION
#define NN_IMPLEMENTATION

#include <stdio.h>
#include <stdlib.h>

#include "matrix.hpp"
#include "dataset.hpp"
#include "loss_functions.hpp"
#include "activation_functions.hpp"
#include "optimizers.hpp"

typedef struct{
    int neuron_count;
    ActivationFunctType actvn_fn_type;

    FloatMatrix2D weight_mtrx; 
    FloatMatrix2D bias_mtrx;   // vector (cols = 1)  
    FloatMatrix2D neuron_outputs;  // Y = f(WX + B); evaluated when .activate() is called
    
    FloatMatrix2D grad_weights;
    FloatMatrix2D grad_biases;

    // input matrix not required as it is propagated from previous layer's outputs
    // i.e. this->input_mtrx = prev_layer.neuron_outputs
    
    void activate(){
        this->neuron_outputs.apply_fn(get_actvn_fn(actvn_fn_type));
    }

}NeuronLayer;

#define MAX_NUM_OF_LAYERS 50

struct NeuralNet{
    private:
        int max_neuron_cnt_in_a_lyr;    // required for calculating max size of delta/gamma vectors in back prop

    public:

    int layers_count;
    int total_parameters_count;
    NeuronLayer layers[MAX_NUM_OF_LAYERS];


    NeuralNet(){
        this->layers_count = 0;
        this->total_parameters_count = 0;
        this->max_neuron_cnt_in_a_lyr = 0;
    }
    
    void add_layer(int neuron_count, ActivationFunctType actv_fn_type){
        
        if(this->layers_count == 0){
            this->layers_count = 1;
        }
        
        if(this->layers_count < MAX_NUM_OF_LAYERS){
            NeuronLayer &nl = layers[layers_count];
            nl = NeuronLayer();
            nl.neuron_count = neuron_count;
            max_neuron_cnt_in_a_lyr = neuron_count > max_neuron_cnt_in_a_lyr ? neuron_count : max_neuron_cnt_in_a_lyr; 
            nl.actvn_fn_type = actv_fn_type;
            int prev_layer_neuron_cnt = this->layers_count - 1;
            nl.weight_mtrx = FloatMatrix2D(neuron_count, prev_layer_neuron_cnt);
            nl.weight_mtrx.fill_random_values();
            nl.bias_mtrx = FloatMatrix2D(neuron_count, 1);
            nl.bias_mtrx.clear_values();
    
            nl.grad_weights = FloatMatrix2D(neuron_count, prev_layer_neuron_cnt);
            nl.grad_weights.clear_values();
            nl.grad_biases = FloatMatrix2D(neuron_count, 1);
            nl.grad_biases.clear_values();
    
            this->total_parameters_count += neuron_count * (prev_layer_neuron_cnt + 1);
            this->layers_count++;
        }
        else{
            fprintf(stderr, "Maximum number of layers for the neural network reached.\n");
            exit(1);
        }
    }

    void feed_input(Dataset &ds, int sample_number){
        this->layers[0].neuron_outputs = this->layers[0].weight_mtrx * ds.input_vectors[sample_number] + this->layers[0].bias_mtrx;
        this->layers[0].activate();
    }


    /* need to call feed_input(Dataset) before this operation */    
    void fwd_pass(){

        int layers_cnt = this->layers_count;

        for(int l = 1; l < layers_cnt - 1; l++){
            this->layers[l].neuron_outputs = this->layers[l].weight_mtrx * this->layers[l - 1].neuron_outputs + this->layers[l].bias_mtrx;
            this->layers[l].activate();
        }
    }

    void display_outputs(Dataset &ds, LossFuncType loss_func_type){
        std::cout << "Final layer neuron outputs: \n" << this->layers[layers_count - 1].neuron_outputs;
    }
    
    void display_loss(Dataset &ds, LossFuncType loss_func_type){
        std::cout << "Loss calculated: " << get_loss_fn(loss_func_type)(ds, this->layers[layers_count - 1].neuron_outputs);
    }
    
    void back_prop(LossFuncType loss_func_type, Dataset &ds, int sample_number){
        LossFunction loss_fn;
        LossFuncSlopeAtPoint loss_fn_slope_wrt_a;
                
        FloatMatrix2D delta(max_neuron_cnt_in_a_lyr, 1);
        FloatMatrix2D gamma(max_neuron_cnt_in_a_lyr, 1);
        
        delta.rows = this->layers[layers_count - 1].neuron_count;
        delta.clear_values();

        for(int i = 0; i < this->layers[layers_count - 1].neuron_count; i++)
            delta[i,0] = loss_fn_slope_wrt_a(ds.get_outputs(sample_number)[i, 0], this->layers[layers_count - 1].neuron_outputs[i, 0]);

        for(int l = this->layers_count - 1; l >= 1; l--){
            ActivationDerivative actvn_drv = get_actvn_derv(this->layers[l].actvn_fn_type);

            gamma.rows = this->layers[l].neuron_count;
            gamma.clear_values();
            for(int k = 0; k < this->layers[l].neuron_count; k++)
                gamma[k, 0] = delta[k, 0] * actvn_drv(this->layers[l].neuron_outputs[k, 0]);
            this->layers[l].grad_weights += gamma.post_multiply_transpose_of(this->layers[l - 1].neuron_outputs);
            this->layers[l].grad_biases += gamma;        // !! NEED TO ACTUALLY BYTE COPY
            delta = gamma.pre_mutiply_transpose_of(this->layers[l].weight_mtrx);
        }
    }
    
    void optimiser_step(Optimizer &opt){
        opt.gradient_descent((*this));
    }

    void clear_gradients(){
        for(int l = 0; l < layers_count; l++){
            layers[l].grad_weights.clear_values();
            layers[l].grad_biases.clear_values();
        }
    }

    void scale_gradients(float scale){
        for(int l = 0; l < layers_count; l++){
            layers[l].grad_weights *= scale;
            layers[l].grad_biases *= scale;
        }
    }

    void train(int epochs, Dataset &ds, LossFuncType loss_fn_type, int batch_size, Optimizer &opt){
        if(batch_size > ds.sample_count)
            throw std::runtime_error("Batch size can't be more than total number of samples in data set.\n");

        int curr_sample_start = 0;
        for(int ep = 0; ep < epochs; ep++){

            clear_gradients();
            int s = 0;
            for(; s < batch_size; s++){
                feed_input(ds, curr_sample_start + s);                
                fwd_pass();
                back_prop(loss_fn_type, ds, curr_sample_start + s);
            }
            scale_gradients(1.0 / batch_size);
            optimiser_step(opt);

            std::cout << "Results for epoch " << ep << ": ";
            display_outputs(ds, loss_fn_type);
            display_loss(ds, loss_fn_type);
            
            curr_sample_start += s;
        }
    }
};

#endif