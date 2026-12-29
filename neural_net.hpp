#ifndef NN_IMPLEMENTATION
#define NN_IMPLEMENTATION

#include <stdio.h>
#include <stdlib.h>
#include <algorithm>

#include "matrix.hpp"
#include "dataset.hpp"
#include "loss_functions.hpp"
#include "activation_functions.hpp"


struct NeuronLayer{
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
};

#define MAX_NUM_OF_LAYERS 50

class Optimizer;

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
        
        if(this->layers_count < MAX_NUM_OF_LAYERS){
            NeuronLayer &nl = layers[layers_count];
            nl = NeuronLayer();
            nl.neuron_count = neuron_count;
            max_neuron_cnt_in_a_lyr = neuron_count > max_neuron_cnt_in_a_lyr ? neuron_count : max_neuron_cnt_in_a_lyr; 
            nl.actvn_fn_type = actv_fn_type;
            if(layers_count > 0){
                int prev_layer_neuron_cnt = this->layers[layers_count - 1].neuron_count;
                nl.weight_mtrx = FloatMatrix2D(neuron_count, prev_layer_neuron_cnt);
                nl.grad_weights = FloatMatrix2D(neuron_count, prev_layer_neuron_cnt);
                this->total_parameters_count += neuron_count * (prev_layer_neuron_cnt + 1);
                nl.weight_mtrx.fill_random_values();
                nl.bias_mtrx = FloatMatrix2D(neuron_count, 1);
                nl.bias_mtrx.clear_values();
        
                nl.grad_weights.clear_values();
                nl.grad_biases = FloatMatrix2D(neuron_count, 1);
                nl.grad_biases.clear_values();
            }
    
            this->layers_count++;
        }
        else{
            fprintf(stderr, "Maximum number of layers for the neural network reached.\n");
            exit(1);
        }
    }

    void feed_input(FloatMatrix2D &true_labels){
        this->layers[0].neuron_outputs = true_labels;
    }

    void feed_input(Dataset &ds, int sample_number){
        feed_input(ds.input_vectors[sample_number]);
    }


    void fwd_pass(FloatMatrix2D &true_labels){
        feed_input(true_labels);

        for(int l = 1; l < layers_count; l++){
            this->layers[l].neuron_outputs = this->layers[l].weight_mtrx * this->layers[l - 1].neuron_outputs + this->layers[l].bias_mtrx;
            this->layers[l].activate();
        }
    }

    void fwd_pass(Dataset &ds, int sample_number){
        fwd_pass(ds.input_vectors[sample_number]);        
    }

    void display_outputs(){
        std::cout << "Final layer neuron outputs: \n" << this->layers[layers_count - 1].neuron_outputs;
    }

    void back_prop(LossFuncType loss_func_type, Dataset &ds, int sample_number){
        LossFunction loss_fn = get_loss_fn(loss_func_type);
        LossFuncSlopeAtPoint loss_fn_slope_wrt_a = get_loss_slope_fn(loss_func_type);
                
        FloatMatrix2D delta(max_neuron_cnt_in_a_lyr, 1);
        FloatMatrix2D gamma(max_neuron_cnt_in_a_lyr, 1);
        
        delta.rows = this->layers[layers_count - 1].neuron_count;
        delta.clear_values();

        for(int i = 0; i < this->layers[layers_count - 1].neuron_count; i++)
            delta[i,0] = loss_fn_slope_wrt_a(ds.output_vectors[sample_number][i, 0], this->layers[layers_count - 1].neuron_outputs[i, 0]);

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
    
    void optimiser_step(Optimizer &opt);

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

    void train(int epochs, Dataset &ds, LossFuncType loss_fn_type, int batch_size, Optimizer &opt, float acceptable_loss_threshold){
        if(batch_size <= 0 || batch_size > ds.sample_count)
            throw std::runtime_error("Batch size must be between 1 and total number of samples in data set.\n");

        for(int ep = 0; ep < epochs; ep++){
            std:: cout << "\nStarting epoch " << ep << std::endl;
            // TODO: IMPLEMENT SHUFFLING OF SAMPLES
            int total_samples = 0;
            int correct_predictions = 0;
            int batch_number = 0;
            for(int curr_batch_start = 0; curr_batch_start < ds.sample_count; ){
                
                clear_gradients();
                int s = 0;
                float batch_loss = 0.0f;

                int actual_batch_size = std::min(batch_size, ds.sample_count - curr_batch_start);

                for(; s < actual_batch_size; s++){
                    int sample_number = curr_batch_start + s;
                    fwd_pass(ds, sample_number);    
                    float sample_loss = get_loss_fn(loss_fn_type)(ds.output_vectors[sample_number], layers[layers_count - 1].neuron_outputs);
                    if(sample_loss < acceptable_loss_threshold)
                        correct_predictions++;
                    batch_loss += sample_loss;
                    back_prop(loss_fn_type, ds, curr_batch_start + s);
                    total_samples++;
                }

                scale_gradients(1.0 / actual_batch_size);
                optimiser_step(opt);

                std::cout << "Results for epoch " << ep << ": ";
                display_outputs();

                batch_loss /= actual_batch_size;
                std::cout << "\nMean loss for batch " << batch_number << " = " << batch_loss << std::endl;
                curr_batch_start += s;
                batch_number++;
            }
            std::cout << "Accuracy at epoch " << ep << " = " << (100.0f * correct_predictions / total_samples) << "%\n";
        }
    }

    FloatMatrix2D get_prediction(FloatMatrix2D &inputs){
        fwd_pass(inputs);
        return layers[layers_count - 1].neuron_outputs;
    }

};

#endif