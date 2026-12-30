#ifndef LOSS_FUNCTIONS_IMPLEMENTATION
#define LOSS_FUNCTIONS_IMPLEMENTATION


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

typedef float (*LossFunction)(FloatMatrix2D &true_labels, FloatMatrix2D &predictions);
typedef float (*LossFuncSlopeAtPoint)(float true_label, float prediction);

LossFunction get_loss_fn(LossFuncType loss_fn_type);
LossFuncSlopeAtPoint get_loss_slope_fn(LossFuncType loss_fn_type);

#endif