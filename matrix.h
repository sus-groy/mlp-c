#ifndef MATRIX_IMPLEMENTATION
#define MATRIX_IMPLEMENTATION

#include <stdio.h>
#include <stdlib.h>

typedef struct{
    int rows;   //value not dynamic
    int cols;    // value not dynamic
    float *buf;     // buffer is linear, access using get_val/set_val(FlatMatrix2D, i, j)
}FloatMatrix2D; 

FloatMatrix2D *create_2d_flt_mtrx(int rows, int cols){
    FloatMatrix2D *flt_mtrx = (FloatMatrix2D *)(sizeof(FloatMatrix2D));
    flt_mtrx->rows = rows;
    flt_mtrx->cols = cols;
    flt_mtrx->buf = (float *)malloc(rows * cols * sizeof(float));
    return flt_mtrx;
}

void clear_values(FloatMatrix2D *flt_mtrx){
    for(int i = 0; i < flt_mtrx->rows; i++)
        for(int j = 0; j < flt_mtrx->cols; j++)
            set_val(flt_mtrx, i, j, 0);
}

float random_value(float limit) {
    float scale = (float)rand() / (float)RAND_MAX; // [0.0f, 1.0f]
    return (scale * 2.0f * limit) - limit;          // [-limit, limit]
}

void fill_random_values(FloatMatrix2D *flt_mtrx){
    for(int i = 0; i < flt_mtrx->rows; i++)
        for(int j = 0; j < flt_mtrx->cols; j++)
            set_val(flt_mtrx, i, j, random_weight(1));
}

inline float get_val(FloatMatrix2D *flt_mtrx, int i, int j){
    if(i < flt_mtrx->rows && j < flt_mtrx->cols)
        return flt_mtrx->buf[i * flt_mtrx->cols + j];
    else{
        fprintf(stderr, "Indices (%d, %d) out of bounds for row and column counts %d, %d.\n", i, j, flt_mtrx->rows, flt_mtrx->cols);
        exit(1);
    }
}

inline void set_val(FloatMatrix2D *flt_mtrx, int i, int j, float new_val){
    if(i < flt_mtrx->rows && j < flt_mtrx->cols)
        flt_mtrx->buf[i * flt_mtrx->cols + j] = new_val;
    else{
        fprintf(stderr, "Indices (%d, %d) out of bounds for row and column counts %d, %d.\n", i, j, flt_mtrx->rows, flt_mtrx->cols);
        exit(1);
    }
}

FloatMatrix2D *add_mtrcs(FloatMatrix2D *m1, FloatMatrix2D *m2){
    if(m1->rows == m2->rows && m1->cols == m2->cols){
        FloatMatrix2D *sum = create_2d_flt_mtrx(m1->rows, m1->cols);
        clear_values(sum);
        for(int i = 0; i < m1->rows; i++)
            for(int j = 0; j < m1->cols; j++)
                set_val(sum, i, j, get_val(m1, i, j) + get_val(m2, i, j));
        return sum;
    }
    else{
        fprintf(stderr, "Dimensions of matrices to be added are not same.\n");
        exit(1);
    }
}

/* Returns new float matrix m1 * m2 */
FloatMatrix2D *multiply_mtrcs(FloatMatrix2D *m1, FloatMatrix2D *m2){
    if(m1->cols != m2->rows){
        fprintf(stderr, "Matrices not compatible for multiplication.\n");
        exit(1);
    }
    FloatMatrix2D *product = create_2d_flt_mtrx(m1->rows, m2->cols);
    clear_values(product);  // to clear possible garbage values
    for(int i = 0; i < m1->rows; i++)
        for(int j = 0; j < m1->cols; j++){
            float acc = 0;
            for(int k = 0; k < m1->cols; k++)
                acc += get_val(m1, i, k) * get_val(m2, k, j);
            set_val(product, i, j, acc);
        }
    return product;
}

FloatMatrix2D *hadmard_product(FloatMatrix2D *m1, FloatMatrix2D *m2){
    if(!(m1->rows == m2->rows && m1->cols == m2->cols)){
        fprintf(stderr, "Matrices not compatible for multiplication.\n");
        exit(1);
    }
    FloatMatrix2D *product = create_2d_flt_mtrx(m1->rows, m2->cols);
    clear_values(product);  // to clear possible garbage values
    for(int i = 0; i < m1->rows; i++)
        for(int j = 0; j < m1->cols; j++)
            set_val(product, i, j, get_val(m1, i, j) * get_val(m2, i, j));
    return product;
}

void *apply_scale(FloatMatrix2D *mtrx, float scale){
    for(int i = 0; i < mtrx->rows; i++)
        for(int j = 0; j < mtrx->cols; j++)
            set_val(mtrx, i, j, get_val(mtrx, i, j) * scale);
}

void *apply_fn(FloatMatrix2D *flt_mtrx, float (*fn)(float)){
    for(int i = 0; i < flt_mtrx->rows; i++)
        for(int j = 0; j < flt_mtrx->cols; j++)
            set_val(flt_mtrx, i, j, fn(get_val(flt_mtrx, i, j)));
}

void *flatten_to_1D(FloatMatrix2D *flt_mtrx){
    flt_mtrx->rows *= flt_mtrx->cols;
    flt_mtrx->cols = 1;
}

#endif