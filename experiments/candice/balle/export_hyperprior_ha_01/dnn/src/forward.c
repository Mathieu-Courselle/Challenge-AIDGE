
#include <stdint.h>

#include "include/forward.h"

// Layer & memory configurations

#include "include/parameters/data_4_bias.h"
#include "include/parameters/data_0_weight.h"
#include "include/parameters/data_4_weight.h"
#include "include/parameters/data_0_bias.h"
#include "include/parameters/data_2_weight.h"
#include "include/parameters/data_2_bias.h"
#include "stddef.h"

// Memory block
static unsigned char mem[20992];

void model_forward (const float* data_0_Conv_input_0,float** data_4_Conv_output_0_ptr)
{
    
    // data_0_Conv
    float *data_0_Conv_output_0 = (float*) (mem + 0);
    {
        

        float (*data_0_Conv_output_0_v)[1][128][4][4] = (float(*)[1][128][4][4]) (mem + 0);
        float (*data_0_Conv_input_0_v)[1][192][4][4] = (float(*)[1][192][4][4]) (data_0_Conv_input_0);
        float (*data_0_weight_output_0_v)[128][192][3][3] = (float(*)[128][192][3][3]) (data_0_weight_output_0);
        float (*data_0_bias_output_0_v)[128] = (float(*)[128]) (data_0_bias_output_0);

        // Conv2D (inputs: 6, outputs 1) with
        // - Input data_0_Conv_input_0_v[1,192,4,4]
        // - Input (weights) data_0_weight_output_0_v[128,192,3,3]
        // - Input (bias) data_0_bias_output_0_v[128]
        // - Output data_0_Conv_output_0_v[1,128,4,4]
        // - Stride [1, 1]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 4; ++m) {
                    for (size_t n = 0; n < 4; ++n) {
                        
                        float sum = (*data_0_bias_output_0_v)[c];
                        
                        for (size_t i = 0; i < 192; ++i) {
                            for (size_t h = 0; h < 3; ++h) {
                                for (size_t w = 0; w < 3; ++w) {
                                    size_t ii = m*1 + h*1; 
                                    size_t jj = n*1 + w*1; 
                                    if (ii < 1 || jj < 1) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*data_0_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 1 < 4 && jj - 1 < 4) {
                                        const float input = (*data_0_Conv_input_0_v)[b][i][ii - 1][jj - 1];
                                        const float weight = (*data_0_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 1 + 4 + 1) && (jj < 1 + 4 + 1)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*data_0_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*data_0_Conv_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    
    // data_1_Relu

    //  Element-wise RELU activation
    float* data_1_Relu_output_0 = (float*) (mem + 8192);
    {
        for (unsigned int i = 0; i < 2048; ++i)
        {
            data_1_Relu_output_0[i] = (data_0_Conv_output_0[i] > 0) ? data_0_Conv_output_0[i] : 0;
        }
    }


    
    // data_2_Conv
    float *data_2_Conv_output_0 = (float*) (mem + 16384);
    {
        

        float (*data_2_Conv_output_0_v)[1][128][2][2] = (float(*)[1][128][2][2]) (mem + 16384);
        float (*data_1_Relu_output_0_v)[1][128][4][4] = (float(*)[1][128][4][4]) (data_1_Relu_output_0);
        float (*data_2_weight_output_0_v)[128][128][5][5] = (float(*)[128][128][5][5]) (data_2_weight_output_0);
        float (*data_2_bias_output_0_v)[128] = (float(*)[128]) (data_2_bias_output_0);

        // Conv2D (inputs: 6, outputs 1) with
        // - Input data_1_Relu_output_0_v[1,128,4,4]
        // - Input (weights) data_2_weight_output_0_v[128,128,5,5]
        // - Input (bias) data_2_bias_output_0_v[128]
        // - Output data_2_Conv_output_0_v[1,128,2,2]
        // - Stride [2, 2]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 2; ++m) {
                    for (size_t n = 0; n < 2; ++n) {
                        
                        float sum = (*data_2_bias_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 5; ++h) {
                                for (size_t w = 0; w < 5; ++w) {
                                    size_t ii = m*2 + h*1; 
                                    size_t jj = n*2 + w*1; 
                                    if (ii < 2 || jj < 2) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*data_2_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 2 < 4 && jj - 2 < 4) {
                                        const float input = (*data_1_Relu_output_0_v)[b][i][ii - 2][jj - 2];
                                        const float weight = (*data_2_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 2 + 4 + 2) && (jj < 2 + 4 + 2)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*data_2_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*data_2_Conv_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    
    // data_3_Relu

    //  Element-wise RELU activation
    float* data_3_Relu_output_0 = (float*) (mem + 18432);
    {
        for (unsigned int i = 0; i < 512; ++i)
        {
            data_3_Relu_output_0[i] = (data_2_Conv_output_0[i] > 0) ? data_2_Conv_output_0[i] : 0;
        }
    }


    
    // data_4_Conv
    float *data_4_Conv_output_0 = (float*) (mem + 20480);
    {
        

        float (*data_4_Conv_output_0_v)[1][128][1][1] = (float(*)[1][128][1][1]) (mem + 20480);
        float (*data_3_Relu_output_0_v)[1][128][2][2] = (float(*)[1][128][2][2]) (data_3_Relu_output_0);
        float (*data_4_weight_output_0_v)[128][128][5][5] = (float(*)[128][128][5][5]) (data_4_weight_output_0);
        float (*data_4_bias_output_0_v)[128] = (float(*)[128]) (data_4_bias_output_0);

        // Conv2D (inputs: 6, outputs 1) with
        // - Input data_3_Relu_output_0_v[1,128,2,2]
        // - Input (weights) data_4_weight_output_0_v[128,128,5,5]
        // - Input (bias) data_4_bias_output_0_v[128]
        // - Output data_4_Conv_output_0_v[1,128,1,1]
        // - Stride [2, 2]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 1; ++m) {
                    for (size_t n = 0; n < 1; ++n) {
                        
                        float sum = (*data_4_bias_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 5; ++h) {
                                for (size_t w = 0; w < 5; ++w) {
                                    size_t ii = m*2 + h*1; 
                                    size_t jj = n*2 + w*1; 
                                    if (ii < 2 || jj < 2) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*data_4_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 2 < 2 && jj - 2 < 2) {
                                        const float input = (*data_3_Relu_output_0_v)[b][i][ii - 2][jj - 2];
                                        const float weight = (*data_4_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 2 + 2 + 2) && (jj < 2 + 2 + 2)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*data_4_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*data_4_Conv_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    *data_4_Conv_output_0_ptr = data_4_Conv_output_0;
}
