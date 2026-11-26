
#include <stdint.h>

#include "include/forward.h"

// Layer & memory configurations

#include "include/parameters/data_1_beta.h"
#include "include/parameters/data_0_weight.h"
#include "include/parameters/data_2_weight.h"
#include "include/parameters/data_4_weight.h"
#include "math.h"
#include "include/parameters/data_2_bias.h"
#include "include/parameters/data_6_weight.h"
#include "include/parameters/data_0_bias.h"
#include "include/parameters/data_6_bias.h"
#include "include/parameters/data_1_gamma.h"
#include "include/parameters/data_3_beta.h"
#include "stddef.h"
#include "include/parameters/data_5_gamma.h"
#include "include/parameters/data_3_gamma.h"
#include "include/parameters/data_5_beta.h"
#include "include/parameters/data_4_bias.h"

// Memory block
static unsigned char mem[3452928];

void model_forward (const float* data_0_Conv_input_0,float** data_6_Conv_output_0_ptr)
{
    
    // data_0_Conv
    float *data_0_Conv_output_0 = (float*) (mem + 0);
    {
        

        float (*data_0_Conv_output_0_v)[1][128][32][32] = (float(*)[1][128][32][32]) (mem + 0);
        float (*data_0_Conv_input_0_v)[1][3][64][64] = (float(*)[1][3][64][64]) (data_0_Conv_input_0);
        float (*data_0_weight_output_0_v)[128][3][5][5] = (float(*)[128][3][5][5]) (data_0_weight_output_0);
        float (*data_0_bias_output_0_v)[128] = (float(*)[128]) (data_0_bias_output_0);

        // Conv2D (inputs: 6, outputs 1) with
        // - Input data_0_Conv_input_0_v[1,3,64,64]
        // - Input (weights) data_0_weight_output_0_v[128,3,5,5]
        // - Input (bias) data_0_bias_output_0_v[128]
        // - Output data_0_Conv_output_0_v[1,128,32,32]
        // - Stride [2, 2]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 32; ++m) {
                    for (size_t n = 0; n < 32; ++n) {
                        
                        float sum = (*data_0_bias_output_0_v)[c];
                        
                        for (size_t i = 0; i < 3; ++i) {
                            for (size_t h = 0; h < 5; ++h) {
                                for (size_t w = 0; w < 5; ++w) {
                                    size_t ii = m*2 + h*1; 
                                    size_t jj = n*2 + w*1; 
                                    if (ii < 2 || jj < 2) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*data_0_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 2 < 64 && jj - 2 < 64) {
                                        const float input = (*data_0_Conv_input_0_v)[b][i][ii - 2][jj - 2];
                                        const float weight = (*data_0_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 2 + 64 + 2) && (jj < 2 + 64 + 2)) {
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


    

    // data_1_Mul

    //  Element-wise multiplication between two input tensors, with broadcasting.
    float* data_1_Mul_output_0 = (float*) (mem + 524288);
    {
        // Element-wise multiplication with
        // - Input data_0_Conv_output_0[1,128,32,32] (broadcast from [1,128,32,32]) (var: data_0_Conv_output_0[131072])
        // - Input data_0_Conv_output_0[1,128,32,32] (broadcast from [1,128,32,32]) (var: data_0_Conv_output_0[131072])
        // - Output data_1_Mul_output_0[1,128,32,32] (var: data_1_Mul_output_0[131072])
        for (size_t i = 0; i < 131072; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = i;
        

            size_t ib = 0;
            
            ib = i;
        


            data_1_Mul_output_0[i] = data_0_Conv_output_0[ia] * data_0_Conv_output_0[ib];
        }
    }


    
    // data_1_Conv
    float *data_1_Conv_output_0 = (float*) (mem + 1048576);
    {
        

        float (*data_1_Conv_output_0_v)[1][128][32][32] = (float(*)[1][128][32][32]) (mem + 1048576);
        float (*data_1_Mul_output_0_v)[1][128][32][32] = (float(*)[1][128][32][32]) (data_1_Mul_output_0);
        float (*data_1_gamma_output_0_v)[128][128][1][1] = (float(*)[128][128][1][1]) (data_1_gamma_output_0);
        float (*data_1_beta_output_0_v)[128] = (float(*)[128]) (data_1_beta_output_0);

        // Conv2D (inputs: 3, outputs 1) with
        // - Input data_1_Mul_output_0_v[1,128,32,32]
        // - Input (weights) data_1_gamma_output_0_v[128,128,1,1]
        // - Input (bias) data_1_beta_output_0_v[128]
        // - Output data_1_Conv_output_0_v[1,128,32,32]
        // - Stride [1, 1]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 32; ++m) {
                    for (size_t n = 0; n < 32; ++n) {
                        
                        float sum = (*data_1_beta_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 1; ++h) {
                                for (size_t w = 0; w < 1; ++w) {
                                    size_t ii = m*1 + h*1; 
                                    size_t jj = n*1 + w*1; 
                                    if (ii < 0 || jj < 0) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*data_1_gamma_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 0 < 32 && jj - 0 < 32) {
                                        const float input = (*data_1_Mul_output_0_v)[b][i][ii - 0][jj - 0];
                                        const float weight = (*data_1_gamma_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 0 + 32 + 0) && (jj < 0 + 32 + 0)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*data_1_gamma_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*data_1_Conv_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    

    // data_1_Sqrt

    //  Element-wise sqrt
    float* data_1_Sqrt_output_0 = (float*) (mem + 1572864);
    {
        // Element-wise sqrt with
        // - Input data_1_Conv_output_0[1,128,32,32] (broadcast from [1,128,32,32]) (var: data_1_Conv_output_0[131072])
        // - Output data_1_Sqrt_output_0[1,128,32,32] (var: data_1_Sqrt_output_0[131072])
        for (size_t i = 0; i < 131072; ++i) {
            // Compute corresponding index in input 0 and input 1

            data_1_Sqrt_output_0[i] = sqrt(data_1_Conv_output_0[i]) ;
        }
    }


    

    // data_1_Div

    //  Element-wise division between two input tensors, with broadcasting.
    float* data_1_Div_output_0 = (float*) (mem + 2097152);
    {
        // Element-wise division with
        // - Input data_0_Conv_output_0[1,128,32,32] (broadcast from [1,128,32,32]) (var: data_0_Conv_output_0[131072])
        // - Input data_1_Sqrt_output_0[1,128,32,32] (broadcast from [1,128,32,32]) (var: data_1_Sqrt_output_0[131072])
        // - Output data_1_Div_output_0[1,128,32,32] (var: data_1_Div_output_0[131072])
        for (size_t i = 0; i < 131072; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = i;
        

            size_t ib = 0;
            
            ib = i;
        


            data_1_Div_output_0[i] = data_0_Conv_output_0[ia] / data_1_Sqrt_output_0[ib];
        }
    }


    
    // data_2_Conv
    float *data_2_Conv_output_0 = (float*) (mem + 2621440);
    {
        

        float (*data_2_Conv_output_0_v)[1][128][16][16] = (float(*)[1][128][16][16]) (mem + 2621440);
        float (*data_1_Div_output_0_v)[1][128][32][32] = (float(*)[1][128][32][32]) (data_1_Div_output_0);
        float (*data_2_weight_output_0_v)[128][128][5][5] = (float(*)[128][128][5][5]) (data_2_weight_output_0);
        float (*data_2_bias_output_0_v)[128] = (float(*)[128]) (data_2_bias_output_0);

        // Conv2D (inputs: 6, outputs 1) with
        // - Input data_1_Div_output_0_v[1,128,32,32]
        // - Input (weights) data_2_weight_output_0_v[128,128,5,5]
        // - Input (bias) data_2_bias_output_0_v[128]
        // - Output data_2_Conv_output_0_v[1,128,16,16]
        // - Stride [2, 2]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 16; ++m) {
                    for (size_t n = 0; n < 16; ++n) {
                        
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
                                    } else if (ii - 2 < 32 && jj - 2 < 32) {
                                        const float input = (*data_1_Div_output_0_v)[b][i][ii - 2][jj - 2];
                                        const float weight = (*data_2_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 2 + 32 + 2) && (jj < 2 + 32 + 2)) {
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


    

    // data_3_Mul

    //  Element-wise multiplication between two input tensors, with broadcasting.
    float* data_3_Mul_output_0 = (float*) (mem + 2752512);
    {
        // Element-wise multiplication with
        // - Input data_2_Conv_output_0[1,128,16,16] (broadcast from [1,128,16,16]) (var: data_2_Conv_output_0[32768])
        // - Input data_2_Conv_output_0[1,128,16,16] (broadcast from [1,128,16,16]) (var: data_2_Conv_output_0[32768])
        // - Output data_3_Mul_output_0[1,128,16,16] (var: data_3_Mul_output_0[32768])
        for (size_t i = 0; i < 32768; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = i;
        

            size_t ib = 0;
            
            ib = i;
        


            data_3_Mul_output_0[i] = data_2_Conv_output_0[ia] * data_2_Conv_output_0[ib];
        }
    }


    
    // data_3_Conv
    float *data_3_Conv_output_0 = (float*) (mem + 2883584);
    {
        

        float (*data_3_Conv_output_0_v)[1][128][16][16] = (float(*)[1][128][16][16]) (mem + 2883584);
        float (*data_3_Mul_output_0_v)[1][128][16][16] = (float(*)[1][128][16][16]) (data_3_Mul_output_0);
        float (*data_3_gamma_output_0_v)[128][128][1][1] = (float(*)[128][128][1][1]) (data_3_gamma_output_0);
        float (*data_3_beta_output_0_v)[128] = (float(*)[128]) (data_3_beta_output_0);

        // Conv2D (inputs: 3, outputs 1) with
        // - Input data_3_Mul_output_0_v[1,128,16,16]
        // - Input (weights) data_3_gamma_output_0_v[128,128,1,1]
        // - Input (bias) data_3_beta_output_0_v[128]
        // - Output data_3_Conv_output_0_v[1,128,16,16]
        // - Stride [1, 1]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 16; ++m) {
                    for (size_t n = 0; n < 16; ++n) {
                        
                        float sum = (*data_3_beta_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 1; ++h) {
                                for (size_t w = 0; w < 1; ++w) {
                                    size_t ii = m*1 + h*1; 
                                    size_t jj = n*1 + w*1; 
                                    if (ii < 0 || jj < 0) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*data_3_gamma_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 0 < 16 && jj - 0 < 16) {
                                        const float input = (*data_3_Mul_output_0_v)[b][i][ii - 0][jj - 0];
                                        const float weight = (*data_3_gamma_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 0 + 16 + 0) && (jj < 0 + 16 + 0)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*data_3_gamma_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*data_3_Conv_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    

    // data_3_Sqrt

    //  Element-wise sqrt
    float* data_3_Sqrt_output_0 = (float*) (mem + 3014656);
    {
        // Element-wise sqrt with
        // - Input data_3_Conv_output_0[1,128,16,16] (broadcast from [1,128,16,16]) (var: data_3_Conv_output_0[32768])
        // - Output data_3_Sqrt_output_0[1,128,16,16] (var: data_3_Sqrt_output_0[32768])
        for (size_t i = 0; i < 32768; ++i) {
            // Compute corresponding index in input 0 and input 1

            data_3_Sqrt_output_0[i] = sqrt(data_3_Conv_output_0[i]) ;
        }
    }


    

    // data_3_Div

    //  Element-wise division between two input tensors, with broadcasting.
    float* data_3_Div_output_0 = (float*) (mem + 3145728);
    {
        // Element-wise division with
        // - Input data_2_Conv_output_0[1,128,16,16] (broadcast from [1,128,16,16]) (var: data_2_Conv_output_0[32768])
        // - Input data_3_Sqrt_output_0[1,128,16,16] (broadcast from [1,128,16,16]) (var: data_3_Sqrt_output_0[32768])
        // - Output data_3_Div_output_0[1,128,16,16] (var: data_3_Div_output_0[32768])
        for (size_t i = 0; i < 32768; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = i;
        

            size_t ib = 0;
            
            ib = i;
        


            data_3_Div_output_0[i] = data_2_Conv_output_0[ia] / data_3_Sqrt_output_0[ib];
        }
    }


    
    // data_4_Conv
    float *data_4_Conv_output_0 = (float*) (mem + 3276800);
    {
        

        float (*data_4_Conv_output_0_v)[1][128][8][8] = (float(*)[1][128][8][8]) (mem + 3276800);
        float (*data_3_Div_output_0_v)[1][128][16][16] = (float(*)[1][128][16][16]) (data_3_Div_output_0);
        float (*data_4_weight_output_0_v)[128][128][5][5] = (float(*)[128][128][5][5]) (data_4_weight_output_0);
        float (*data_4_bias_output_0_v)[128] = (float(*)[128]) (data_4_bias_output_0);

        // Conv2D (inputs: 6, outputs 1) with
        // - Input data_3_Div_output_0_v[1,128,16,16]
        // - Input (weights) data_4_weight_output_0_v[128,128,5,5]
        // - Input (bias) data_4_bias_output_0_v[128]
        // - Output data_4_Conv_output_0_v[1,128,8,8]
        // - Stride [2, 2]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 8; ++m) {
                    for (size_t n = 0; n < 8; ++n) {
                        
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
                                    } else if (ii - 2 < 16 && jj - 2 < 16) {
                                        const float input = (*data_3_Div_output_0_v)[b][i][ii - 2][jj - 2];
                                        const float weight = (*data_4_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 2 + 16 + 2) && (jj < 2 + 16 + 2)) {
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


    

    // data_5_Mul

    //  Element-wise multiplication between two input tensors, with broadcasting.
    float* data_5_Mul_output_0 = (float*) (mem + 3309568);
    {
        // Element-wise multiplication with
        // - Input data_4_Conv_output_0[1,128,8,8] (broadcast from [1,128,8,8]) (var: data_4_Conv_output_0[8192])
        // - Input data_4_Conv_output_0[1,128,8,8] (broadcast from [1,128,8,8]) (var: data_4_Conv_output_0[8192])
        // - Output data_5_Mul_output_0[1,128,8,8] (var: data_5_Mul_output_0[8192])
        for (size_t i = 0; i < 8192; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = i;
        

            size_t ib = 0;
            
            ib = i;
        


            data_5_Mul_output_0[i] = data_4_Conv_output_0[ia] * data_4_Conv_output_0[ib];
        }
    }


    
    // data_5_Conv
    float *data_5_Conv_output_0 = (float*) (mem + 3342336);
    {
        

        float (*data_5_Conv_output_0_v)[1][128][8][8] = (float(*)[1][128][8][8]) (mem + 3342336);
        float (*data_5_Mul_output_0_v)[1][128][8][8] = (float(*)[1][128][8][8]) (data_5_Mul_output_0);
        float (*data_5_gamma_output_0_v)[128][128][1][1] = (float(*)[128][128][1][1]) (data_5_gamma_output_0);
        float (*data_5_beta_output_0_v)[128] = (float(*)[128]) (data_5_beta_output_0);

        // Conv2D (inputs: 3, outputs 1) with
        // - Input data_5_Mul_output_0_v[1,128,8,8]
        // - Input (weights) data_5_gamma_output_0_v[128,128,1,1]
        // - Input (bias) data_5_beta_output_0_v[128]
        // - Output data_5_Conv_output_0_v[1,128,8,8]
        // - Stride [1, 1]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 128; ++c) {
                for (size_t m = 0; m < 8; ++m) {
                    for (size_t n = 0; n < 8; ++n) {
                        
                        float sum = (*data_5_beta_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 1; ++h) {
                                for (size_t w = 0; w < 1; ++w) {
                                    size_t ii = m*1 + h*1; 
                                    size_t jj = n*1 + w*1; 
                                    if (ii < 0 || jj < 0) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*data_5_gamma_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 0 < 8 && jj - 0 < 8) {
                                        const float input = (*data_5_Mul_output_0_v)[b][i][ii - 0][jj - 0];
                                        const float weight = (*data_5_gamma_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 0 + 8 + 0) && (jj < 0 + 8 + 0)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*data_5_gamma_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*data_5_Conv_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    

    // data_5_Sqrt

    //  Element-wise sqrt
    float* data_5_Sqrt_output_0 = (float*) (mem + 3375104);
    {
        // Element-wise sqrt with
        // - Input data_5_Conv_output_0[1,128,8,8] (broadcast from [1,128,8,8]) (var: data_5_Conv_output_0[8192])
        // - Output data_5_Sqrt_output_0[1,128,8,8] (var: data_5_Sqrt_output_0[8192])
        for (size_t i = 0; i < 8192; ++i) {
            // Compute corresponding index in input 0 and input 1

            data_5_Sqrt_output_0[i] = sqrt(data_5_Conv_output_0[i]) ;
        }
    }


    

    // data_5_Div

    //  Element-wise division between two input tensors, with broadcasting.
    float* data_5_Div_output_0 = (float*) (mem + 3407872);
    {
        // Element-wise division with
        // - Input data_4_Conv_output_0[1,128,8,8] (broadcast from [1,128,8,8]) (var: data_4_Conv_output_0[8192])
        // - Input data_5_Sqrt_output_0[1,128,8,8] (broadcast from [1,128,8,8]) (var: data_5_Sqrt_output_0[8192])
        // - Output data_5_Div_output_0[1,128,8,8] (var: data_5_Div_output_0[8192])
        for (size_t i = 0; i < 8192; ++i) {
            // Compute corresponding index in input 0 and input 1

            size_t ia = 0;
            
            ia = i;
        

            size_t ib = 0;
            
            ib = i;
        


            data_5_Div_output_0[i] = data_4_Conv_output_0[ia] / data_5_Sqrt_output_0[ib];
        }
    }


    
    // data_6_Conv
    float *data_6_Conv_output_0 = (float*) (mem + 3440640);
    {
        

        float (*data_6_Conv_output_0_v)[1][192][4][4] = (float(*)[1][192][4][4]) (mem + 3440640);
        float (*data_5_Div_output_0_v)[1][128][8][8] = (float(*)[1][128][8][8]) (data_5_Div_output_0);
        float (*data_6_weight_output_0_v)[192][128][5][5] = (float(*)[192][128][5][5]) (data_6_weight_output_0);
        float (*data_6_bias_output_0_v)[192] = (float(*)[192]) (data_6_bias_output_0);

        // Conv2D (inputs: 6, outputs 1) with
        // - Input data_5_Div_output_0_v[1,128,8,8]
        // - Input (weights) data_6_weight_output_0_v[192,128,5,5]
        // - Input (bias) data_6_bias_output_0_v[192]
        // - Output data_6_Conv_output_0_v[1,192,4,4]
        // - Stride [2, 2]
        // - Dilation [1, 1]
        for (size_t b = 0; b < 1; ++b) {
            for (size_t c = 0; c < 192; ++c) {
                for (size_t m = 0; m < 4; ++m) {
                    for (size_t n = 0; n < 4; ++n) {
                        
                        float sum = (*data_6_bias_output_0_v)[c];
                        
                        for (size_t i = 0; i < 128; ++i) {
                            for (size_t h = 0; h < 5; ++h) {
                                for (size_t w = 0; w < 5; ++w) {
                                    size_t ii = m*2 + h*1; 
                                    size_t jj = n*2 + w*1; 
                                    if (ii < 2 || jj < 2) {
                                        // Check border on top/left of input
                                        const float input = 0;
                                        const float weight = (*data_6_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if (ii - 2 < 8 && jj - 2 < 8) {
                                        const float input = (*data_5_Div_output_0_v)[b][i][ii - 2][jj - 2];
                                        const float weight = (*data_6_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    } else if ((ii < 2 + 8 + 2) && (jj < 2 + 8 + 2)) {
                                        // Check border on bottom/right of input
                                        const float input = 0;
                                        const float weight = (*data_6_weight_output_0_v)[c][i][h][w];
                                        sum += input * weight;
                                    }
                                }
                            }
                        }
                        (*data_6_Conv_output_0_v)[b][c][m][n] = sum;
                    }
                }
            }
        }
    }


    *data_6_Conv_output_0_ptr = data_6_Conv_output_0;
}
