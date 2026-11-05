#include <stddef.h>
#include <stdio.h>

#include "forward.h"

#include "data/data_0_Conv_input_0.h"




int main(void)
{
    // Initialize the output arrays
    float* data_4_Conv_output_0 = NULL;
    // float* results_0 = new float[128];
    

    // Call the forward function
    model_forward(data_0_Conv_input_0, &data_4_Conv_output_0);

    // Print the results of each output
    for (size_t i = 0; i < 128; ++i) {
        printf("%.10f ", data_4_Conv_output_0[i]);
    }
    printf("\n");
    
    return 0;
}
